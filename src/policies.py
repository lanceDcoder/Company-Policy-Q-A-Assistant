"""Section retrieval, contextual question splitting and source-based answers."""

import math
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADING = re.compile(r"^## (\d+)\. [^\n]+", re.MULTILINE)
CURRENCY = r"(NGN|USD|EUR|GBP)"
AMOUNT = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
MONEY = re.compile(r"\b" + CURRENCY + r"\s*" + AMOUNT + r"(?![\d,]\d)", re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    doc_id: str
    section: str
    title: str
    text: str

    @property
    def body(self):
        return self.text.partition("\n")[2].strip()

    def citation(self):
        return {"doc_id": self.doc_id, "section": self.section, "quote": self.body}


def load_sections(directory):
    sections = []
    for path in sorted(Path(directory).glob("*.md")):
        text = path.read_text(encoding="utf-8-sig")
        title = re.search(r"^# (.+)$", text, re.MULTILINE)
        headings = list(HEADING.finditer(text))
        for i, heading in enumerate(headings):
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            passage = Section(
                path.stem,
                heading[1],
                title[1] if title else path.stem,
                text[heading.start() : end].strip(),
            )
            if passage.body:
                sections.append(passage)
    if not sections:
        raise ValueError("No numbered policy sections found")
    return sections


def ranked_scores(question, query, sections, vectors):
    def terms(text):
        return set(re.findall(r"\b[a-z0-9]{3,}\b", text.lower()))

    wanted = terms(question)
    query_norm = math.hypot(*query)

    def score(section, vector):
        denominator = query_norm * math.hypot(*vector)
        cosine = (
            sum(x * y for x, y in zip(query, vector, strict=True)) / denominator
            if denominator
            else 0
        )
        overlap = len(wanted & terms(section.title + " " + section.text))
        return cosine + 0.15 * overlap / max(1, len(wanted))

    scored = [(s, score(s, v)) for s, v in zip(sections, vectors, strict=True)]
    return sorted(scored, key=lambda pair: pair[1], reverse=True)[:8]


def rank_sections(question, query, sections, vectors):
    return [s for s, _ in ranked_scores(question, query, sections, vectors)]


def question_parts(question):
    pieces = re.split(
        r"(?<=[.!])\s+(?=(?:if|what|how|when|which|who|can|do|does|is|are|should)\b)",
        question.strip(),
        flags=re.IGNORECASE,
    )
    context = " ".join(pieces[:-1])
    condition = re.match(r"If\b[^,]+,", pieces[-1], re.IGNORECASE)
    parts = re.split(
        r"(?:,?\s+and\s+|\?\s+)(?=(?:who|what|which|when|where|how|can|do|does|is|are|should)\b)",
        pieces[-1],
        flags=re.IGNORECASE,
    )
    focused = []
    for part in parts:
        focus = part.strip().rstrip("?")
        if context and focus.lower() == "what should i do":
            focused.append("What should I do if " + context.rstrip(".!") + "?")
            continue
        text = focus + "?"
        if re.search(r"\b(it|them|that|this)\b", focus, re.IGNORECASE):
            shared = context or parts[0]
            if shared != part:
                text += " Context: " + shared
        if condition and not focus.startswith(condition[0]):
            text += " " + condition[0]
        focused.append(text)
    return focused


def calculations(question, sections):
    amounts = MONEY.findall(question)
    if len(amounts) != 1:
        return []
    currency, raw = amounts[0]
    currency = currency.upper()
    amount = Decimal(raw.replace(",", ""))

    def money(value):
        return currency + " " + format(value, ",.2f").rstrip("0").rstrip(".")

    facts = []
    for section in sections:
        text = section.body.replace("**", "")
        if re.search(
            r"\b(hotel|accommodation)\b", question, re.IGNORECASE
        ) and re.search(r"per night|nightly|a night", question, re.IGNORECASE):
            for label, unit, cap in re.findall(
                r"([^\n:]+): maximum " + CURRENCY + " " + AMOUNT + " per night", text
            ):
                if unit == currency:
                    limit = Decimal(cap.replace(",", ""))
                    relation = "within" if amount <= limit else "above"
                    facts.append(
                        f"{money(amount)} per night is {relation} the cited {label.lstrip('- ').lower()} limit of {money(limit)} per night."
                    )
        if re.search(r"\b(claim|expense|reimburse\w*)\b", question, re.IGNORECASE):
            for operator, unit, cap, approval in re.findall(
                r"Items (up to|above) "
                + CURRENCY
                + " "
                + AMOUNT
                + r": ([^\n.]+approval)",
                text,
            ):
                if unit == currency and (
                    (amount <= Decimal(cap.replace(",", ""))) == (operator == "up to")
                ):
                    facts.append(f"For the stated {money(amount)} claim: {approval}.")
        rule = re.search(
            r"costing more than "
            + CURRENCY
            + " "
            + AMOUNT
            + r".*?within (\d+) months.*?repay (\d+(?:\.\d+)?)%",
            text,
            re.DOTALL,
        )
        elapsed = re.search(
            r"\b(?:resign|leave)\b[^?.,]*?\b(\d+)\s+months?\s+after\s+(?:finishing|completing|completion)",
            question,
            re.IGNORECASE,
        )
        funded = re.search(
            r"\bcompany\b.{0,40}\b(?:paid|funded|covered)\b", question, re.IGNORECASE
        )
        if rule and elapsed and funded and currency == rule[1]:
            threshold = Decimal(rule[2].replace(",", ""))
            months, window, percent = int(elapsed[1]), int(rule[3]), Decimal(rule[4])
            if amount > threshold and months < window and 0 <= percent <= 100:
                with localcontext() as ctx:
                    ctx.prec = max(28, len(raw) + len(rule[4]) + 4)
                    owed = (amount * percent / 100).quantize(
                        Decimal(".01"), rounding=ROUND_HALF_UP
                    )
                facts.append(
                    f"Repayment is {money(owed)} ({percent}% of {money(amount)}): the stated cost exceeds {money(threshold)} and {months} months is within the cited {window}-month period."
                )
    return facts


def compose_answer(question, sections):
    lines = calculations(question, sections)
    for s in sections:
        body = re.sub(r"^-[ \t]*", "", s.body.replace("**", ""), flags=re.MULTILINE)
        lines.append(f"{s.title} (section {s.section}):\n{body}")
    return "\n\n".join(lines)
