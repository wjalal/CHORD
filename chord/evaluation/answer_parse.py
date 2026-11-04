"""LLM question parsing for the derender-then-execute reader (``table_reader.answer``).

The reader interprets a question with fixed wording patterns (``table_reader.parse_question``), and paraphrases defeat
them: on the reference charts of the paraphrased WDI v1 questions, 75 of 206 programs differ from the original
wording's and answers fall from 0.762 to 0.641 (sg236). This replaces the patterns with a frozen LLM that sees only
the public question text and picks the operation from a short list (a first prompt that also asked for the years
and groups was mostly ignored by the 7B model). The join has the same kind of parser
(``chord/selection/question_parse.py``). A reply that cannot be parsed falls back to the patterns.
"""

from __future__ import annotations

import re

from chord.hashing import stable_hash
from chord.schemas import PublicQuestion

PROMPT = (
    "Question about chart data for two population groups (female and male):\n{question}\n\n"
    "What does the question ask for?\n"
    "A. Which group had the higher value in one year (the answer is a group)\n"
    "B. How large the difference between the groups was (the answer is a number)\n"
    "C. Which group changed by a larger percentage between two years (the answer is a group)\n"
    "D. Which country had the largest difference between the groups\n"
    "E. Which country had the smallest difference between the groups\n"
    "F. Which country had the largest ratio between the groups\n"
    "G. Which country had the smallest ratio between the groups\n"
    "Reply with the letter only."
)
PROMPT_HASH = stable_hash(PROMPT, 16)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_LETTER = re.compile(r"\b([A-G])\b")
_GROUPS = (("female", re.compile(r"\b(female|females|women|woman|girls?)\b", re.IGNORECASE)),
           ("male", re.compile(r"\b(male|males|men|man|boys?)\b", re.IGNORECASE)))


def build_prompt(question: PublicQuestion) -> str:
    if type(question) is not PublicQuestion:
        raise TypeError("build_prompt accepts only PublicQuestion")
    return PROMPT.format(question=question.question)


def _first_group(question: str) -> str:
    """The group named first in the question (the reader's order for a difference); female if none is named."""
    hits = [(m.start(), g) for g, rx in _GROUPS for m in rx.finditer(question)]
    return min(hits)[1] if hits else "female"


def parse_reply(reply: str, question: str) -> dict | None:
    """-> a program for ``table_reader.answer``, or None if the reply names no letter or the question no year.
    The LLM decides only the operation; the group order and the years come from the question text."""
    m = _LETTER.search(reply)
    years = sorted({int(y) for y in _YEAR.findall(question)})
    if m is None or not years:
        return None
    first = _first_group(question)
    groups = {"a": first, "b": "male" if first == "female" else "female"}
    kind = m.group(1)
    if kind == "C":
        return {"op": "relative_change_compare", "start": years[0], "end": years[-1], **groups}
    if kind == "A":
        return {"op": "compare_greater", "year": years[-1], **groups}
    if kind == "B":
        return {"op": "scalar", "inner_op": "difference", "year": years[-1], **groups}
    return {"op": "argmax_entity" if kind in "DF" else "argmin_entity",
            "inner_op": "ratio" if kind in "FG" else "difference", "year": years[-1], **groups}
