"""LLM semantic parsing for the derender-then-join baseline (track T1 fairness).

The join reads three things from the question with hand-written rules: which measure it asks about (title
concept words must all appear in the question), which years the program reads, and whether the operation is
a relative change (scale-invariant, so indexed series are usable). Paraphrased questions break the first two
rules. This module replaces them with a frozen LLM that sees only public text: the question, and the list of
measure names read from the corpus's own OCR'd chart titles (role words removed). It answers which measure
(by number), which years, and whether the question is about change over time. The join's table-coverage
check is unchanged.

The parser is Qwen2.5-VL-7B by default, a different model family from the T1 paraphraser (Phi-4).
"""

from __future__ import annotations

import re
from collections import Counter

from chord.hashing import stable_hash
from chord.schemas import PublicQuestion

PROMPT = (
    "A collection of charts shows these measures:\n{measures}\n\n"
    "Question: {question}\n\n"
    "Reply with exactly three lines and nothing else:\n"
    "measure: <the number of the measure the question asks about>\n"
    "years: <every year the question needs, separated by commas>\n"
    "change: <yes if the question asks how values changed or grew over time, otherwise no>"
)
PROMPT_HASH = stable_hash(PROMPT, 16)
_ROLE = re.compile(r"\b(female|females|male|males|women|woman|men|total|both sexes)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def measure_names(ocr: dict[str, str], min_charts: int = 3) -> list[tuple[str, frozenset]]:
    """(display name, concept tokens) per distinct title concept with at least ``min_charts`` charts
    (rarer ones are OCR misreads), largest first. Public: OCR titles only."""
    from chord.selection.derender_join import _concept_tokens, _title_line

    groups: dict[frozenset, Counter] = {}
    for text in ocr.values():
        title = _title_line(text)
        toks = frozenset(_concept_tokens(title))
        if toks:
            name = re.sub(r"\([^)]*\)", " ", title)
            name = _ROLE.sub(" ", _YEAR.sub(" ", name))
            name = re.sub(r"[\s,;:\-–]+", " ", name).strip(" ,.-")
            groups.setdefault(toks, Counter())[name] += 1
    kept = [(sum(c.values()), c.most_common(1)[0][0], toks) for toks, c in groups.items()
            if sum(c.values()) >= min_charts]
    return [(name, toks) for _, name, toks in sorted(kept, key=lambda x: (-x[0], x[1]))]


def build_prompt(question: PublicQuestion, measures: list[tuple[str, frozenset]]) -> str:
    if type(question) is not PublicQuestion:
        raise TypeError("build_prompt accepts only PublicQuestion")
    lines = "\n".join(f"[{i}] {name}" for i, (name, _) in enumerate(measures, 1))
    return PROMPT.format(measures=lines, question=question.question)


def parse_reply(reply: str, n_measures: int) -> dict:
    """-> {"measure": 1-based index or None, "years": [int], "change": bool or None}."""
    out = {"measure": None, "years": [], "change": None}
    for line in reply.lower().splitlines():
        key, _, val = line.partition(":")
        key = key.strip(" -*[]")
        if key == "measure":
            m = re.search(r"\d+", val)
            if m and 1 <= int(m.group()) <= n_measures:
                out["measure"] = int(m.group())
        elif key == "years":
            out["years"] = sorted({int(y) for y in _YEAR.findall(val)})
        elif key == "change":
            v = val.strip()
            out["change"] = True if v.startswith("yes") else False if v.startswith("no") else None
    return out
