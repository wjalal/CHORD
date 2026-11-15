"""Question-conditioned chart reading for the derender-then-execute reader (sg002).

A full-table transcript of a dense chart (8 countries x 10 years) gets about 60% of cells within 5% with every reader
tried (LoRA, 32B, 1.5x resolution, a 'precise' prompt; sg040). Here the VLM sees one selected chart and is asked only
for the cells the question needs: the named countries, in the years the question's program uses. The countries are the
chart's own series labels (from its full-table transcript and its OCR lines, both read from pixels) that the question
mentions. The reply is one line per value; ``to_table`` turns it into DePlot's linearized format, so
``table_reader.answer`` runs on it unchanged (``table-qa --targeted``). Inputs are public: the question text, the years
from its answer parse (or the text), and pixel-derived transcripts and pixels of the chart.
"""

from __future__ import annotations

import difflib
import re

from chord.hashing import stable_hash
from chord.retrieval.derender import parse_deplot
from chord.schemas import PublicQuestion

PROMPT = (
    "Read values from this chart. It shows one line per country.\n"
    "Countries: {names}\nYears: {years}\n"
    "For each of these countries and years, find that country's line and read its value at that year against the "
    "y-axis. Answer with one line per value and nothing else, in the form:\n"
    "country | year | value\n"
    "with the value as a plain number without units."
)
PROMPT_ANY = PROMPT.replace("Countries: {names}", "Countries: every country named in this question: {question}")
PROMPT_HASH = stable_hash(PROMPT + PROMPT_ANY, 16)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_NUM = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


def needed_years(question: str, program: dict | None) -> list[int]:
    """Years the reader's program uses: start and end of a change, else the one year; from the parse, else the text."""
    if program:
        if program.get("op") == "relative_change_compare":
            return [int(program["start"]), int(program["end"])]
        if program.get("year") is not None:
            return [int(program["year"])]
    years = sorted({int(y) for y in _YEAR.findall(question)})
    return [years[0], years[-1]] if len(years) > 1 else years


def named_series(question: str, derendered: str, ocr: str) -> list[str]:
    """The chart's series labels (full-table header, else OCR lines) that the question mentions; longest first, a
    label inside an already matched one skipped, returned in order of mention."""
    labels = set(parse_deplot(derendered)["series"]) | {ln.strip() for ln in ocr.splitlines()}
    labels = sorted((lab for lab in labels if len(lab) > 2 and any(ch.isalpha() for ch in lab)), key=len, reverse=True)
    low, taken, out = question.lower(), [], []
    for lab in labels:
        m = re.search(r"(?<!\w)" + re.escape(lab.lower()) + r"(?!\w)", low)
        if m and not any(a <= m.start() and m.end() <= b for a, b, _ in taken):
            taken.append((m.start(), m.end(), lab))
    return [lab for _, _, lab in sorted(taken)]


def build_prompt(question: PublicQuestion, names: list[str], years: list[int]) -> str:
    if type(question) is not PublicQuestion:
        raise TypeError("build_prompt accepts only PublicQuestion")
    when = ", ".join(str(y) for y in years) if years else "every year shown"
    if names:
        return PROMPT.format(names="; ".join(names), years=when)
    return PROMPT_ANY.format(question=question.question, years=when)


def to_table(reply: str, names: list[str]) -> str:
    """'country | year | value' lines -> DePlot's linearized table (empty title). A line is kept when it names a
    requested country (case-insensitively, else the closest by ``difflib`` ratio >= 0.8), or any country when none was
    requested; the last value per cell wins. A comma before 1-2 final digits is a decimal comma."""
    cells: dict[str, dict[int, float]] = {}
    want = {n.lower(): n for n in names}
    for line in reply.splitlines():
        parts = [p.strip(" *`") for p in line.split("|")]
        parts = [p for p in parts if p]
        if len(parts) < 3:
            continue
        raw = re.sub(r",(\d{1,2})$", r".\1", parts[2].strip()).replace(",", "")
        name, y, v = parts[0], _YEAR.search(parts[1]), _NUM.search(raw)
        if y is None or v is None:
            continue
        if not names:
            key = name
        else:
            close = difflib.get_close_matches(name.lower(), list(want), n=1, cutoff=0.8)
            key = want.get(name.lower()) or (want[close[0]] if close else None)
        if key is None:
            continue
        cells.setdefault(key, {})[int(y.group())] = float(v.group())
    order = [n for n in names if n in cells] + [n for n in cells if n not in names]
    years = sorted({y for ys in cells.values() for y in ys})
    rows = ["TITLE | ", "Year | " + " | ".join(order)]
    rows += [f"{y} | " + " | ".join(f"{cells[n][y]:g}" if y in cells[n] else "" for n in order) for y in years]
    return "\n".join(rows)
