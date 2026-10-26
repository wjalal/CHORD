"""Derender-then-join baseline: evidence selection by schema matching on tables read from pixels.

This is the structured-retrieval alternative to learned compatibility (``main.tex`` §Baselines):
reduce every candidate chart to a table plus a schema, then pick the set whose schemas join into
an executable program. Everything it reads is public:

* the question text: requested roles (female/male), years, entity names and the operation;
* per chart, its OCR transcript (measure title, role word, "index" marker) and its derendered
  table (series labels, years, values), both read from that chart's pixels.

Per chart it infers a schema:

* ``role``: female / male from the visible text (``None`` for "total" or no role word);
* ``concept``: the measure words of the title line, with role, unit and year words removed. They
  must all appear in the question, so a chart about another measure never joins;
* ``indexed``: the visible text says the series is an index ("index, 2016 = 100"), which only
  scale-invariant operations (relative change) can use;
* ``points``: the (entity, year) cells its derendered table covers.

A set is *joinable* when every member has a role and a matching concept, no member is indexed for
a scale-sensitive operation (and never in a multi-chart union), both requested roles are present, and
for each role the union of its members covers every entity the question names at every year the
program reads. Joinable minimal
sets score 1.0, joinable sets with a redundant member 0.75, everything else 0.0; relevance breaks
ties in the selector. The rules mirror the twin families a schema matcher must handle, so this is
a hand-engineered (and generous) baseline, not a learned one.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

from chord.evaluation.table_reader import chart_role, parse_question
from chord.programs.taxonomy import SCALE_INVARIANT, parse_operation
from chord.retrieval.derender import parse_deplot
from chord.schemas import PublicQuestion

_TOKEN = re.compile(r"[a-z]+")
_NON_CONCEPT = {
    "female", "females", "male", "males", "women", "woman", "men", "man", "total", "both", "sexes",
    "year", "years", "index", "percent", "fraction", "months", "people", "of", "the", "and", "in", "at",
    "per", "ages", "age", "population", "modeled", "estimate", "ilo", "national", "standardized",
}
_NOT_ENTITY = {"female", "females", "male", "males", "women", "total", "year", "index"}
_INDEX = re.compile(r"\bindex\b|=\s*100\b")


def _concept_tokens(line: str) -> set[str]:
    """Measure words of a title line: parenthesised notes, digits, role and unit words removed."""
    line = re.sub(r"\([^)]*\)", " ", line.lower())
    toks = _TOKEN.findall(line)
    return {t for t in toks if len(t) > 2 and t not in _NON_CONCEPT}


def _title_line(ocr: str) -> str:
    """The first of the first three OCR lines with any measure words (the title, else the axis
    label). Legends hold country names, so role words are read from this line only: a legend entry
    such as "Isle of Man" must not make a chart "male"."""
    for line in [ln for ln in ocr.split("\n") if ln.strip()][:3]:
        if _concept_tokens(line):
            return line
    return ""


@dataclass
class ChartSchema:
    role: str | None
    concept: set
    indexed: bool
    series: dict          # lowercased label -> {year: value}


def chart_schema(ocr: str, derendered: str) -> ChartSchema:
    table = parse_deplot(derendered)
    title = _title_line(ocr)
    role = chart_role(title + " " + table["title"])
    series = {lab.lower().strip(): ys for lab, ys in table["series"].items() if lab.strip()}
    return ChartSchema(role, _concept_tokens(title), bool(_INDEX.search(ocr.lower())), series)


def _entity_pattern(label: str) -> re.Pattern:
    return re.compile(r"(?<![\w])" + re.escape(label) + r"(?![\w])")


class DerenderJoinScorer:
    """Public set / pair scorer (both ``score_sets`` and ``score_pairs``): 1.0 joinable-minimal,
    0.75 joinable with a redundant member, 0.0 otherwise."""

    uses_private_provenance = False

    def __init__(self, ocr: dict[str, str], derendered: dict[str, str], name: str = "derender_join"):
        self.name = name
        self.schema = {c: chart_schema(ocr[c], derendered[c]) for c in derendered}
        # Entity vocabulary: every series label read anywhere in the corpus, as written (countries
        # are capitalised in questions, so matching is case-sensitive and word-bounded). Labels
        # that are role or axis words are dropped; "man"/"men" are not role words here, since
        # countries such as "Isle of Man" contain them.
        labels = {lab.strip() for c in derendered for lab in parse_deplot(derendered[c])["series"]}
        self._entities = sorted((lab for lab in labels
                                 if len(lab) > 2 and lab[0].isupper()
                                 and not set(_TOKEN.findall(lab.lower())) & _NOT_ENTITY),
                                key=len, reverse=True)
        self._patterns = {lab: _entity_pattern(lab) for lab in self._entities}
        self._cache: dict[str, dict] = {}

    # ------------------------------------------------------------------ requirements (question only)
    def requirements(self, question: PublicQuestion) -> dict:
        if question.question_id in self._cache:
            return self._cache[question.question_id]
        text = question.question
        prog = parse_question(text)
        years = ([prog["start"], prog["end"]] if prog["op"] == "relative_change_compare"
                 else [prog["year"]])
        mentioned, taken = [], []
        for lab in self._entities:  # longest first; a label inside an already-matched one is skipped
            m = self._patterns[lab].search(text)
            if m and not any(a <= m.start() and m.end() <= b for a, b in taken):
                mentioned.append(lab.lower())
                taken.append((m.start(), m.end()))
        qtoks = set(_TOKEN.findall(text.lower()))
        req = {"roles": (prog["a"], prog["b"]), "years": years, "entities": mentioned,
               "qtokens": qtoks, "allow_indexed": parse_operation(text) in SCALE_INVARIANT}
        self._cache[question.question_id] = req
        return req

    # ------------------------------------------------------------------ per-chart eligibility
    def _eligible(self, cid: str, req: dict) -> bool:
        s = self.schema.get(cid)
        if s is None or s.role not in req["roles"] or not s.concept:
            return False
        if not s.concept <= req["qtokens"]:
            return False
        return req["allow_indexed"] or not s.indexed

    def _points(self, cid: str, req: dict) -> frozenset:
        """Required (entity, year) cells this chart's table covers."""
        series = self.schema[cid].series
        return frozenset((e, y) for e in req["entities"] for y in req["years"]
                         if y in series.get(e, {}))

    def joinable(self, question: PublicQuestion, chart_ids) -> bool:
        req = self.requirements(question)
        if not all(self._eligible(c, req) for c in chart_ids):
            return False
        need = frozenset((e, y) for e in req["entities"] for y in req["years"])
        for role in req["roles"]:
            members = [c for c in chart_ids if self.schema[c].role == role]
            if not members:
                return False
            if len(members) > 1 and any(self.schema[c].indexed for c in members):
                return False  # an indexed series can stand alone, but not be unioned with others
            covered = frozenset().union(*(self._points(c, req) for c in members))
            if not need <= covered:
                return False
        return True

    # ------------------------------------------------------------------ scorer protocols
    def score_sets(self, question: PublicQuestion, operation: str, sets) -> list[float]:
        if type(question) is not PublicQuestion:
            raise TypeError("DerenderJoinScorer accepts only PublicQuestion")
        req = self.requirements(question)
        pool = {c for s in sets for c in s}
        eligible = {c for c in pool if self._eligible(c, req)}
        memo: dict[frozenset, bool] = {}

        def ok(s) -> bool:
            key = frozenset(s)
            if key not in memo:
                memo[key] = key <= eligible and self.joinable(question, sorted(key))
            return memo[key]

        out = []
        for s in sets:
            if not ok(s):
                out.append(0.0)
            elif len(s) > 2 and any(ok(sub) for sub in itertools.combinations(s, len(s) - 1)):
                out.append(0.75)
            else:
                out.append(1.0)
        return out

    def score_pairs(self, question: PublicQuestion, operation: str, pairs) -> list[float]:
        return self.score_sets(question, operation, pairs)

    @classmethod
    def from_runs(cls, data_root, ocr_rel: str, derender_rel: str, corpus) -> DerenderJoinScorer:
        from pathlib import Path

        from chord.retrieval.ocr_optional import load_ocr

        return cls(load_ocr(data_root, ocr_rel, corpus), load_ocr(data_root, derender_rel, corpus),
                   name=f"derender_join_{Path(derender_rel).name}")
