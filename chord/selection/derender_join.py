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

With ``parses`` (``chord/selection/question_parse.py``, an LLM reading the question and the corpus's
measure names), the question side comes from the parse where it gave an answer: the linked measure's
concept words count as question words, and its years and change / no-change decide the cells read and
whether indexed series are allowed. This is the variant to compare on paraphrased questions (track T1).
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
# Post-hoc (track T4a): OWID's relative-change charts say "Change in ..." and tick "+20%" instead of "index".
# Added after seeing the T4a failures, so variants using it are reported as post hoc (`_posthocrel`).
_RELATIVE = re.compile(r"\bchange in\b|(?<![\w.])\+\d+(?:\.\d+)?\s?%")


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


def chart_schema(ocr: str, derendered: str, relative_markers: bool = False, vlm: dict | None = None) -> ChartSchema:
    """``vlm``: a parsed ``derender --kind vlm_schema`` reply; its group, absolute / relative and measure replace
    the OCR rules (the table still comes from ``derendered``)."""
    table = parse_deplot(derendered)
    title = _title_line(ocr)
    role = chart_role(title + " " + table["title"])
    series = {lab.lower().strip(): ys for lab, ys in table["series"].items() if lab.strip()}
    indexed = bool(_INDEX.search(ocr.lower())) or (relative_markers and bool(_RELATIVE.search(ocr.lower())))
    concept = _concept_tokens(title) - ({"change"} if relative_markers else set())
    if vlm is not None:
        role = vlm["role"]
        indexed = indexed if vlm["relative"] is None else vlm["relative"]
        concept = _concept_tokens(vlm["measure"]) if vlm["measure"] else concept
    return ChartSchema(role, concept, indexed, series)


def _entity_pattern(label: str) -> re.Pattern:
    return re.compile(r"(?<![\w])" + re.escape(label) + r"(?![\w])")


class DerenderJoinScorer:
    """Public set / pair scorer (both ``score_sets`` and ``score_pairs``): 1.0 joinable-minimal,
    0.75 joinable with a redundant member, 0.0 otherwise."""

    uses_private_provenance = False

    def __init__(self, ocr: dict[str, str], derendered: dict[str, str], name: str = "derender_join",
                 parses: dict[str, dict] | None = None, measures: list[frozenset] | None = None,
                 relative_markers: bool = False, vlm_schema: dict[str, dict] | None = None):
        self.name = name
        self.parses, self.measures = parses or {}, measures or []  # parses keyed by question text
        self.schema = {c: chart_schema(ocr[c], derendered[c], relative_markers,
                                       (vlm_schema or {}).get(c) if vlm_schema is not None else None)
                       for c in derendered}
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
        allow_indexed = parse_operation(text) in SCALE_INVARIANT
        p = self.parses.get(text)
        if p is not None:
            if p.get("measure"):  # nested variants of one title ("... participation" / "... rate") count too
                linked = self.measures[p["measure"] - 1]
                for toks in self.measures:
                    if toks <= linked or linked <= toks:
                        qtoks |= set(toks)
            if p.get("change") is not None:
                allow_indexed = p["change"]
            if p.get("years"):
                years = [p["years"][0], p["years"][-1]] if allow_indexed else [p["years"][-1]]
        req = {"roles": (prog["a"], prog["b"]), "years": years, "entities": mentioned,
               "qtokens": qtoks, "allow_indexed": allow_indexed}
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

    def alignment_plan(self, question: PublicQuestion, chart_ids) -> dict:
        """The join's alignment output for a selected set: each required (role, entity, year) cell with the member
        chart whose pixel-derived table supplies it (the first such member). A change question needs every year
        from its start to its end. Cells no member covers are left out. Public inputs only."""
        if type(question) is not PublicQuestion:
            raise TypeError("DerenderJoinScorer accepts only PublicQuestion")
        req = self.requirements(question)
        years = list(range(min(req["years"]), max(req["years"]) + 1))
        cells = []
        for role in dict.fromkeys(req["roles"]):
            members = [c for c in chart_ids if c in self.schema and self.schema[c].role == role]
            for e in req["entities"]:
                for y in years:
                    c = next((c for c in members if y in self.schema[c].series.get(e, {})), None)
                    if c is not None:
                        cells.append([role, e, y, c])
        return {"entity_key": "entity_label", "time_key": "year", "cells": cells}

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
    def from_runs(cls, data_root, ocr_rel: str, derender_rel: str, corpus,
                  parse_rel: str | None = None, relative_markers: bool = False,
                  schema_rel: str | None = None) -> DerenderJoinScorer:
        """``parse_rel``: a ``join-parse`` run on the same OCR (LLM question parses; name gets ``_llmparse``).
        ``relative_markers``: the post-hoc T4a rule (name gets ``_posthocrel``).
        ``schema_rel``: a ``derender --kind vlm_schema`` run (chart side read by a VLM; name gets ``_vlmschema``);
        its parse run must take its measure names from the same schema run (``join-parse --measures-from``)."""
        from pathlib import Path

        from chord.io import read_json, read_jsonl
        from chord.retrieval.ocr_optional import load_ocr

        name = f"derender_join_{Path(derender_rel).name}"
        parses = measures = None
        if parse_rel:
            m = read_json(data_root.path(f"{parse_rel}/parse_manifest.json"))
            if m["ocr"] != ocr_rel:
                raise ValueError(f"{parse_rel} parsed against {m['ocr']}, not {ocr_rel}")
            measures = [frozenset(t) for _, t in m["measures"]]
            parses = {r["question"]: r["parsed"] for r in read_jsonl(data_root.path(f"{parse_rel}/parses.jsonl"))}
            name += "_llmparse"
        if relative_markers:
            name += "_posthocrel"
        vlm = None
        if schema_rel:
            from chord.retrieval.derender import parse_schema

            # a derived schema run (scripts/facet_schema.py) keeps its source's measure names, so the source's
            # question parse still applies to it
            derived = read_json(data_root.path(schema_rel) / "ocr_manifest.json").get("derived_from")
            if parse_rel and m.get("measures_from") not in (schema_rel, derived):
                raise ValueError(f"{parse_rel} linked questions to {m.get('measures_from')!r}, not {schema_rel}")
            vlm = {c: parse_schema(t) for c, t in load_ocr(data_root, schema_rel, corpus).items()}
            name += "_vlmschema"
        return cls(load_ocr(data_root, ocr_rel, corpus), load_ocr(data_root, derender_rel, corpus),
                   name=name, parses=parses, measures=measures, relative_markers=relative_markers, vlm_schema=vlm)
