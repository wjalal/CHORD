"""Independent provenance/program oracle. Evaluation-only: decides from table rows whether an
evidence set supports a question's operation, and whether executing the gold program on that set
reproduces the gold answer.

Validity is question- and operation-conditional: the same chart pair can be valid for a
relative-change trend question and invalid for a level difference.
"""

from __future__ import annotations

import itertools
import weakref
from typing import Iterable

import pandas as pd

from chord.data.units import (CANONICAL_UNIT, conversion_factor, get_measure,
                              is_per_capita_vs_absolute)
from chord.programs.execute import ExecutionError, answers_match, execute
from chord.programs.taxonomy import SCALE_INVARIANT
from chord.provenance import ProvenanceStore
from chord.schemas import AlignmentVerdict, ChartProvenance, QuestionRecord


def _role_fit(table: pd.DataFrame, measure_id: str) -> tuple[bool, str | None]:
    """Can this table fill the role of ``measure_id``? Decided from the table's rows."""
    want = get_measure(measure_id)
    same_concept = table[table["concept_id"] == want.concept_id]
    if same_concept.empty:
        return False, "concept"
    if (same_concept["measure_id"] == measure_id).any():
        return True, None
    dims = set(same_concept["unit_dimension"])
    if any(is_per_capita_vs_absolute(d, want.dimension) for d in dims):
        return False, "per_capita_vs_absolute_no_denominator"
    return False, "incommensurate_units"


_ROLE_FIT_CACHE: "weakref.WeakKeyDictionary[ProvenanceStore, dict]" = weakref.WeakKeyDictionary()


def _store_role_fit(store: ProvenanceStore, chart_id: str, measure_id: str) -> tuple[bool, str | None]:
    """``_role_fit`` memoised per store: a pure function of the chart's (immutable) table."""
    cache = _ROLE_FIT_CACHE.setdefault(store, {})
    key = (chart_id, measure_id)
    if key not in cache:
        cache[key] = _role_fit(store.table(chart_id), measure_id)
    return cache[key]


def _required_points(question: QuestionRecord) -> tuple[list[str], list[int]]:
    prog = question.program
    if prog["op"] in ("argmax_entity", "argmin_entity"):
        return list(prog["entities"]), [int(prog["year"])]
    if prog["op"] == "relative_change_compare":
        return [prog["entity"]], list(range(int(prog["start"]), int(prog["end"]) + 1))
    return [prog["entity"]], [int(prog["year"])]


def _coverage_reasons(table: pd.DataFrame, measure_id: str, entities: list[str],
                      years: list[int]) -> list[str]:
    rows = table[table["measure_id"] == measure_id]
    present = set(zip(rows["entity_id"], rows["year"].astype(int)))
    present_entities = set(rows["entity_id"])
    reasons = set()
    for e in entities:
        if e not in present_entities:
            reasons.add("missing_required_entity")
            continue
        if any((e, y) not in present for y in years):
            reasons.add("missing_required_year")
    return sorted(reasons)


def validate_alignment(question: QuestionRecord, chart_i: ChartProvenance,
                       chart_j: ChartProvenance, store: ProvenanceStore) -> AlignmentVerdict:
    op = question.operation
    if chart_i.chart_id == chart_j.chart_id:
        return AlignmentVerdict("invalid", op, ["same_chart"], {})
    ti, tj = store.table(chart_i.chart_id), store.table(chart_j.chart_id)
    ma, mb = question.requested_measures

    fits = {(c.chart_id, m): _role_fit(t, m)
            for c, t in ((chart_i, ti), (chart_j, tj)) for m in (ma, mb)}
    assignment = None
    for a_chart, b_chart in ((chart_i, chart_j), (chart_j, chart_i)):
        if fits[(a_chart.chart_id, ma)][0] and fits[(b_chart.chart_id, mb)][0]:
            assignment = {"a": a_chart.chart_id, "b": b_chart.chart_id}
            break
    if assignment is None:
        reasons = set()
        for c in (chart_i, chart_j):
            fit_a, why_a = fits[(c.chart_id, ma)]
            fit_b, why_b = fits[(c.chart_id, mb)]
            if fit_a or fit_b:
                continue
            whys = {w for w in (why_a, why_b) if w != "concept"}
            if whys:
                reasons |= whys
            elif c.lineage_group == question.lineage_group:
                reasons.add("measure_definition_mismatch")
            else:
                reasons.add("unrelated_measure")
        if not reasons:  # both charts fill the same single role
            reasons.add("duplicate_measure_role")
        return AlignmentVerdict("invalid", op, sorted(reasons), {})

    role_tables = {"a": store.table(assignment["a"]), "b": store.table(assignment["b"])}
    role_measure = {"a": ma, "b": mb}
    reasons: set[str] = set()
    ambiguous: set[str] = set()
    conversions = []

    for role, t in role_tables.items():
        rows = t[t["measure_id"] == role_measure[role]]
        if (rows["time_granularity"] != "year").any():
            if (rows["aggregation"] == "unspecified").any():
                ambiguous.add("granularity_mismatch_unspecified_aggregation")
            else:
                ambiguous.add("subannual_series_unsupported")
        norms = set(rows["normalization"])
        if norms != {"none"}:
            if op in SCALE_INVARIANT:
                conversions.append({"role": role, "kind": "normalization_ignored_scale_invariant"})
            else:
                reasons.add("normalized_vs_absolute_no_base")
        unit = rows["unit"].iloc[0]
        target = CANONICAL_UNIT[get_measure(role_measure[role]).dimension]
        if unit != target:
            conversions.append({"role": role, "kind": "unit", "from": unit, "to": target})

    entities, years = _required_points(question)
    for role, t in role_tables.items():
        reasons |= set(_coverage_reasons(t, role_measure[role], entities, years))

    base = dict(role_assignment=assignment, entity_key="entity_id", time_key="year",
                conversions=conversions)
    if reasons:
        return AlignmentVerdict("invalid", op, sorted(reasons), **base)
    if ambiguous:
        return AlignmentVerdict("ambiguous", op, sorted(ambiguous), **base)

    try:
        result = execute(question.program, question.requested_measures, role_tables, op)
    except ExecutionError as exc:
        return AlignmentVerdict("invalid", op, ["program_not_executable", str(exc)], **base)
    matches = answers_match(result.answer, question.gold_answer, question.answer_type,
                            question.answer_tolerance)
    if not matches:
        return AlignmentVerdict("invalid", op, ["answer_mismatch"], **base,
                                aligned_entities=entities, aligned_years=years,
                                program_executable=True, computed_answer=result.answer,
                                answer_matches_gold=False)
    codes = ["aligned_entities_years"] + sorted({f"converted_{c['kind']}" for c in conversions})
    return AlignmentVerdict("valid", op, codes, **base, aligned_entities=entities,
                            aligned_years=years, program_executable=True,
                            computed_answer=result.answer, answer_matches_gold=True)


def validate_evidence_set(question: QuestionRecord, chart_ids: list[str],
                          store: ProvenanceStore) -> AlignmentVerdict:
    """Set-level oracle (Stage B). Each chart must fill exactly one requested-measure role; charts
    of the same role are unioned (complementary entity/time coverage), with conflicting values
    invalid. Coverage, normalization, units and execution are then checked on the unions, so a set
    can be valid even though none of its pairs is. Two-chart sets defer to ``validate_alignment``."""
    op = question.operation
    if len(chart_ids) == 2:
        return validate_alignment(question, store.chart(chart_ids[0]), store.chart(chart_ids[1]), store)
    if len(set(chart_ids)) != len(chart_ids) or len(chart_ids) < 2:
        return AlignmentVerdict("invalid", op, ["bad_set"], {})
    ma, mb = question.requested_measures
    members: dict[str, list[str]] = {"a": [], "b": []}
    reasons: set[str] = set()
    for c in chart_ids:
        (fa, wa), (fb, wb) = _store_role_fit(store, c, ma), _store_role_fit(store, c, mb)
        if fa or fb:
            members["a" if fa else "b"].append(c)
            continue
        whys = {w for w in (wa, wb) if w != "concept"}
        reasons |= whys or {"measure_definition_mismatch"
                            if store.chart(c).lineage_group == question.lineage_group
                            else "unrelated_measure"}
    if reasons:
        return AlignmentVerdict("invalid", op, sorted(reasons), {})
    if not members["a"] or not members["b"]:
        return AlignmentVerdict("invalid", op, ["duplicate_measure_role"], {})

    role_measure = {"a": ma, "b": mb}
    role_tables, ambiguous, conversions = {}, set(), []
    for role, ids in members.items():
        frames = []
        for c in ids:
            t = store.table(c)
            rows = t[t["measure_id"] == role_measure[role]].copy()
            if (rows["time_granularity"] != "year").any():
                ambiguous.add("granularity_mismatch_unspecified_aggregation")
            if set(rows["normalization"]) != {"none"}:
                if op in SCALE_INVARIANT and len(ids) == 1:
                    conversions.append({"role": role, "kind": "normalization_ignored_scale_invariant"})
                else:
                    reasons.add("normalized_vs_absolute_no_base" if len(ids) == 1
                                else "normalized_series_in_union")
            target = CANONICAL_UNIT[get_measure(role_measure[role]).dimension]
            unit = rows["unit"].iloc[0]
            if unit != target:
                rows["value"] = rows["value"] * conversion_factor(unit, target)
                rows["unit"] = target
                rows["unit_dimension"] = get_measure(role_measure[role]).dimension
                conversions.append({"role": role, "kind": "unit", "from": unit, "to": target})
            frames.append(rows)
        union = pd.concat(frames, ignore_index=True)
        dup = union.duplicated(["entity_id", "year"], keep=False)
        if dup.any():
            spread = union[dup].groupby(["entity_id", "year"])["value"].agg(lambda s: s.max() - s.min())
            if (spread > 1e-6 * union["value"].abs().max()).any():
                reasons.add("conflicting_values")
            union = union.drop_duplicates(["entity_id", "year"])
        role_tables[role] = union
    entities, years = _required_points(question)
    for role, t in role_tables.items():
        reasons |= set(_coverage_reasons(t, role_measure[role], entities, years))
    base = dict(role_assignment={r: ",".join(sorted(v)) for r, v in members.items()},
                entity_key="entity_id", time_key="year", conversions=conversions)
    if reasons:
        return AlignmentVerdict("invalid", op, sorted(reasons), **base)
    if ambiguous:
        return AlignmentVerdict("ambiguous", op, sorted(ambiguous), **base)
    try:
        result = execute(question.program, question.requested_measures, role_tables, op)
    except ExecutionError as exc:
        return AlignmentVerdict("invalid", op, ["program_not_executable", str(exc)], **base)
    ok = answers_match(result.answer, question.gold_answer, question.answer_type,
                       question.answer_tolerance)
    codes = (["union_coverage"] if any(len(v) > 1 for v in members.values()) else []) + \
        ["aligned_entities_years"]
    return AlignmentVerdict("valid" if ok else "invalid", op, codes if ok else ["answer_mismatch"],
                            **base, aligned_entities=entities, aligned_years=years,
                            program_executable=True, computed_answer=result.answer,
                            answer_matches_gold=ok)


def judge_evidence_set(question: QuestionRecord, chart_ids: list[str],
                       store: ProvenanceStore) -> dict:
    """Strict composable success: some subset (size >= 2) of the returned set passes the oracle and
    reproduces the gold answer. Gold-ID overlap is *not* used here."""
    chart_ids = [c for c in chart_ids if c in store]
    if len(chart_ids) < 2:
        return {"strict_success": False, "status": "invalid",
                "reason_codes": ["insufficient_evidence"], "valid_pair": None, "verdicts": []}
    verdicts = []
    for i, j in itertools.combinations(chart_ids, 2):
        v = validate_alignment(question, store.chart(i), store.chart(j), store)
        verdicts.append({"pair": [i, j], "status": v.status, "reason_codes": v.reason_codes,
                         "role_assignment": v.role_assignment})
        if v.status == "valid":
            return {"strict_success": True, "status": "valid", "reason_codes": v.reason_codes,
                    "valid_pair": [i, j], "minimal": len(chart_ids) == 2, "verdicts": verdicts}
    for size in range(3, len(chart_ids) + 1):
        for subset in itertools.combinations(chart_ids, size):
            v = validate_evidence_set(question, list(subset), store)
            verdicts.append({"pair": list(subset), "status": v.status, "reason_codes": v.reason_codes,
                             "role_assignment": v.role_assignment})
            if v.status == "valid":
                return {"strict_success": True, "status": "valid", "reason_codes": v.reason_codes,
                        "valid_pair": list(subset), "minimal": size == len(chart_ids),
                        "verdicts": verdicts}
    statuses = {v["status"] for v in verdicts}
    status = "ambiguous" if "ambiguous" in statuses else "invalid"
    reasons = sorted({r for v in verdicts for r in v["reason_codes"]})
    return {"strict_success": False, "status": status, "reason_codes": reasons,
            "valid_pair": None, "verdicts": verdicts}


def relevant_chart_ids(question: QuestionRecord, store: ProvenanceStore,
                       pool: Iterable[str] | None = None) -> list[str]:
    """Charts whose concept matches a requested measure, plus every chart of the question's own
    lineage (so definition-swap twins are classified). Cheap prefilter for enumeration."""
    concepts = {get_measure(m).concept_id for m in question.requested_measures}
    ids = store.charts.keys() if pool is None else pool
    return sorted(i for i in ids if store.chart(i).concept_id in concepts
                  or store.chart(i).lineage_group == question.lineage_group)


def candidate_chart_ids(question: QuestionRecord, store: ProvenanceStore) -> list[str]:
    """Every chart that could be part of a valid pair, plus the question's own lineage.

    A valid pair needs each chart to have rows for its requested measure at all required
    (entity, year) points, so charts lacking that coverage are provably invalid and can be skipped
    when enumerating evidence sets. Decided from rows, so this is exact, not a heuristic.
    """
    entities, years = _required_points(question)
    need = {m: {(m, e, y) for e in entities for y in years} for m in question.requested_measures}
    return sorted(cid for cid, c in store.charts.items()
                  if c.lineage_group == question.lineage_group
                  or any(pts <= store.points(cid) for pts in need.values()))


def classify_pool(question: QuestionRecord, store: ProvenanceStore,
                  pool: Iterable[str] | None = None) -> dict[tuple[str, str], AlignmentVerdict]:
    """Oracle verdict for every unordered relevant pair in ``pool`` (sorted ID order)."""
    ids = relevant_chart_ids(question, store, pool)
    return {(i, j): validate_alignment(question, store.chart(i), store.chart(j), store)
            for i, j in itertools.combinations(ids, 2)}


def valid_evidence_sets(question: QuestionRecord, store: ProvenanceStore,
                        pool: Iterable[str] | None = None) -> list[list[str]]:
    return [list(p) for p, v in classify_pool(question, store, pool).items() if v.status == "valid"]
