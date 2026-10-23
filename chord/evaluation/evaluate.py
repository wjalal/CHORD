"""One evaluation pipeline for every method: a row per question, summaries derived from rows.

Only this module (and data generation) may combine selections with private provenance.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from chord.evaluation.metrics import (any_valid_set_within, exact_set, gold_chart_recall,
                                      mean_ignore_none, perfect_set_recall, set_prf, twin_confusion)
from chord.evaluation.uncertainty import group_bootstrap, paired_group_bootstrap
from chord.programs.oracle import judge_evidence_set
from chord.provenance import ProvenanceStore
from chord.schemas import QuestionRecord, SelectionRecord

MEASURE_REASONS = {"normalized_vs_absolute_no_base", "per_capita_vs_absolute_no_denominator",
                   "incommensurate_units", "measure_definition_mismatch"}


def failure_category(row: dict, reasons: list[str], status: str) -> str:
    if row["strict_composable_success"]:
        return "success"
    if not row["any_valid_set_in_pool"]:
        return "candidate_retrieval_failure"
    if row["abstained"]:
        return "abstained"
    if row["twin_confusion"]:
        return "invalid_twin_preferred"
    if status == "ambiguous":
        return "oracle_label_ambiguity"
    rs = set(reasons)
    if "missing_required_year" in rs:
        return "temporal_mismatch"
    if "missing_required_entity" in rs:
        return "entity_mismatch"
    if rs & MEASURE_REASONS:
        return "measure_unit_mismatch"
    if "duplicate_measure_role" in rs:
        return "redundant_same_measure"
    if "unrelated_measure" in rs:
        return "irrelevant_chart"
    return "other"


def evaluate_question(q: QuestionRecord, ranked: list[tuple[str, float]], sel: SelectionRecord,
                      store: ProvenanceStore, ks=(10, 20, 50)) -> dict:
    ranked_ids = [c for c, _ in ranked]
    gold = q.gold_chart_ids
    valid_sets = [gold] + q.alternate_evidence_sets
    row = {"question_id": q.question_id, "method": sel.method, "split": q.split,
           "operation": q.operation, "lineage_group": q.lineage_group,
           "gold_size": len(gold), "selected_size": len(sel.selected_chart_ids),
           "n_ranked": len(ranked_ids), "n_candidates": len(sel.candidate_ids)}
    for k in ks:
        row[f"gold_chart_recall@{k}"] = gold_chart_recall(ranked_ids, gold, k)
        row[f"perfect_gold_set_recall@{k}"] = perfect_set_recall(ranked_ids, gold, k)
    row["gold_in_pool"] = set(gold) <= set(sel.candidate_ids)
    row["any_valid_set_in_pool"] = any_valid_set_within(valid_sets, sel.candidate_ids)
    selected = sel.selected_chart_ids
    p, r, f1 = set_prf(selected, gold)
    row.update({"selected": selected, "set_precision": p, "set_recall": r, "set_f1": f1,
                "exact_gold_set": exact_set(selected, gold),
                "perfect_gold_set_recall@B": set(gold) <= set(selected),
                "abstained": sel.abstained, "operation_parsed": sel.operation_estimate,
                "operation_correct": sel.operation_estimate == q.operation,
                "twin_confusion": twin_confusion(selected, q.adversarial_chart_ids),
                "pair_compatibility": sel.pair_compatibility, "latency_ms": sel.latency_ms})
    judgment = judge_evidence_set(q, selected, store)
    row["strict_composable_success"] = judgment["strict_success"]
    row["oracle_status"] = judgment["status"]
    row["oracle_reasons"] = judgment["reason_codes"]
    row["failure_category"] = failure_category(row, judgment["reason_codes"], judgment["status"])
    return row


def evaluate_method(questions: list[QuestionRecord], ranked: dict[str, list],
                    selections: dict[str, SelectionRecord], store: ProvenanceStore,
                    ks=(10, 20, 50)) -> list[dict]:
    return [evaluate_question(q, ranked[q.question_id], selections[q.question_id], store, ks)
            for q in sorted(questions, key=lambda q: q.question_id)]


SUMMARY_METRICS = ["strict_composable_success", "perfect_gold_set_recall@B", "exact_gold_set",
                   "set_precision", "set_recall", "set_f1", "twin_confusion", "gold_in_pool",
                   "any_valid_set_in_pool", "operation_correct", "abstained"]


def summarize(rows: list[dict], ks=(10, 20, 50), n_boot: int = 2000, seed: int = 0) -> dict:
    metrics = SUMMARY_METRICS + [f"gold_chart_recall@{k}" for k in ks] + [
        f"perfect_gold_set_recall@{k}" for k in ks]
    groups = [r["lineage_group"] for r in rows]
    out = {"n_questions": len(rows), "metrics": {}, "by_operation": {}, "failures": {}}
    for m in metrics:
        vals = [r[m] for r in rows]
        out["metrics"][m] = group_bootstrap(vals, groups, n_boot=n_boot, seed=seed)
    by_op = defaultdict(list)
    for r in rows:
        by_op[r["operation"]].append(r)
    for op, rs in sorted(by_op.items()):
        out["by_operation"][op] = {
            m: dict(zip(("mean", "n"), mean_ignore_none(r[m] for r in rs)))
            for m in ("strict_composable_success", "twin_confusion", "any_valid_set_in_pool")}
    sizes = sorted({r.get("gold_size", 2) for r in rows})
    if len(sizes) > 1:
        out["by_gold_size"] = {
            str(s): {m: dict(zip(("mean", "n"), mean_ignore_none(
                r[m] for r in rows if r.get("gold_size", 2) == s)))
                for m in ("strict_composable_success", "exact_gold_set", "twin_confusion")}
            for s in sizes}
        out["by_gold_size"]["size_accuracy"] = mean_ignore_none(
            r["selected_size"] == r["gold_size"] for r in rows)[0]
    out["failures"] = dict(Counter(r["failure_category"] for r in rows))
    lat = sorted(r["latency_ms"] for r in rows)
    out["latency_ms_median"] = lat[len(lat) // 2] if lat else None
    return out


def compare_methods(rows_a: list[dict], rows_b: list[dict], metric: str, **kwargs) -> dict:
    a = {r["question_id"]: r[metric] for r in rows_a}
    b = {r["question_id"]: r[metric] for r in rows_b}
    groups = {r["question_id"]: r["lineage_group"] for r in rows_a}
    return paired_group_bootstrap(a, b, groups, **kwargs)
