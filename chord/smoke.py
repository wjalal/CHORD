"""Offline end-to-end smoke run: fixture -> render -> questions -> retrieval -> selection ->
independent oracle judgment -> JSON report. No network, no GPU."""

from __future__ import annotations

from collections import Counter, defaultdict

from chord.cluster.manifest import RunExistsError, create_run, finalize_run
from chord.data.build import BuildConfig, build_or_reuse, load_dataset
from chord.evaluation.evaluate import compare_methods, evaluate_method, summarize
from chord.io import atomic_write_text, read_jsonl, write_json, write_jsonl
from chord.programs.oracle import validate_alignment
from chord.programs.taxonomy import parse_operation
from chord.retrieval.base import RandomRetriever, retrieve_all
from chord.retrieval.bm25 import BM25Retriever
from chord.schemas import QuestionRecord, to_dict
from chord.selection.oracle_selector import OracleCompatibilityScorer, RandomPairScorer
from chord.selection.diversity import select_mmr
from chord.selection.pair_search import select_evidence
from chord.storage import DataRoot

KS = (10, 20, 50)


def expected_twin_status(mutation: str, params: dict, q: QuestionRecord) -> str:
    """Design intent for each mutation, stated independently of the validator's code path."""
    point_entity = q.program.get("entity")
    if mutation in ("log_display", "chart_type_variant", "unit_convert"):
        return "valid"
    if mutation in ("time_slice", "measure_swap"):
        return "invalid"
    if mutation == "index_normalize":
        return "valid" if q.operation == "trend_alignment" else "invalid"
    if mutation == "entity_drop":
        if point_entity is None:                     # argmax/argmin over all entities
            return "invalid"
        return "invalid" if params["dropped_entity"] == point_entity else "valid"
    raise ValueError(mutation)


def twin_semantics_check(ds, mutations: dict[str, dict]) -> tuple[list[dict], dict]:
    store = ds.store
    mismatches, table = [], defaultdict(Counter)
    for q in ds.questions:
        a, b = q.gold_chart_ids
        for cid, c in store.charts.items():
            if c.counterfactual_of not in (a, b) or c.lineage_group != q.lineage_group:
                continue
            other = b if c.counterfactual_of == a else a
            v = validate_alignment(q, c, store.chart(other), store)
            want = expected_twin_status(c.mutation, mutations[cid], q)
            table[f"{c.mutation}|{q.operation}"][v.status] += 1
            if v.status != want:
                mismatches.append({"question_id": q.question_id, "chart_id": cid,
                                   "mutation": c.mutation, "expected": want, "got": v.status,
                                   "reasons": v.reason_codes})
    return mismatches, {k: dict(v) for k, v in sorted(table.items())}


def run_smoke(data_root: DataRoot, output_rel: str, seed: int = 42, n_families: int = 3,
              k: int = 20, overwrite: bool = False, owner: str = "local") -> dict:
    out = data_root.path(output_rel)
    if (out / "report.json").exists() and not overwrite:
        raise RunExistsError(f"{output_rel}/report.json exists; pass --overwrite for fixtures")
    params = {"seed": seed, "n_families": n_families, "k": k}
    dataset_rel = f"{output_rel}/dataset"
    build = build_or_reuse(data_root, dataset_rel, BuildConfig(n_families=n_families, seed=seed),
                           overwrite=overwrite)
    create_run(data_root, output_rel, owner, params, build["dataset_hash"], exist_ok=True)

    ds = load_dataset(data_root, dataset_rel, verify=True)
    store, questions = ds.store, ds.questions
    corpus = store.public_corpus()
    public = ds.public_questions()
    qmap = ds.questions_by_id()
    kmax = max(KS)

    retrievers = {"random": RandomRetriever(seed), "bm25": BM25Retriever()}
    ranked = {}
    for name, r in retrievers.items():
        ranked[name] = retrieve_all(r.fit_or_load(corpus), public, kmax)
        write_jsonl(data_root.path(f"{output_rel}/retrieval/topk_{name}.jsonl"),
                    [{"question_id": qid, "method": r.name, "modality": r.modality,
                      "index_hash": r.index_hash(), "topk": hits}
                     for qid, hits in sorted(ranked[name].items())])

    oracle = OracleCompatibilityScorer(store, qmap, i_understand_this_is_an_upper_bound=True)
    methods = {
        "B0_random_top2": ("random", None),
        "B1_bm25_top2": ("bm25", None),
        "B1m_bm25_mmr_top2": ("bm25", "mmr"),
        "B1r_bm25_random_edges": ("bm25", RandomPairScorer(seed)),
        "B5_bm25_oracle_compat_UPPER_BOUND": ("bm25", oracle),
    }
    rows_by_method, summaries = {}, {}
    for name, (ret, scorer) in methods.items():
        if scorer == "mmr":
            sels = {q.question_id: select_mmr(q, ranked[ret][q.question_id][:k], corpus, method=name)
                    for q in public}
        else:
            sels = {q.question_id: select_evidence(q, ranked[ret][q.question_id][:k], scorer,
                                                   budget=2, method=name, corpus=corpus)
                    for q in public}
        rows = evaluate_method(questions, ranked[ret], sels, store, KS)
        rows_by_method[name] = rows
        summaries[name] = summarize(rows, KS, n_boot=1000, seed=seed)
        write_jsonl(data_root.path(f"{output_rel}/selections/{name}.jsonl"),
                    [to_dict(s) for _, s in sorted(sels.items())])
        write_jsonl(data_root.path(f"{output_rel}/eval/{name}_rows.jsonl"), rows)

    mutation_params = {c: {} for c in store.charts}
    for m in read_jsonl(data_root.path(f"{dataset_rel}/provenance/mutations.jsonl")):
        mutation_params[m["chart_id"]] = m["params"]
    mismatches, semantics = twin_semantics_check(ds, mutation_params)
    parser_errors = [q.question_id for q in questions if parse_operation(q.question) != q.operation]
    checks = [
        {"name": "dataset_has_charts_and_questions",
         "passed": build["n_charts"] >= 20 and build["n_questions"] >= 15,
         "detail": {"n_charts": build["n_charts"], "n_questions": build["n_questions"]}},
        {"name": "twin_verdicts_match_design_intent", "passed": not mismatches,
         "detail": mismatches[:20]},
        {"name": "every_question_has_a_planted_invalid_twin",
         "passed": all(q.adversarial_chart_ids for q in questions),
         "detail": sum(1 for q in questions if not q.adversarial_chart_ids)},
        {"name": "valid_lookalikes_present (log axis / unit conversion stay valid)",
         "passed": any(q.valid_lookalike_chart_ids for q in questions), "detail": None},
        {"name": "operation_parser_matches_templates", "passed": not parser_errors,
         "detail": parser_errors[:20]},
        {"name": "no_split_leakage", "passed": build["leakage"]["status"] == "pass",
         "detail": build["leakage"]},
        {"name": "oracle_upper_bound_never_below_independent_top2_on_success",
         "passed": summaries["B5_bm25_oracle_compat_UPPER_BOUND"]["metrics"]
         ["strict_composable_success"]["mean"] >= summaries["B1_bm25_top2"]["metrics"]
         ["strict_composable_success"]["mean"],
         "detail": "sanity check of the selector, not a research result"},
    ]
    comparison = compare_methods(rows_by_method["B5_bm25_oracle_compat_UPPER_BOUND"],
                                 rows_by_method["B1_bm25_top2"], "strict_composable_success",
                                 n_boot=1000, seed=seed)
    report = {
        "output_rel": output_rel, "dataset": {k2: v for k2, v in build.items()},
        "candidate_k": k, "budget": 2, "ks": list(KS), "summaries": summaries,
        "paired_B5_minus_B1_strict_success": comparison, "twin_semantics": semantics,
        "checks": checks, "all_checks_passed": all(c["passed"] for c in checks),
        "caveat": "Synthetic offline fixture with fictional entities; numbers validate the "
                  "pipeline, not the research hypothesis.",
    }
    write_json(out / "report.json", report)
    atomic_write_text(out / "report.md", render_report_md(report))
    finalize_run(data_root, output_rel, "completed" if report["all_checks_passed"] else "failed_checks",
                 metrics={m: s["metrics"] for m, s in summaries.items()})
    return report


def _fmt(stat: dict) -> str:
    if stat["mean"] is None:
        return "n/a"
    ci = f" [{stat['lo']:.2f}, {stat['hi']:.2f}]" if stat["lo"] is not None else ""
    return f"{stat['mean']:.3f}{ci} (n={stat['n']}, g={stat['n_groups']})"


def render_report_md(report: dict) -> str:
    d = report["dataset"]
    lines = ["# CHORD smoke report (offline fixture)", "", f"> {report['caveat']}", "",
             f"- dataset: `{d['dataset_rel']}` hash `{d['dataset_hash'][:16]}`",
             f"- charts: {d['n_charts']}, questions: {d['n_questions']} "
             f"(rejected {d['n_rejected']}), candidate K={report['candidate_k']}, B=2", "",
             "## Checks", ""]
    lines += [f"- [{'x' if c['passed'] else ' '}] {c['name']}" for c in report["checks"]]
    cols = ["strict_composable_success", "perfect_gold_set_recall@B", "twin_confusion",
            "any_valid_set_in_pool", "gold_chart_recall@10"]
    lines += ["", "## Methods (mean [95% group-bootstrap CI], n, groups)", "",
              "| method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, s in report["summaries"].items():
        lines.append(f"| {name} | " + " | ".join(_fmt(s["metrics"][c]) for c in cols) + " |")
    lines += ["", "## Failure categories", ""]
    for name, s in report["summaries"].items():
        lines.append(f"- {name}: {s['failures']}")
    lines += ["", "## Twin verdicts by mutation|operation", ""]
    lines += [f"- {k}: {v}" for k, v in report["twin_semantics"].items()]
    return "\n".join(lines) + "\n"
