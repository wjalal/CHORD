"""Run every selection method on identical candidate pools and budgets, per split."""

from __future__ import annotations

from chord.evaluation.evaluate import compare_methods, evaluate_method, summarize
from chord.selection.diversity import select_mmr
from chord.selection.oracle_selector import OracleCompatibilityScorer, RandomPairScorer
from chord.selection.pair_search import SelectionWeights, select_evidence

KS = (10, 20, 50)
BETAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def _select_all(questions, ranked, corpus, k, name, scorer, weights) -> dict:
    sels = {}
    for q in questions:
        pq, cands = q.to_public(), ranked[q.question_id][:k]
        sels[q.question_id] = (select_mmr(pq, cands, corpus, method=name) if scorer == "mmr"
                               else select_evidence(pq, cands, scorer, budget=2, weights=weights,
                                                    method=name, corpus=corpus))
    return sels


def tune_beta(questions, ranked, corpus, store, scorer, k: int, betas=BETAS) -> tuple[float, dict]:
    """Pick the compatibility weight on DEV strict success (ties -> smaller beta)."""
    table = {}
    for beta in betas:
        sels = _select_all(questions, ranked, corpus, k, "tune", scorer, SelectionWeights(beta=beta))
        rows = evaluate_method(questions, ranked, sels, store, KS)
        table[beta] = sum(r["strict_composable_success"] for r in rows) / max(1, len(rows))
    best = max(betas, key=lambda b: (table[b], -b))
    return best, table


def run_methods(questions, ranked: dict, corpus, store, retriever: str, k: int, seed: int,
                n_boot: int = 2000, learned: dict | None = None) -> dict:
    """``questions`` are private records (for the evaluator); selectors only see ``to_public()``.
    ``learned`` maps a name to (PairScorer, SelectionWeights) whose weights were fixed on dev."""
    qmap = {q.question_id: q for q in questions}
    default = SelectionWeights()
    methods = {
        f"{retriever}_top2": (None, default),
        f"{retriever}_mmr": ("mmr", default),
        f"{retriever}_random_edges": (RandomPairScorer(seed), default),
        f"{retriever}_oracle_compat_UPPER_BOUND":
            (OracleCompatibilityScorer(store, qmap, i_understand_this_is_an_upper_bound=True), default),
    }
    for name, (scorer, weights) in (learned or {}).items():
        methods[f"{retriever}_{name}"] = (scorer, weights)
    out = {}
    for name, (scorer, weights) in methods.items():
        sels = _select_all(questions, ranked, corpus, k, name, scorer, weights)
        rows = evaluate_method(questions, ranked, sels, store, KS)
        out[name] = {"selections": sels, "rows": rows, "weights": vars(weights),
                     "summary": summarize(rows, KS, n_boot=n_boot, seed=seed)}
    base = out[f"{retriever}_top2"]["rows"]
    for name, res in out.items():
        if name != f"{retriever}_top2":
            res["paired_vs_top2_strict_success"] = compare_methods(
                res["rows"], base, "strict_composable_success", n_boot=n_boot, seed=seed)
    return out


def _fmt(stat: dict) -> str:
    if stat is None or stat.get("mean") is None:
        return "n/a"
    ci = f" [{stat['lo']:.3f}, {stat['hi']:.3f}]" if stat.get("lo") is not None else ""
    return f"{stat['mean']:.3f}{ci}"


def report_markdown(title: str, meta: dict, by_split: dict) -> str:
    cols = ["strict_composable_success", "twin_confusion", "perfect_gold_set_recall@B",
            "any_valid_set_in_pool", "gold_chart_recall@10", "perfect_gold_set_recall@20"]
    lines = [f"# {title}", ""] + [f"- {k}: `{v}`" for k, v in meta.items()]
    for split, res in by_split.items():
        n = next(iter(res.values()))["summary"]["n_questions"]
        groups = next(iter(res.values()))["summary"]["metrics"]["strict_composable_success"]["n_groups"]
        lines += ["", f"## {split} (n={n} questions, {groups} lineage groups; 95% group-bootstrap CI)",
                  "", "| method | " + " | ".join(cols) + " | Δ strict vs top-2 |",
                  "|---|" + "---|" * (len(cols) + 1)]
        for name, r in res.items():
            m = r["summary"]["metrics"]
            lines.append(f"| {name} | " + " | ".join(_fmt(m[c]) for c in cols) + " | "
                         + _fmt(r.get("paired_vs_top2_strict_success")) + " |")
        lines += ["", "Failure categories:"]
        lines += [f"- {name}: {r['summary']['failures']}" for name, r in res.items()]
    return "\n".join(lines) + "\n"
