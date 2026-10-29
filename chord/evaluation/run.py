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
                n_boot: int = 2000, learned: dict | None = None, hybrid_fallback: bool = False,
                hybrid_cascade: bool = False) -> dict:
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
    for name, stages in hybrid_methods(list(out), hybrid_fallback, hybrid_cascade, prefix=retriever + "_"):
        sels = chain_selections([out[n]["selections"] for n in stages], name)
        rows = evaluate_method(questions, ranked, sels, store, KS)
        out[name] = {"selections": sels, "rows": rows, "weights": {}, "summary": summarize(rows, KS, n_boot=n_boot,
                                                                                          seed=seed)}
    base = out[f"{retriever}_top2"]["rows"]
    for name, res in out.items():
        if name != f"{retriever}_top2":
            res["paired_vs_top2_strict_success"] = compare_methods(
                res["rows"], base, "strict_composable_success", n_boot=n_boot, seed=seed)
    return out


_COMBINED = ("fallback", "cascade")


def fallback_pairs(names) -> list[tuple[str, str]]:
    """(join, learned) method names to combine with ``fallback_selections``: every derender-then-join method
    with every learned pair / set model (hybrids, pairwise-mean and earlier fallbacks excluded)."""
    joins = [n for n in names if "derender_join" in n and not n.startswith(_COMBINED)]
    learned = [n for n in names if "learned_" in n and not n.startswith(_COMBINED + ("hybrid_",))
               and "best_pair" not in n]
    return [(j, m) for j in joins for m in learned]


def cascade_triples(names) -> list[tuple[str, str, str]]:
    """(rule join, VLM-schema join, learned) for ``cascade_selections``: each VLM-schema join whose rule-join
    base (the same tables, no parse) ran too, with every learned model."""
    out = []
    for vlm, m in fallback_pairs(names):
        rule = vlm.replace("_llmparse_vlmschema", "")
        if vlm.endswith("_vlmschema") and rule in names:
            out.append((rule, vlm, m))
    return out


def hybrid_methods(names, fallback: bool, cascade: bool, prefix: str = "") -> list[tuple[str, list[str]]]:
    """(method name, stage method names) for every requested combination of existing methods."""
    short = (lambda n: n.removeprefix(prefix))
    return ([(f"fallback__{short(j)}__{short(m)}", [j, m]) for j, m in fallback_pairs(names)] if fallback else []) \
        + ([(f"cascade__{short(v)}__{short(m)}", [r, v, m]) for r, v, m in cascade_triples(names)] if cascade else [])


def chain_selections(stages: list[dict], method: str) -> dict:
    """Each question takes the first stage whose selected set has a nonzero join score (a public signal), and the
    last stage (the learned model) when none has. ``score_components`` records the stage used."""
    from dataclasses import replace

    out = {}
    for qid in stages[0]:
        i = next((i for i, st in enumerate(stages[:-1]) if st[qid].pair_compatibility), len(stages) - 1)
        pick = stages[i][qid]
        out[qid] = replace(pick, method=method,
                           score_components={**pick.score_components, "fallback_used": i > 0, "stage": i})
    return out


def fallback_selections(join_sels: dict, learned_sels: dict, method: str) -> dict:
    """Extraction with a learned fallback: the join's selection, unless the join found no joinable set (its
    selected set has join score 0, a public signal), in which case the learned model's. The gate was fixed on
    the synthetic bridges before track T4a (``scripts/hybrid_fallback.py`` gives the same numbers from rows)."""
    return chain_selections([join_sels, learned_sels], method)


def cascade_selections(rule_sels: dict, vlm_sels: dict, learned_sels: dict, method: str) -> dict:
    """Rule join, then the VLM-schema join where the rule join found nothing joinable, then the learned model
    where both did (sg015; ``scripts/hybrid_fallback.py`` second table gives the same numbers from rows)."""
    return chain_selections([rule_sels, vlm_sels, learned_sels], method)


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
