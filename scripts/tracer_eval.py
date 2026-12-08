"""Lane TR read-out: pixel line tracer vs its base VLM table reader on the same questions (analysis only).

    python scripts/tracer_eval.py --data-root /scratch/<user>/chord

Pairs each traced table-qa run (``tableqatr_*``, lane TR) with the reference run it copied its settings from, and
reports reference-chart (gold_evidence) answers for both, the paired difference with a lineage bootstrap CI, under
the strict grade (primary) and the propagated gap grade (secondary; see density_sweep.py). Dense tracks are also
standardized to the n8 operation mix, as in the density sweep. Writes ``reports/tracer_eval.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import density_sweep as dsw  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
# (label, dataset, reference table-qa run, traced table-qa run)
PAIRS = [
    ("dense n8, A", "chartlake_lite_dense", "tableqaap_eval_dense_rrf_k20", "tableqatr_eval_dense_rrf_k20"),
    ("dense n8, B", "chartlake_lite_dense_bridge", "tableqaap_evalsets_denseb_rrf_k40", "tableqatr_evalsets_denseb_rrf_k40"),
    ("dense n2, A", "chartlake_lite_dense_n2", "tableqa_loratable7b_r42_eval_dense_n2_bm25_k20", "tableqatr_eval_dense_n2_bm25_k20"),
    ("dense n4, A", "chartlake_lite_dense_n4", "tableqa_loratable7b_r42_eval_dense_n4_bm25_k20", "tableqatr_eval_dense_n4_bm25_k20"),
    ("dense n12, A", "chartlake_lite_dense_n12", "tableqa_loratable7b_r42_t1536_eval_dense_n12_bm25_k20",
     "tableqatr_eval_dense_n12_bm25_k20"),
    ("dense n2, B", "chartlake_lite_dense_bridge_n2", "tableqa_loratable7b_r42_evalsets_denseb_n2_bm25_k40",
     "tableqatr_evalsets_denseb_n2_bm25_k40"),
    ("dense n4, B", "chartlake_lite_dense_bridge_n4", "tableqa_loratable7b_r42_evalsets_denseb_n4_bm25_k40",
     "tableqatr_evalsets_denseb_n4_bm25_k40"),
    ("T4a, A", "chartlake_lite_owidgrapher", "tableqaap_eval_t4a_owidg_frozenrrf_k20", "tableqatr_eval_t4a_owidg_frozenrrf_k20"),
    ("T4a, B", "chartlake_lite_owidgrapher_bridge", "tableqaap_evalsets_t4a_owidgb_frozenrrf_k40",
     "tableqatr_evalsets_t4a_owidgb_frozenrrf_k40"),
]


def rows(path: Path, ops: dict, cells: dict, grade: str) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        r["op"] = ops[r["question_id"]]
        if grade == "propagated" and r.get("answer_type") == "number":
            x = r.get("parsed")
            r["correct"] = x is not None and abs(float(x) - float(r["gold"])) <= max(0.1, 0.02 * cells[r["question_id"]])
        out[r["question_id"]] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--method", default="gold_evidence", help="rows file prefix (gold_evidence: reference charts)")
    ap.add_argument("--version", default="tr", choices=["tr", "tr2"], help="tr: lane TR (pre-registered); tr2: post-hoc v2")
    a = ap.parse_args()
    root = Path(a.data_root)
    runs = root / "runs"
    w8 = None
    q8 = root / "data" / "datasets" / "chartlake_lite_dense" / "questions" / "questions.jsonl"
    w8 = collections.Counter(json.loads(x)["program"].get("op") for x in q8.read_text().splitlines()
                             if json.loads(x)["split"] == "test")
    rng = np.random.default_rng(0)
    res = {}
    print(f"| Track | n | grade | LoRA (raw / std) | tracer (raw / std) | tracer - LoRA, std [95% CI] |")
    print("|---|---:|---|---|---|---|")
    for label, ds, ref, tr in PAIRS:
        tr = tr.replace("tableqatr_", f"tableqa{a.version}_")
        f_ref, f_tr = runs / ref / f"{a.method}_rows.jsonl", runs / tr / f"{a.method}_rows.jsonl"
        if not (f_ref.exists() and f_tr.exists()):
            print(f"| {label} | missing | | | | |")
            continue
        qf = root / "data" / "datasets" / ds / "questions" / "questions.jsonl"
        ops = {json.loads(x)["question_id"]: json.loads(x)["program"].get("op") for x in qf.read_text().splitlines()}
        cells = dsw.gap_cells(qf, "test")
        for grade in ("strict", "propagated"):
            A, B = rows(f_ref, ops, cells, grade), rows(f_tr, ops, cells, grade)
            common = sorted(set(A) & set(B))
            ra, rb = [A[q] for q in common], [B[q] for q in common]
            pr = [{"lineage_group": x["lineage_group"], "op": x["op"],
                   "correct": float(y["correct"]) - float(x["correct"])} for x, y in zip(ra, rb)]
            raw = lambda rs: float(np.mean([r["correct"] for r in rs]))  # noqa: E731
            std = lambda rs: dsw.standardized(rs, w8)  # noqa: E731
            d = dsw.boot(pr, std, rng)
            lo, hi = np.quantile(d, [.025, .975])
            e = {"n": len(common), "lora_raw": raw(ra), "lora_std": std(ra), "tracer_raw": raw(rb), "tracer_std": std(rb),
                 "diff_std": std(pr), "ci": [float(lo), float(hi)], "diff_raw": raw(pr)}
            res[f"{label}/{grade}"] = e
            print(f"| {label} | {e['n']} | {grade} | {e['lora_raw']:.3f} / {e['lora_std']:.3f} | {e['tracer_raw']:.3f} / "
                  f"{e['tracer_std']:.3f} | {e['diff_std']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    (REPO / "reports" / f"tracer_eval{'' if a.version == 'tr' else '_v2'}{'' if a.method == 'gold_evidence' else '_' + a.method}.json").write_text(
        json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
