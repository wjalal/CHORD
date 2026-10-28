"""Fallback hybrid from existing per-question rows (analysis only; no model is run).

    python scripts/hybrid_fallback.py --data-root /scratch/<user>/chord

The hybrid uses the derender-then-join selection, and when the join found no joinable set (its selected set has
join score 0) it uses a learned model's selection instead. The gate is the join's own public score, fixed on the
synthetic bridges (sg031) before track T4a was built; nothing is tuned. Each cell is the test strict success,
mean over seeds 42/43/44 of the learned model, with the seed range.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

A = "bm25_visible_text_ocr_"
# section -> (join (run, method, label) list, learned (run, method prefix, label) list)
CONFIGS = {
    "Clean v1 bridge (B, k = 50)": (
        [("evalsets_djoin_bridge_k50", "derender_join_vlmtable7b_bridge", "rule join, 7B tables")],
        [("evalsets_covpool4050_bridge_k50", "learned_setcovpool_so400m_ocr_bridge_s", "pool-negative set")]),
    "Clean v2 bridge (B, k = 80)": (
        [("evalsets_djoin_bridge2_k80", "derender_join_vlmtable7b_bridge2", "rule join, 7B tables")],
        [("evalsets_covpool4050_bridge2_k80", "learned_setcovpool50_so400m_ocr_bridge2_s", "pool-negative set")]),
    "Clean OWID bridge (B, k = 40)": (
        [("evalsets_djoin_pubbridge_k40", "derender_join_vlmtable7b_pubbridge", "rule join, 7B tables")],
        [("evalsets_covpool_pubbridge_k40", "learned_setcovpool_so400m_ocr_pubbridge_s", "pool-negative set")]),
    "T4a Stage A (k = 20)": (
        [("eval_t4a_owidg_k20", A + "derender_join_vlmtable7b_owidg", "frozen rule join"),
         ("eval_t4a_owidg_k20", A + "derender_join_vlmtable7b_owidg_llmparse", "frozen parsed join"),
         ("eval_t4a_owidg_vlmjoin_k20", A + "derender_join_vlmtable7b_owidg_llmparse_vlmschema", "VLM-schema join")],
        [("eval_t4a_owidg_zs_k20", A + "learned_pair_so400m_owidg_zs_s", "image-only pair, zero-shot"),
         ("eval_t4a_owidg_fewshot_k20", A + "learned_pair_so400m_owidg_k2_s", "image-only pair, N = 2"),
         ("eval_t4a_owidg_fewshot_k20", A + "learned_pair_so400m_owidg_k5_s", "image-only pair, N = 5"),
         ("eval_t4a_owidg_k20", A + "learned_pair_so400m_owidg_s", "image-only pair, N = 10")]),
    "T4a Stage B (k = 40)": (
        [("evalsets_t4a_owidgb_k40", "derender_join_vlmtable7b_owidgb", "frozen rule join"),
         ("evalsets_t4a_owidgb_k40", "derender_join_vlmtable7b_owidgb_llmparse", "frozen parsed join"),
         ("evalsets_t4a_owidgb_vlmjoin_k40", "derender_join_vlmtable7b_owidgb_llmparse_vlmschema", "VLM-schema join")],
        [("evalsets_t4a_owidgb_imgset_k40", "learned_set_so400m_owidgb_zs_s", "image-only set, zero-shot"),
         ("evalsets_t4a_owidgb_zs_k40", "learned_setcovpool_so400m_ocr_owidgb_zs_s", "pool-negative set, zero-shot"),
         ("evalsets_t4a_owidgb_fewshot_k40", "learned_setcovpool_so400m_ocr_owidgb_k2_s", "pool-negative set, N = 2"),
         ("evalsets_t4a_owidgb_fewshot_k40", "learned_setcovpool_so400m_ocr_owidgb_k5_s", "pool-negative set, N = 5"),
         ("evalsets_t4a_owidgb_k40", "learned_setcovpool_so400m_ocr_owidgb_s", "pool-negative set, N = 10")]),
}


def _jsonl(path: Path) -> dict:
    return {r["question_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def _acc(rows) -> float:
    return sum(bool(r["strict_composable_success"]) for r in rows) / len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    runs = Path(ap.parse_args().data_root) / "runs"
    out = ["| Section | Join | Join alone | No joinable set | Learned | Learned alone | Hybrid (seed range) |",
           "|---|---|---:|---:|---|---:|---|"]
    for section, (joins, learned) in CONFIGS.items():
        for jr, jm, jl in joins:
            p = runs / jr / "test"
            if not (p / "eval" / f"{jm}_rows.jsonl").exists():
                continue
            J, JS = _jsonl(p / "eval" / f"{jm}_rows.jsonl"), _jsonl(p / "selections" / f"{jm}.jsonl")
            gate = {q for q in J if not JS[q]["pair_compatibility"]}
            for lr, lm, ll in learned:
                if not (runs / lr / "test" / "eval" / f"{lm}42_rows.jsonl").exists():
                    continue
                hy, lo = [], []
                for s in (42, 43, 44):
                    L = _jsonl(runs / lr / "test" / "eval" / f"{lm}{s}_rows.jsonl")
                    lo.append(_acc(L.values()))
                    hy.append(_acc([L[q] if q in gate else J[q] for q in J]))
                out.append(f"| {section} | {jl} | {_acc(J.values()):.3f} | {len(gate)} / {len(J)} | {ll} | "
                           f"{sum(lo) / 3:.3f} | **{sum(hy) / 3:.3f}** ({min(hy):.3f}–{max(hy):.3f}) |")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
