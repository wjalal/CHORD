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

# Cascade (sg015): rule join, then the VLM-schema join where the rule join abstains, then the learned model where
# both abstain. Same gate (join score 0) at each step. The order is a structural choice made after the sg033 runs
# (the VLM-schema join is confidently wrong on our renderer); it is not tuned.
# section -> (rule join (run, method), VLM-schema join (run, method), learned (run, method prefix, label) list)
CASCADES = {
    "Clean WDI v1 A (k = 20)": (
        ("eval_vlmjoin_wdi_v1_k20", A + "derender_join_vlmtable7b_wdi_v1"),
        ("eval_vlmjoin_wdi_v1_k20", A + "derender_join_vlmtable7b_wdi_v1_llmparse_vlmschema"),
        [("eval_wdi_v1_bm25ocr", A + "learned_pair_so400m_ocr_wdi_v1_s", "pair + OCR"),
         ("eval_wdi_v1_bm25ocr", A + "learned_pair_so400m_wdi_v1_s", "image-only pair")]),
    "Clean v1 bridge (B, k = 50)": (
        ("evalsets_hyvlm_bridge_k50", "derender_join_vlmtable7b_bridge"),
        ("evalsets_hyvlm_bridge_k50", "derender_join_vlmtable7b_bridge_llmparse_vlmschema"),
        [("evalsets_hyvlm_bridge_k50", "learned_setcovpool_so400m_ocr_bridge_s", "pool-negative set")]),
    "Clean OWID bridge (B, k = 40)": (
        ("evalsets_hyvlm_pubbridge_k40", "derender_join_vlmtable7b_pubbridge"),
        ("evalsets_hyvlm_pubbridge_k40", "derender_join_vlmtable7b_pubbridge_llmparse_vlmschema"),
        [("evalsets_hyvlm_pubbridge_k40", "learned_setcovpool_so400m_ocr_pubbridge_s", "pool-negative set")]),
    "T4a Stage A (k = 20)": (
        ("eval_t4a_owidg_k20", A + "derender_join_vlmtable7b_owidg"),
        ("eval_t4a_owidg_vlmjoin_k20", A + "derender_join_vlmtable7b_owidg_llmparse_vlmschema"),
        [("eval_t4a_owidg_zs_k20", A + "learned_pair_so400m_owidg_zs_s", "image-only pair, zero-shot"),
         ("eval_t4a_owidg_fewshot_k20", A + "learned_pair_so400m_owidg_k2_s", "image-only pair, N = 2")]),
    "T4a Stage B (k = 40)": (
        ("evalsets_t4a_owidgb_k40", "derender_join_vlmtable7b_owidgb"),
        ("evalsets_t4a_owidgb_vlmjoin_k40", "derender_join_vlmtable7b_owidgb_llmparse_vlmschema"),
        [("evalsets_t4a_owidgb_imgset_k40", "learned_set_so400m_owidgb_zs_s", "image-only set, zero-shot"),
         ("evalsets_t4a_owidgb_zs_k40", "learned_setcovpool_so400m_ocr_owidgb_zs_s", "pool-negative set, zero-shot"),
         ("evalsets_t4a_owidgb_fewshot_k40", "learned_setcovpool_so400m_ocr_owidgb_k2_s", "pool-negative set, N = 2")]),
    "Clean OWID A (k = 20)": (
        ("eval_vlmjoin_pubhold_k20", A + "derender_join_vlmtable7b_pubhold"),
        ("eval_vlmjoin_pubhold_k20", A + "derender_join_vlmtable7b_pubhold_llmparse_vlmschema"),
        [("eval_vlmjoin_pubhold_k20", A + "learned_pair_so400m_pubhold_s", "image-only pair")]),
}
# The same cascades with other inputs (sg015): paraphrased questions (T1, lane T1V) and a 32B schema reader (S32).
# (section, run, method prefix, dataset tag, learned (method prefix, label) list); all methods come from one run.
_ONE_RUN = [
    ("T1 WDI v1 A", "eval_vlmjoin_t1para_wdi_v1_k20", A, "wdi_v1", [("learned_pair_so400m_ocr_wdi_v1_s", "pair + OCR")]),
    ("T1 OWID A", "eval_vlmjoin_t1para_pubhold_k20", A, "pubhold", [("learned_pair_so400m_pubhold_s", "image-only pair")]),
    ("T1 v1 bridge", "evalsets_vlmjoin_t1para_bridge_k50", "", "bridge",
     [("learned_setcovpool_so400m_ocr_bridge_s", "pool-negative set")]),
    ("T1 OWID bridge", "evalsets_vlmjoin_t1para_pubbridge_k40", "", "pubbridge",
     [("learned_setcovpool_so400m_ocr_pubbridge_s", "pool-negative set")]),
    ("32B reader: clean WDI v1 A", "eval_vlm32join_wdi_v1_k20", A, "wdi_v1",
     [("learned_pair_so400m_ocr_wdi_v1_s", "pair + OCR")]),
    ("32B reader: clean v1 bridge", "evalsets_vlm32join_bridge_k50", "", "bridge",
     [("learned_setcovpool_so400m_ocr_bridge_s", "pool-negative set")]),
    ("32B reader: clean OWID bridge", "evalsets_vlm32join_pubbridge_k40", "", "pubbridge",
     [("learned_setcovpool_so400m_ocr_pubbridge_s", "pool-negative set")]),
    ("32B reader: clean OWID A", "eval_vlm32join_pubhold_k20", A, "pubhold",
     [("learned_pair_so400m_pubhold_s", "image-only pair")]),
    ("32B reader: T1 WDI v1 A", "eval_vlm32join_t1para_wdi_v1_k20", A, "wdi_v1",
     [("learned_pair_so400m_ocr_wdi_v1_s", "pair + OCR")]),
    ("32B reader: T1 OWID A", "eval_vlm32join_t1para_pubhold_k20", A, "pubhold",
     [("learned_pair_so400m_pubhold_s", "image-only pair")]),
    ("32B reader: T1 v1 bridge", "evalsets_vlm32join_t1para_bridge_k50", "", "bridge",
     [("learned_setcovpool_so400m_ocr_bridge_s", "pool-negative set")]),
    ("32B reader: T1 OWID bridge", "evalsets_vlm32join_t1para_pubbridge_k40", "", "pubbridge",
     [("learned_setcovpool_so400m_ocr_pubbridge_s", "pool-negative set")]),
    ("32B reader: T4a A", "eval_t4a_owidg_vlm32join_k20", A, "owidg",
     [("learned_pair_so400m_owidg_zs_s", "image-only pair, zero-shot"),
      ("learned_pair_so400m_owidg_k2_s", "image-only pair, N = 2")]),
    ("32B reader: T4a B", "evalsets_t4a_owidgb_vlm32join_k40", "", "owidgb",
     [("learned_set_so400m_owidgb_zs_s", "image-only set, zero-shot"),
      ("learned_setcovpool_so400m_ocr_owidgb_zs_s", "pool-negative set, zero-shot"),
      ("learned_setcovpool_so400m_ocr_owidgb_k2_s", "pool-negative set, N = 2")]),
]
for _sec, _run, _a, _t, _learned in _ONE_RUN:
    CASCADES[_sec] = ((_run, f"{_a}derender_join_vlmtable7b_{_t}"),
                      (_run, f"{_a}derender_join_vlmtable7b_{_t}_llmparse_vlmschema"),
                      [(_run, _a + m, label) for m, label in _learned])
# Frozen pipeline (sg010: 32B schema reader + LoRA y-axis, LoRA tables in the join) and T4a x paraphrase (sg027),
# with the joins from those runs.
for _sec, _run, _tab, _base in [
        ("Frozen pipeline: clean v1 bridge", "evalsets_frozen_bridge_k50", "loratable7b_owidg_zs_bridge",
         ("evalsets_hyvlm_bridge_k50", "learned_setcovpool_so400m_ocr_bridge_s")),
        ("Frozen pipeline: clean OWID bridge", "evalsets_frozen_pubbridge_k40", "loratable7b_owidg_zs_pubbridge",
         ("evalsets_hyvlm_pubbridge_k40", "learned_setcovpool_so400m_ocr_pubbridge_s")),
        ("Frozen pipeline: T4a B", "evalsets_t4a_owidgb_frozen_k40", "loratable7b_owidg_zs_owidgb",
         ("evalsets_t4a_owidgb_zs_k40", "learned_setcovpool_so400m_ocr_owidgb_zs_s")),
        ("T4a x paraphrase B, 7B reader", "evalsets_t4a_para_vlmcascade_k40", "vlmtable7b_owidgb",
         ("evalsets_t4a_para_vlmcascade_k40", "learned_setcovpool_so400m_ocr_owidgb_zs_s")),
        ("T4a x paraphrase B, 32B reader", "evalsets_t4a_para_vlm32cascade_k40", "vlmtable7b_owidgb",
         ("evalsets_t4a_para_vlm32cascade_k40", "learned_setcovpool_so400m_ocr_owidgb_zs_s")),
        ("Frozen pipeline: T4a x paraphrase B", "evalsets_t4a_para_frozen_k40", "loratable7b_owidg_zs_owidgb",
         ("evalsets_t4a_para_frozen_k40", "learned_setcovpool_so400m_ocr_owidgb_zs_s"))]:
    CASCADES[_sec] = ((_run, f"derender_join_{_tab}"), (_run, f"derender_join_{_tab}_llmparse_vlmschema"),
                      [(*_base, "pool-negative set" + (", zero-shot" if "owidgb" in _base[1] else ""))])
# Stage B training blueprint (sg045, lane SB): the pool-negative set recipe plus a listwise loss with the
# relevance-only top-2 / top-3 sets (lw), caption dropout on the OCR-text embedding (cd), or both (lwcd).
_SB = [("lw", "listwise"), ("cd", "caption dropout"), ("lwcd", "listwise + caption dropout")]
for _run, _t, _secs in [
        ("evalsets_sb_owidgb_zs_k40", "owidgb_zs", ["T4a Stage B (k = 40)", "32B reader: T4a B", "Frozen pipeline: T4a B"]),
        ("evalsets_sb_owidgb_zs_para_k40", "owidgb_zs", ["T4a x paraphrase B, 7B reader", "T4a x paraphrase B, 32B reader",
                                                         "Frozen pipeline: T4a x paraphrase B"]),
        ("evalsets_sb_bridge_k50", "bridge", ["Clean v1 bridge (B, k = 50)", "32B reader: clean v1 bridge",
                                              "Frozen pipeline: clean v1 bridge"]),
        ("evalsets_sb_pubbridge_k40", "pubbridge", ["Clean OWID bridge (B, k = 40)", "32B reader: clean OWID bridge",
                                                    "Frozen pipeline: clean OWID bridge"])]:
    for _sec in _secs:
        CASCADES[_sec][2].extend((_run, f"learned_set{v}_so400m_ocr_{_t}_s", f"{label} set" +
                                  (", zero-shot" if _t.endswith("_zs") else "")) for v, label in _SB)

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
    out = ["", "| Section | Rule join | VLM join | Rule abstains / then VLM abstains | Learned | Learned alone | "
           "Rule + learned | VLM + learned | Cascade (seed range) |", "|---|---:|---:|---:|---|---:|---:|---:|---|"]
    for section, ((rr, rm), (vr, vm), learned) in CASCADES.items():
        paths = [runs / r / "test" for r in (rr, vr)]
        if not all((p / "eval" / f"{m}_rows.jsonl").exists() for p, m in zip(paths, (rm, vm))):
            continue
        (R, RS), (V, VS) = [(_jsonl(p / "eval" / f"{m}_rows.jsonl"), _jsonl(p / "selections" / f"{m}.jsonl"))
                            for p, m in zip(paths, (rm, vm))]
        r_gate = {q for q in R if not RS[q]["pair_compatibility"]}
        v_gate = {q for q in V if not VS[q]["pair_compatibility"]}
        for lr, lm, ll in learned:
            if not (runs / lr / "test" / "eval" / f"{lm}42_rows.jsonl").exists():
                continue
            lo, rl, vl, cas = [], [], [], []
            for s in (42, 43, 44):
                L = _jsonl(runs / lr / "test" / "eval" / f"{lm}{s}_rows.jsonl")
                lo.append(_acc(L.values()))
                rl.append(_acc([L[q] if q in r_gate else R[q] for q in R]))
                vl.append(_acc([L[q] if q in v_gate else V[q] for q in V]))
                cas.append(_acc([R[q] if q not in r_gate else V[q] if q not in v_gate else L[q] for q in R]))
            out.append(f"| {section} | {_acc(R.values()):.3f} | {_acc(V.values()):.3f} | {len(r_gate)} / "
                       f"{len(r_gate & v_gate)} of {len(R)} | {ll} | {sum(lo) / 3:.3f} | {sum(rl) / 3:.3f} | "
                       f"{sum(vl) / 3:.3f} | **{sum(cas) / 3:.3f}** ({min(cas):.3f}–{max(cas):.3f}) |")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
