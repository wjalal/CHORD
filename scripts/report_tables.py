"""Rebuild the report's metric tables from pinned run directories (no training, no network).

    python scripts/report_tables.py --data-root /scratch/<user>/chord > reports/tables_generated.md

Each cell is the test-split mean over the methods matching a key prefix (one per seed), shown as
mean ± std when there are several seeds. Missing runs print as "—", so the script also works on a
partial data root. Stage B cells give all / 2-chart / 3-chart strict composable success.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

A = "bm25_visible_text_ocr_"
LLM7, LLM32 = "llm_listwise_Qwen2.5-VL-7B-Instruct", "llm_listwise_Qwen2.5-VL-32B-Instruct"

# Stage A: two-chart questions, B = 2, BM25+OCR top-20 pools. column -> {row: (run, method prefix)}
STAGE_A_COLS = {
    "WDI v1 (n=206)": ("wdi_v1", "eval_wdi_v1_bm25ocr", "eval_djoin_wdi_v1_k20", "wdi_v1"),
    "Unemployment holdout (n=455)": ("wdi_v1hold", "eval_wdi_v1hold_bm25ocr", "eval_djoin_wdi_v1hold_k20", "wdi_v1"),
    "OWID publisher holdout (n=756)": ("pubhold", "eval_pubhold_bm25ocr", "eval_djoin_pubhold_k20", "pubhold"),
}


def stage_a_rows(tag: str, main: str, djoin: str, der: str) -> dict:
    return {
        "Independent top-2": (main, A + "top2"),
        "MMR diversity": (main, A + "mmr"),
        "LLM listwise, Qwen2.5-VL-7B, numbers only (v1)": (f"llm7b_{tag}_k20", LLM7),
        "LLM listwise, Qwen2.5-VL-7B, reason + answer (v2)": (f"llm7b_v2_{tag}_k20", LLM7),
        "LLM listwise, Qwen2.5-VL-32B, reason + answer (v2)": (f"llm32b_v2_{tag}_k20", LLM32),
        "Learned pair, so400m/512 (image only)": (main, f"{A}learned_pair_so400m_{tag}_s"),
        "Learned pair, so400m/512 + OCR": (main, f"{A}learned_pair_so400m_ocr_{tag}_s"),
        "Derender-then-join, DePlot tables": (djoin, f"{A}derender_join_deplot_{der}"),
        "Derender-then-join, Qwen2.5-VL-7B tables": (djoin, f"{A}derender_join_vlmtable7b_{der}"),
        "Oracle compatibility (β = 1; not a ceiling)": (main, A + "oracle_compat_UPPER_BOUND"),
    }


# Stage B: adaptive 2-3 chart sets at each dataset's reported depth.
STAGE_B_COLS = {
    "v1 bridge, k = 50 (n=206)": ("bridge", 50, "evalsets_cov_bridge_k50", "evalsets_covpool4050_bridge_k50",
                                  "evalsets_djoin_bridge_k50"),
    "v2 bridge, k = 80 (n=334)": ("bridge2", 80, None, "evalsets_covpool4050_bridge2_k80",
                                  "evalsets_djoin_bridge2_k80"),
    "OWID bridge, k = 40 (n=756)": ("pubbridge", 40, "evalsets_covpool_pubbridge_k40",
                                    "evalsets_covpool_pubbridge_k40", "evalsets_djoin_pubbridge_k40"),
}


def stage_b_rows(tag: str, k: int, v3: str | None, pool: str, djoin: str) -> dict:
    pool_prefix = f"learned_setcovpool_so400m_ocr_{tag}_s"
    return {
        "Independent top-2": (pool, "top2"),
        "Independent top-3": (pool, "top3"),
        "LLM listwise, 7B (v1)": (f"llm7b_{tag}_k{k}", LLM7),
        "LLM listwise, 7B (v2)": (f"llm7b_v2_{tag}_k{k}", LLM7),
        "LLM listwise, 32B (v2)": (f"llm32b_v2_{tag}_k{k}", LLM32),
        "Learned set model v3": (v3, f"learned_setcov_so400m_ocr_{tag}_s") if v3 else (None, None),
        "Learned set model v3 + pool negatives (top-40 pools)": (pool, pool_prefix),
        "Learned set model v3 + pool negatives (top-50 pools)": (pool, f"learned_setcovpool50_so400m_ocr_{tag}_s"),
        "Derender-then-join, DePlot tables": (djoin, f"derender_join_deplot_{tag}"),
        "Derender-then-join, Qwen2.5-VL-7B tables": (djoin, f"derender_join_vlmtable7b_{tag}"),
        "Derender-then-join, Qwen2.5-VL-32B tables": (djoin, f"derender_join_vlmtable32b_{tag}"),
        "Oracle set (upper bound)": (pool, "oracle_set_UPPER_BOUND"),
    }


def _methods(runs: Path, run: str | None, prefix: str | None) -> list[dict]:
    if not run or not prefix or not (runs / run / "report.json").exists():
        return []
    test = json.loads((runs / run / "report.json").read_text())["splits"]["test"]
    keys = [m for m in test if isinstance(test[m], dict) and "summary" in test[m]]
    exact = [m for m in keys if m == prefix]
    return [test[m]["summary"] for m in (exact or [m for m in keys if m.startswith(prefix)])]


def _fmt(vals: list[float]) -> str:
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{st.mean(vals):.3f} ± {st.stdev(vals):.3f}"


def _strict(s: dict, size: str | None = None) -> float | None:
    if size is None:
        return s["metrics"]["strict_composable_success"]["mean"]
    g = s.get("by_gold_size", {}).get(size)
    return None if g is None else g["strict_composable_success"]["mean"]


def stage_a_table(runs: Path) -> str:
    cols = list(STAGE_A_COLS)
    specs = {c: stage_a_rows(*STAGE_A_COLS[c]) for c in cols}
    lines = ["| Method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for row in specs[cols[0]]:
        cells = [_fmt([_strict(s) for s in _methods(runs, *specs[c][row])]) for c in cols]
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def stage_b_table(runs: Path) -> str:
    cols = list(STAGE_B_COLS)
    specs = {c: stage_b_rows(*STAGE_B_COLS[c]) for c in cols}
    lines = ["| Method | " + " | ".join(f"{c}: all / 2-chart / 3-chart" for c in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for row in specs[cols[0]]:
        cells = []
        for c in cols:
            ss = _methods(runs, *specs[c][row])
            if not ss:
                cells.append("—")
                continue
            parts = [_fmt([_strict(s) for s in ss])]
            for size in ("2", "3"):
                v = [x for x in (_strict(s, size) for s in ss) if x is not None]
                parts.append(f"{st.mean(v):.3f}" if v else "—")
            cells.append(" / ".join(parts))
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    runs = Path(ap.parse_args().data_root) / "runs"
    print("# Generated tables (test split, strict composable success)\n")
    print("Rebuilt by `scripts/report_tables.py` from pinned run directories. Seeded rows are mean ± std over "
          "seeds 42/43/44.\n")
    print("## Stage A: two-chart questions (B = 2, BM25+OCR top-20 pools)\n")
    print(stage_a_table(runs))
    print("\n## Stage B: adaptive 2-3 chart bridge sets\n")
    print(stage_b_table(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
