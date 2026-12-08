"""Cross-track summary of the ``composable-metrics`` runs (``runs/cm_<eval run>``); analysis only.

    python scripts/composable_summary.py --data-root /scratch/<user>/chord

Per evaluation run: perfect recall of the reference set in the pool, Composable Recall@pool (CR) of the relevance-only
top-2, the learned model alone, the VLM-schema join and the cascade (seed means), and the Alignment-F1 of the join and
the cascade. Methods are found by name pattern; a missing one prints as n/a.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TRACKS = [  # (label, evaluation run)
    ("Clean WDI v1 A", "eval_frozenrrf_wdi_v1_k20"), ("Clean OWID A", "eval_frozenrrf_pubhold_k20"),
    ("T1 WDI v1 A", "eval_frozenrrf_t1para_wdi_v1_k20"), ("T1 OWID A", "eval_frozenrrf_t1para_pubhold_k20"),
    ("T4a A", "eval_t4a_owidg_frozenrrf_k20"), ("T4a x para A", "eval_t4a_para_frozenrrf_k20"),
    ("Dense A", "eval_dense_rrf_k20"), ("Dense x para A", "eval_dense_para_rrf_k20"),
    ("House A", "eval_house_rrf_k20"), ("House x para A", "eval_house_para_rrf_k20"),
    ("Clean v1 bridge", "evalsets_frozenrrf_bridge_k50"), ("Clean OWID bridge", "evalsets_frozenrrf_pubbridge_k40"),
    ("T1 v1 bridge", "evalsets_frozenrrf_t1para_bridge_k50"),
    ("T1 OWID bridge", "evalsets_frozenrrf_t1para_pubbridge_k40"),
    ("T4a B", "evalsets_t4a_owidgb_frozenrrf_k40"), ("T4a x para B", "evalsets_t4a_para_frozenrrf_k40"),
    ("Dense B", "evalsets_denseb_rrf_k40"), ("Dense x para B", "evalsets_denseb_para_rrf_k40"),
    ("House B", "evalsets_houseb_rrf_k40"), ("House x para B", "evalsets_houseb_para_rrf_k40"),
    ("Density n2 A (dev-tuned beta)", "eval_dense_n2_rrf_k20"), ("Density n4 A (dev-tuned beta)", "eval_dense_n4_rrf_k20"),
    ("Density n12 A (dev-tuned beta)", "eval_dense_n12_rrf_k20"),
    ("Density n2 A (beta 2, post hoc)", "eval_dense_n2_rrf_k20_beta2"), ("Density n4 A (beta 2, post hoc)", "eval_dense_n4_rrf_k20_beta2"),
    ("Density n8 A (beta 2, post hoc)", "eval_dense_rrf_k20_beta2"), ("Density n12 A (beta 2, post hoc)", "eval_dense_n12_rrf_k20_beta2"),
    ("Keyword pools: clean WDI v1 A", "eval_frozen_wdi_v1_k20"),
    ("Keyword pools: clean v1 bridge", "evalsets_frozen_bridge_k50"),
    ("Keyword pools: T4a A", "eval_t4a_owidg_frozen_k20"), ("Keyword pools: T4a B", "evalsets_t4a_owidgb_frozen_k40"),
]


ORACLE, TOP2 = r"oracle_(set|compat)_UPPER_BOUND", r"top2$"
LEARNED = r"(?<!__)learned_(pair|set)\w*_s4[234]$"  # the learned model alone, not a cascade stage
JOIN, CASC = r"derender_join_.*_llmparse_vlmschema$", r"^cascade__"


def _pick(methods: dict, pattern: str, key: str):
    vals = [m[key]["mean"] if isinstance(m.get(key), dict) else m.get(key)
            for name, m in methods.items() if re.search(pattern, name)]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    runs = Path(ap.parse_args().data_root) / "runs"
    f = (lambda v: "n/a" if v is None else f"{v:.3f}")
    out = ["| Track | Reference set in pool | CR top-2 | CR learned alone | CR VLM-schema join | CR cascade | "
           "Alignment-F1 join | Alignment-F1 cascade |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, run in TRACKS:
        p = runs / f"cm_{run}" / "report.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())["methods"]
        out.append(f"| {label} | {f(_pick(m, ORACLE, 'perfect_recall@pool'))} | "
                   f"{f(_pick(m, TOP2, 'composable@pool'))} | "
                   f"{f(_pick(m, LEARNED, 'composable@pool'))} | "
                   f"{f(_pick(m, JOIN, 'composable@pool'))} | {f(_pick(m, CASC, 'composable@pool'))} | "
                   f"{f(_pick(m, JOIN, 'alignment_f1'))} | {f(_pick(m, CASC, 'alignment_f1'))} |")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
