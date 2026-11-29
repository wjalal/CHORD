"""Size-neutral and coverage-rule 32B rerankers (sg035, lanes LV3 / LV4; llm-select --prompt-version v3 / v4) against v2
and the learned set models.

    python scripts/size_neutral_reranker.py --data-root /scratch/<user>/chord

Per bridge (test split): strict composable success overall / 2-chart / 3-chart with lineage-bootstrap 95% CIs, the
selected-size confusion (gold size x selected size) for the reranker, and the bar fixed in q_LV3_llm32b_sizeneutral.sh:
the learned set model's 3-seed mean 3-chart success minus v3's, against v3's CI half-width. Dev rows are printed for
the v1 bridge gate. Analysis only.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

LLM = "llm_listwise_Qwen2.5-VL-32B-Instruct"
BRIDGES = [  # name, v2 run, v3 run, learned eval run, learned method prefix
    ("v1 bridge k = 50", "llm32b_v2_bridge_k50", "llm32b_v3_bridge_k50", "evalsets_covpool4050_bridge_k50",
     "learned_setcovpool_so400m_ocr_bridge_s"),
    ("v2 bridge k = 80", "llm32b_v2_bridge2_k80", "llm32b_v3_bridge2_k80", "evalsets_covpool4050_bridge2_k80",
     "learned_setcovpool50_so400m_ocr_bridge2_s"),
    ("OWID bridge k = 40", "llm32b_v2_pubbridge_k40", "llm32b_v3_pubbridge_k40", "evalsets_covpool_pubbridge_k40",
     "learned_setcovpool_so400m_ocr_pubbridge_s"),
]


def rows(path: Path) -> list[dict] | None:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else None


def ci(rs: list[dict], rng, n_boot: int = 2000) -> tuple[float, float, float]:
    g = collections.defaultdict(list)
    for r in rs:
        g[r["lineage_group"]].append(float(r["strict_composable_success"]))
    keys = sorted(g)
    s, c = np.array([sum(g[k]) for k in keys]), np.array([len(g[k]) for k in keys])
    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), *map(float, np.quantile(b, [.025, .975]))


def line(name: str, rs: list[dict], rng) -> str:
    parts = []
    for sub in (rs, [r for r in rs if r["gold_size"] == 2], [r for r in rs if r["gold_size"] == 3]):
        m, lo, hi = ci(sub, rng)
        parts.append(f"{m:.3f} [{lo:.3f}, {hi:.3f}]")
    return f"| {name} | " + " | ".join(parts) + " |"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    runs = Path(ap.parse_args().data_root) / "runs"
    rng = np.random.default_rng(0)
    print("Dev gate (v1 bridge):\n\n| Prompt | all | 2-chart | 3-chart |\n|---|---:|---:|---:|")
    for v in ("v3", "v4"):
        dev = rows(runs / f"llm32b_{v}_bridge_dev_k50" / "dev" / "eval" / f"{LLM}_rows.jsonl")
        if dev:
            print(line(f"32B {v} dev", dev, rng))
    for name, v2, v3, ev, pre in BRIDGES:
        print(f"\n### {name}\n\n| Method | all | 2-chart | 3-chart |\n|---|---:|---:|---:|")
        res = {}
        for tag, run, llm in (("32B v2", v2, LLM), ("32B v3 (size-neutral)", v3, LLM),
                              ("32B v4 (coverage rule)", v3.replace("_v3_", "_v4_"), LLM),
                              ("phi-4 v2 (sg032)", v2.replace("llm32b_v2_", "phi4_v2_"), "llm_listwise_phi-4")):
            rs = rows(runs / run / "test" / "eval" / f"{llm}_rows.jsonl")
            if rs:
                res[tag] = rs
                print(line(tag, rs, rng))
        lp = runs / ev / "test" / "eval"
        learned = sorted(p for p in lp.glob(f"{pre}*_rows.jsonl")) if lp.exists() else []
        l3 = []
        for p in learned:
            rs = rows(p)
            print(line(f"learned set {p.stem[len(pre) - 1:].replace('_rows', '')}", rs, rng))
            three = [r["strict_composable_success"] for r in rs if r["gold_size"] == 3]
            l3.append(sum(three) / len(three))
        for tag, rs in res.items():
            sz = collections.Counter((r["gold_size"], r["selected_size"]) for r in rs)
            right3 = sum(r["strict_composable_success"] for r in rs if r["gold_size"] == 3 and r["selected_size"] == 3)
            print(f"\n{tag}: (gold size, selected size) {dict(sorted(sz.items()))}; 3-chart right when it named 3: "
                  f"{right3} / {sz[(3, 3)]}")
        for tag in ("32B v3 (size-neutral)", "32B v4 (coverage rule)", "phi-4 v2 (sg032)"):
            if tag not in res or not l3:
                continue
            m, lo, hi = ci([r for r in res[tag] if r["gold_size"] == 3], rng)
            gap, half = float(np.mean(l3)) - m, (hi - lo) / 2
            print(f"\nBAR ({tag}): learned 3-chart {np.mean(l3):.3f} - {m:.3f} = {gap:+.3f}; CI half-width {half:.3f} -> "
                  + ("learned keeps the 3-chart advantage" if gap > half else "claim NOT supported (dropped)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
