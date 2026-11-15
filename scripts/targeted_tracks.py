"""Question-conditioned reading on every track with a frozen-pipeline answer run (analysis only; no model is run).

    python scripts/targeted_tracks.py --data-root /scratch/<user>/chord [--tag 7b|lora]

For each ``tableqaap_<eval run>`` (the frozen pipeline's reader on full tables) with a matching ``tableqatg<tag>_<eval run>``
(the same reader on targeted reads: ``7b`` the base 7B, ``lora`` the frozen table LoRA): answers on the reference charts and on the seed-42 cascade selection,
strict and lenient, and the paired bootstrap difference on the reference charts (targeted minus full table).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chord.evaluation.uncertainty import paired_group_bootstrap


def _rows(path: Path) -> dict:
    return {r["question_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--tag", default="7b")
    args = ap.parse_args()
    runs = Path(args.data_root) / "runs"
    out = ["| Evaluation run | n | Reference charts: full → targeted | Paired difference | Lenient: full → targeted | "
           "Cascade (s42): full → targeted |", "|---|---:|---|---|---|---|"]
    for base in (sorted(runs.glob("tableqaap_eval*frozenrrf*")) + sorted(runs.glob("tableqaap_eval*dense*rrf_k*"))
                 + sorted(runs.glob("tableqaap_eval*house*_rrf_k*"))):
        ev = base.name[len("tableqaap_"):]
        new = runs / f"tableqatg{args.tag}_{ev}"
        if not (new / "report.json").exists() or "_r4" in ev:
            continue
        a, b = (json.loads((p / "report.json").read_text())["methods"] for p in (base, new))
        ga, gb = _rows(base / "gold_evidence_rows.jsonl"), _rows(new / "gold_evidence_rows.jsonl")
        d = paired_group_bootstrap({q: float(gb[q]["correct"]) for q in gb}, {q: float(ga[q]["correct"]) for q in gb},
                                   {q: gb[q]["lineage_group"] for q in gb}, seed=42)
        casc = [m for m in b if m.startswith("cascade__")]
        c = (f"{a[casc[0]]['correct']['mean']:.3f} → {b[casc[0]]['correct']['mean']:.3f}" if casc and casc[0] in a
             else "n/a")
        g = (a["gold_evidence"], b["gold_evidence"])
        out.append(f"| {ev} | {len(gb)} | {g[0]['correct']['mean']:.3f} → **{g[1]['correct']['mean']:.3f}** | "
                   f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | "
                   f"{g[0]['correct_lenient']['mean']:.3f} → {g[1]['correct_lenient']['mean']:.3f} | {c} |")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
