"""Hand-review sheet for oracle edge cases (analysis only; reads private provenance).

    python scripts/edge_case_sheet.py --data-root /scratch/<user>/chord [--per-stratum 4]

The plan asks for 20-50 hand-reviewed edge cases (``CHORD_implementation_plan.md`` §1). This samples
candidate evidence sets deterministically from the test splits, stratified by what makes them
interesting (twin type x oracle verdict, plus 3-chart bridge unions), and writes:

* ``reports/edge_cases/edge_cases.md``: question, chart images, the oracle's verdict and reasons;
* ``reports/edge_cases/edge_cases.csv``: the same rows with empty ``human_verdict`` / ``notes`` columns
  for a reviewer to fill in (valid / invalid / ambiguous).

A reviewer should judge from the images alone whether the set can answer the question, then compare
with the oracle column. Disagreements are the finding.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chord.data.build import load_dataset
from chord.hashing import stable_hash
from chord.programs.oracle import validate_evidence_set
from chord.storage import DataRoot

REPO = Path(__file__).resolve().parent.parent
DATASETS = ("chartlake_lite_wdi_v1", "chartlake_lite_wdi_v1_bridge")


def candidates(ds, q):
    """Gold set with one member swapped for a twin of that member's measure (or its measure-swap twin),
    plus, for 3-chart questions, the gold set itself."""
    gold = list(q.gold_chart_ids)
    lineage = [c for c in ds.store.charts.values() if c.lineage_group == q.lineage_group]
    for i, g in enumerate(gold):
        measure = ds.store.chart(g).measure_id
        for c in lineage:
            if c.chart_id not in gold and c.mutation is not None and (
                    c.measure_id == measure or c.mutation == "measure_swap"):
                yield gold[:i] + [c.chart_id] + gold[i + 1:], c.mutation
    if len(gold) == 3:
        yield gold, "bridge_union"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--per-stratum", type=int, default=4)
    a = ap.parse_args()
    dr = DataRoot(a.data_root)
    out = REPO / "reports" / "edge_cases"
    out.mkdir(parents=True, exist_ok=True)
    strata: dict[tuple, list] = {}
    for dsn in DATASETS:
        ds = load_dataset(dr, f"data/datasets/{dsn}")
        qs = sorted((q for q in ds.questions if q.split == "test"), key=lambda q: q.question_id)
        for q in qs:
            for chart_ids, kind in candidates(ds, q):
                v = validate_evidence_set(q, chart_ids, ds.store)
                key = (dsn.replace("chartlake_lite_", ""), kind, v.status)
                strata.setdefault(key, []).append((stable_hash([q.question_id, chart_ids], 12), ds, q,
                                                    chart_ids, v))
    rows = []
    for key in sorted(strata):
        for _, ds, q, chart_ids, v in sorted(strata[key], key=lambda x: x[0])[:a.per_stratum]:
            rows.append({"case": f"E{len(rows) + 1:02d}", "dataset": key[0], "stratum": f"{key[1]} / {key[2]}",
                         "question_id": q.question_id, "question": q.question, "operation": q.operation,
                         "chart_ids": chart_ids,
                         "images": [str(dr.path(ds.store.chart(c).image_path)) for c in chart_ids],
                         "mutations": [ds.store.chart(c).mutation or "original" for c in chart_ids],
                         "oracle_verdict": v.status, "oracle_reasons": v.reason_codes})
    md = ["# Edge-case review sheet", "",
          (f"{len(rows)} candidate sets from the WDI v1 and v1-bridge test splits, {a.per_stratum} per stratum "
           "(twin type × oracle verdict). Judge each set from the images alone, then compare with the oracle. "
           "Fill `human_verdict` (valid / invalid / ambiguous) and `notes` in `edge_cases.csv`."), ""]
    for r in rows:
        md += [f"## {r['case']} · {r['dataset']} · {r['stratum']}", "", f"**Q:** {r['question']}  ",
               (f"Operation: `{r['operation']}` · oracle: **{r['oracle_verdict']}** "
                f"({', '.join(r['oracle_reasons']) or 'no issues'})"), ""]
        md += [f"![{m}]({img})" for m, img in zip(r["mutations"], r["images"])] + [""]
        md += ["Charts: " + ", ".join(f"`{c}` ({m})" for c, m in zip(r["chart_ids"], r["mutations"])), ""]
    (out / "edge_cases.md").write_text("\n".join(md) + "\n")
    with open(out / "edge_cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "dataset", "stratum", "question_id", "question", "chart_ids", "mutations",
                    "oracle_verdict", "oracle_reasons", "human_verdict", "notes"])
        for r in rows:
            w.writerow([r["case"], r["dataset"], r["stratum"], r["question_id"], r["question"],
                        " ".join(r["chart_ids"]), " ".join(r["mutations"]), r["oracle_verdict"],
                        " ".join(r["oracle_reasons"]), "", ""])
    counts = {k: len(list(g)) for k, g in itertools.groupby(sorted(r["stratum"] for r in rows))}
    print(f"wrote {len(rows)} cases to {out}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
