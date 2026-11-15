"""Cell accuracy of question-conditioned reading against full-table reading (analysis only; no model is run).

    python scripts/targeted_cells.py --data-root /scratch/<user>/chord --dataset data/datasets/chartlake_lite_dense \
        --targeted runs/targeted7b_dense --full runs/loratable7b_r42_dense

For every reference chart of every test question: the cells its reference program needs (its entities that the chart
holds, in the program's years; evaluation side) as read by the targeted run and by the full-table transcript, against
the provenance values. Prints the share within 5% (relative), the share missing, and the median relative error.
"""

from __future__ import annotations

import argparse
import json
import statistics as st

from chord.data.build import load_dataset
from chord.retrieval.derender import match_series, parse_deplot
from chord.retrieval.ocr_optional import load_ocr
from chord.storage import DataRoot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--targeted", required=True)
    ap.add_argument("--full", required=True, help="full-table derender run")
    a = ap.parse_args()
    dr = DataRoot(a.data_root)
    ds = load_dataset(dr, a.dataset)
    full = load_ocr(dr, a.full, ds.store.public_corpus())
    reads = {(r["question_id"], r["chart_id"]): r for r in map(json.loads, dr.path(f"{a.targeted}/replies.jsonl")
                                                              .read_text().splitlines())}
    errs = {"targeted": [], "full": []}
    for q in (q for q in ds.questions if q.split == "test"):
        p = q.program
        ents = set(p.get("entities") or ([p["entity"]] if p.get("entity") else []))
        years = _needed(q)
        for c in q.gold_chart_ids:
            r = reads.get((q.question_id, c))
            if r is None:
                continue
            tab, ftab = parse_deplot(r["text"])["series"], parse_deplot(full[c])["series"]
            t = ds.store.table(c)
            rows = t[t["entity_id"].isin(ents) & t["year"].astype(int).isin(years)]
            for lab, y, v in zip(rows["entity_label"], rows["year"].astype(int), rows["value"]):
                for kind, series in (("targeted", tab), ("full", ftab)):
                    k = match_series(lab, series)
                    got = series.get(k, {}).get(y) if k is not None else None
                    errs[kind].append(None if got is None else abs(got - v) / max(abs(v), 1e-9))
    for kind, e in errs.items():
        have = [x for x in e if x is not None]
        print(f"{kind:9s} cells {len(e)}  within 5% {sum(x <= 0.05 for x in have) / len(e):.3f}  "
              f"missing {1 - len(have) / len(e):.3f}  median rel. error {st.median(have):.3f}")
    return 0


def _needed(q) -> set[int]:
    """The years the reference program uses (evaluation side: from the question record)."""
    p = q.program
    if p.get("op") == "relative_change_compare":
        return {int(p["start"]), int(p["end"])}
    return {int(p["year"])} if p.get("year") is not None else set()


if __name__ == "__main__":
    raise SystemExit(main())
