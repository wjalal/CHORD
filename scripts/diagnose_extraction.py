"""Per-chart chart-to-table extraction quality against the true tables (analysis only).

    python scripts/diagnose_extraction.py --data-root /scratch/<user>/chord \
        --dataset data/datasets/chartlake_lite_wdi_v1_bridge --ocr runs/ocr_qwen25vl3b_bridge \
        --derender runs/deplot_bridge --derender runs/vlmtable7b_bridge --out runs/diag_extract_bridge

Reads private tables and render specs, so its outputs are labels for analysis (and for training a
readability predictor on public inputs); they are never model inputs. Values are compared the way
the table reader uses them: extracted value x unit factor from the chart's OCR text.

Per chart: label recall (true series found by name), cell coverage (true cells with an extracted
value), median and max relative error over covered cells, ``readable`` (every true cell
extracted within 5%), and the share of all true cells extracted within 5%. Writes ``<out>/<derender name>.jsonl`` plus ``summary.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chord.data.build import load_dataset  # noqa: E402
from chord.evaluation.table_reader import unit_factor  # noqa: E402
from chord.io import read_json, write_json, write_jsonl  # noqa: E402
from chord.retrieval.derender import parse_deplot  # noqa: E402
from chord.retrieval.ocr_optional import load_ocr  # noqa: E402
from chord.storage import DataRoot  # noqa: E402

TOL = 0.05


def _match(label: str, extracted: dict) -> dict | None:
    low = {k.lower().strip(): v for k, v in extracted.items()}
    key = label.lower().strip()
    if key in low:
        return low[key]
    hits = [v for k, v in low.items() if k and (k in key or key in k)]
    return hits[0] if len(hits) == 1 else None


def chart_quality(true: dict, text: str, ocr: str) -> dict:
    series = parse_deplot(text)["series"]
    f = unit_factor(ocr)
    found = cells = covered = 0
    errs = []
    for label, ys in true.items():
        got = _match(label, series)
        found += got is not None
        for y, v in ys.items():
            cells += 1
            x = None if got is None else got.get(y)
            if x is not None:
                covered += 1
                errs.append(abs(x * f - v) / max(abs(v), 1e-9))
    return {"label_recall": found / max(1, len(true)), "cell_coverage": covered / max(1, cells),
            "median_rel_err": st.median(errs) if errs else None, "max_rel_err": max(errs) if errs else None,
            "readable": covered == cells and bool(errs) and max(errs) <= TOL,
            "n_cells": cells, "n_within_tol": sum(e <= TOL for e in errs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--derender", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=None, help="only these splits' charts (default: all)")
    a = ap.parse_args()
    dr = DataRoot(a.data_root)
    ds = load_dataset(dr, a.dataset)
    corpus = ds.store.public_corpus()
    ocr = load_ocr(dr, a.ocr, corpus)
    spec_dir = dr.path(a.dataset) / "render_specs"
    keep = set(corpus.ids())
    if a.splits:
        prov = (dr.path(a.dataset) / "provenance" / "charts.jsonl").read_text().splitlines()
        keep = {r["chart_id"] for r in map(json.loads, prov) if r["split"] in a.splits}
    ids = [c for c in corpus.ids() if c in keep]
    true, group = {}, {}
    for cid in ids:
        t = ds.store.table(cid)
        true[cid] = {lab: dict(zip(g["year"].astype(int), g["value"].astype(float)))
                     for lab, g in t.groupby("entity_label")}
        s = read_json(spec_dir / f"{cid}.json")
        group[cid] = f"{s.get('chart_type', s.get('renderer', '?'))}/{s.get('y_scale', '?')}/{len(true[cid])}series"
    out = dr.path(a.out)
    summary = {}
    for rel in a.derender:
        tables = load_ocr(dr, rel, corpus)
        rows = [{"chart_id": c, "group": group[c], **chart_quality(true[c], tables[c], ocr[c])} for c in ids]
        write_jsonl(out / f"{Path(rel).name}.jsonl", rows)
        by = collections.defaultdict(list)
        for r in rows:
            by[r["group"]].append(r)
            by["ALL"].append(r)

        def agg(rs):
            med = [r["median_rel_err"] for r in rs if r["median_rel_err"] is not None]
            return {"n": len(rs), "readable": round(sum(r["readable"] for r in rs) / len(rs), 3),
                    "label_recall": round(st.mean(r["label_recall"] for r in rs), 3),
                    "cell_coverage": round(st.mean(r["cell_coverage"] for r in rs), 3),
                    "median_rel_err": round(st.median(med), 4) if med else None,
                    "cells_within_tol": round(sum(r["n_within_tol"] for r in rs) / max(1, sum(r["n_cells"] for r in rs)), 3)}
        summary[Path(rel).name] = {g: agg(rs) for g, rs in sorted(by.items())}
    write_json(out / "summary.json", summary)
    names = list(summary)
    print(f"{'group':28s} " + " ".join(f"{n[:22]:>40s}" for n in names))
    for g in summary[names[0]]:
        cells = []
        for n in names:
            v = summary[n].get(g)
            cells.append(f"n={v['n']:4d} read {v['readable']:.2f} lab {v['label_recall']:.2f} "
                         f"cov {v['cell_coverage']:.2f} in5% {v['cells_within_tol']:.2f}" if v else "")
        print(f"{g:28s} " + " ".join(f"{c:>40s}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
