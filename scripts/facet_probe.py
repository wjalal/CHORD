"""Feasibility probe for the learned virtual schema F(c) (main.tex, "Offline Chart Representations").

    python scripts/facet_probe.py --data-root /scratch/<user>/chord [--dataset ... --index ...]

Can facet slots be read from the cached chart representations with provenance supervision alone? Linear heads
(logistic regression) on frozen SigLIP so400m image embeddings, optionally concatenated with the OCR-text
embedding, predict two facets from the private provenance labels (training targets only, never inputs):

* transform: level / relative (index or change since a base year) / log display;
* role: female / male / total / other (the measure's group).

Train on the synthetic train split with every held-out-source lineage removed (zero-shot, as the learned
compatibility models), then report per-class recall on the synthetic test charts and on the held-out real charts
(T4a: OWID grapher). The VLM schema readers' relative recall is the comparison: 7B 33-35 / 120 and 32B 22-23 / 120
on our renderer's index charts; both 48 / 48 on OWID "Change in" charts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def _facets(p) -> dict:
    transform = ("relative" if p.normalization == "index_base_year" else
                 "log" if p.transform == "log_display" else "level")
    role = next((r for r in ("female", "male", "total") if p.measure_id.startswith(r + "_")), "other")
    return {"transform": transform, "role": role}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", default="data/datasets/chartlake_lite_owidgrapher")
    ap.add_argument("--index", default="runs/encode_so400m_owidg")
    ap.add_argument("--holdout-prefix", default="owidg_")
    ap.add_argument("--keep-holdout", type=int, nargs="+", default=[0],
                    help="few-shot: also train on the charts of N held-out-source train lineages (a fixed hash order)")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import normalize

    from chord.data.build import load_dataset
    from chord.hashing import stable_hash
    from chord.storage import DataRoot

    dr = DataRoot(Path(args.data_root))
    ds = load_dataset(dr, args.dataset)
    idx = dr.path(args.index)
    ids = json.loads((idx / "chart_ids.json").read_text())
    img = normalize(np.load(idx / "embeddings.npy").astype(np.float32))
    ocr = normalize(np.load(idx / "ocr_text.npy").astype(np.float32)) if (idx / "ocr_text.npy").exists() else None
    row = {c: i for i, c in enumerate(ids)}
    charts = [p for p in ds.store.charts.values() if p.chart_id in row]
    groups = {
        "train (synthetic, zero-shot)": [p for p in charts if p.split == "train"
                                         and not p.lineage_group.startswith(args.holdout_prefix)],
        "test, synthetic": [p for p in charts if p.split == "test" and not p.lineage_group.startswith(args.holdout_prefix)],
        "test, held-out real": [p for p in charts if p.split == "test" and p.lineage_group.startswith(args.holdout_prefix)],
    }
    print({k: len(v) for k, v in groups.items()})
    held_train = sorted({p.lineage_group for p in charts if p.split == "train"
                         and p.lineage_group.startswith(args.holdout_prefix)},
                        key=lambda g: stable_hash(["keep_lineages", g]))  # the order --keep-lineages uses
    feats = {"image": img} | ({"image + OCR text": np.hstack([img, ocr])} if ocr is not None else {})
    for n_keep, (fname, X) in [(n, f) for n in args.keep_holdout for f in feats.items()]:
        keep = set(held_train[:n_keep])
        tr = groups["train (synthetic, zero-shot)"] + [p for p in charts if p.split == "train" and p.lineage_group in keep]
        for facet in ("transform", "role"):
            y_tr = [_facets(p)[facet] for p in tr]
            clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
            clf.fit(X[[row[p.chart_id] for p in tr]], y_tr)
            print(f"\n## {fname} -> {facet}, {n_keep} held-out-source train lineages (train classes {dict(Counter(y_tr))})")
            for gname in ("test, synthetic", "test, held-out real"):
                g = groups[gname]
                if not g:
                    continue
                y = [_facets(p)[facet] for p in g]
                pred = clf.predict(X[[row[p.chart_id] for p in g]])
                acc = float(np.mean([a == b for a, b in zip(y, pred)]))
                per = {c: f"{sum(1 for a, b in zip(y, pred) if a == b == c)}/{y.count(c)}" for c in sorted(set(y))}
                fp = {c: sum(1 for a, b in zip(y, pred) if b == c and a != c) for c in sorted(set(pred))}
                print(f"  {gname}: accuracy {acc:.3f}; recall {per}; false positives {fp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
