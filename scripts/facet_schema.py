"""A VLM schema run whose relative / level answer comes from a learned facet head instead of the VLM.

    python scripts/facet_schema.py --data-root /scratch/<user>/chord --dataset data/datasets/<ds> \\
        --index runs/encode_so400m_<tag> --schema runs/vlmschema7b_<tag> --output-dir runs/facetschema7b_<tag>

Roadmap item 1, first test (sg027): the VLM-schema join fails on our renderer because the frozen VLM reads index
axes as levels; a linear facet head on the frozen so400m image embedding, trained on the dataset's own *train*
charts with provenance labels (targets only), reads them (scripts/facet_probe.py). This keeps the VLM's group,
measure and years and replaces only its y-axis answer, then writes a run that ``--join-vlm-schema`` accepts.
The measures are unchanged, so the VLM's question parse (``join-parse --measures-from <schema>``) still applies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", default=None, help="encode run for the linear probe (unless --facets)")
    ap.add_argument("--schema", required=True, help="derender --kind vlm_schema run to rewrite")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--exclude-lineage-prefix", default=None, help="drop these train lineages from the probe")
    ap.add_argument("--keep-lineages", type=int, default=0, help="few-shot: keep N of them (the --keep-lineages order)")
    ap.add_argument("--combine", choices=["replace", "or"], default="replace",
                    help="replace: the facet head's answer; or: relative if the VLM or the facet head says so")
    ap.add_argument("--facets", default=None,
                    help="finetune-pair --facet-weight run: take its predicted transform instead of fitting a probe")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import normalize

    from chord.compatibility.labels import dropped_train_lineages
    from chord.data.build import load_dataset
    from chord.hashing import sha256_file
    from chord.io import read_json, write_json
    from chord.retrieval.derender import parse_schema
    from chord.storage import DataRoot

    dr = DataRoot(Path(args.data_root))
    out = dr.path(args.output_dir)
    if (out / "ocr.json").exists():
        raise SystemExit(f"{args.output_dir} exists")
    ds = load_dataset(dr, args.dataset)
    if args.facets:  # a trained facet head (finetune-pair --facet-weight): its argmax transform per chart
        pred = {c: f["transform"]["label"] == "relative"
                for c, f in read_json(dr.path(args.facets) / "facets.json").items()}
        is_relative = pred.__getitem__
        head = {"facets": args.facets, "replaced": "y-axis (relative / level) only"}
    else:
        idx = dr.path(args.index)
        ids = json.loads((idx / "chart_ids.json").read_text())
        X = normalize(np.load(idx / "embeddings.npy").astype(np.float32))
        row = {c: i for i, c in enumerate(ids)}
        drop = dropped_train_lineages(ds, args.exclude_lineage_prefix, args.keep_lineages)
        train = [p for p in ds.store.charts.values()
                 if p.split == "train" and p.chart_id in row and p.lineage_group not in drop]
        y = [p.normalization == "index_base_year" for p in train]
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[[row[p.chart_id] for p in train]], y)
        is_relative = lambda cid: bool(clf.predict(X[[row[cid]]])[0])  # noqa: E731
        head = {"index": args.index, "train_charts": len(train), "positives": int(sum(y)),
                "exclude_lineage_prefix": args.exclude_lineage_prefix, "keep_lineages": args.keep_lineages,
                "replaced": "y-axis (relative / level) only"}

    src = dr.path(args.schema)
    texts = read_json(src / "ocr.json")
    changed = 0
    for cid, rec in texts["texts"].items():
        s = parse_schema(rec["text"])
        rel = is_relative(cid) or (args.combine == "or" and bool(s["relative"]))
        changed += rel != bool(s["relative"])
        rec["text"] = (f"group: {s['role'] or 'total'}\ny-axis: {'changes' if rel else 'levels'}\n"
                       f"measure: {s['measure']}\nyears: {', '.join(map(str, s['years']))}")
    out.mkdir(parents=True)
    write_json(out / "ocr.json", texts)
    manifest = read_json(src / "ocr_manifest.json")
    manifest["ocr_sha256"] = sha256_file(out / "ocr.json")
    manifest["derived_from"] = args.schema
    manifest["facet_head"] = {**head, "combine": args.combine}
    write_json(out / "ocr_manifest.json", manifest)
    print(json.dumps({"charts": len(texts["texts"]), "relative_answer_changed": changed, **manifest["facet_head"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
