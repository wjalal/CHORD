"""Point a trained set (or pair) model at another dataset's embedding index and OCR run, for cross-dataset evaluation (sg001, lane MR).

    python scripts/rebase_set_model.py --data-root /scratch/<user>/chord --model runs/setcovpool_so400m_ocr_mixb_zs_s42 \
        --index runs/encode_so400m_owidgb --ocr runs/ocr_qwen25vl3b_owidgb --output-dir runs/setcovpool_so400m_ocr_mixb_zs_s42_on_owidgb

A set model stores the index and OCR run of the dataset it was trained on, and ``evaluate-sets`` refuses any other
(``LearnedSetScorer`` checks the index's chart hash). Training on one dataset and testing on another (renderer transfer)
needs the test dataset's chart embeddings and OCR text instead. The weights, temperature and threshold are copied
unchanged; only the pointers move. The encoder revision must match (same image / text embedding model), else it refuses.
The new run records ``rebased_from``. Nothing about the test dataset reaches the model beyond what any evaluation feeds it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chord.io import read_json  # noqa: E402
from chord.storage import DataRoot  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--index", required=True, help="encode run of the evaluation dataset")
    ap.add_argument("--ocr", required=True, help="OCR run of the evaluation dataset (coverage features)")
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    dr = DataRoot(a.data_root)
    src, out = dr.path(a.model), dr.path(a.output_dir)
    if out.exists():
        print(f"{a.output_dir} exists", file=sys.stderr)
        return 1
    man = read_json(dr.path(a.index) / "index_manifest.json")
    fname = "set_model.pt" if (src / "set_model.pt").exists() else "model.pt"  # set model or pair model (same pointers)
    ck = torch.load(src / fname, map_location="cpu", weights_only=False)
    if ck["revision"] != man["revision"]:
        print(f"encoder revision {ck['revision']} != {man['revision']}", file=sys.stderr)
        return 1
    out.mkdir(parents=True)
    for f in ("run.json", "metrics.json"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    ck["rebased_from"] = {"model": a.model, "index_rel": ck["index_rel"], "coverage_ocr_rel": ck.get("coverage_ocr_rel")}
    ck["index_rel"], ck["index_charts"] = a.index, man["charts"]
    if "coverage_ocr_rel" in ck:
        ck["coverage_ocr_rel"] = a.ocr
    torch.save(ck, out / fname)
    (out / "rebased.json").write_text(json.dumps(ck["rebased_from"] | {"index_rel": a.index, "coverage_ocr_rel": a.ocr}, indent=2))
    print(f"{a.output_dir}: {a.model} on {a.index} / {a.ocr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
