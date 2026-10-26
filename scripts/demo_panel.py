"""Demo panel: one question, three selectors, the executed answers (analysis only).

    python scripts/demo_panel.py --data-root /scratch/<user>/chord [--question-id q_...]

Rows: independent top-2, the learned CHORD pair selector (with its compatibility score) and the
derender-then-join baseline, all from the same BM25+OCR top-20 pool on WDI v1 test. Each row shows the
selected charts, the oracle verdict, and the answer the derender-then-execute reader (Qwen2.5-VL-7B tables)
computes from that evidence, against the gold answer. Writes ``reports/figures/demo_panel.png`` / ``.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chord.data.build import load_dataset
from chord.evaluation.reader import grade
from chord.evaluation.table_reader import answer
from chord.retrieval.ocr_optional import load_ocr
from chord.storage import DataRoot

REPO = Path(__file__).resolve().parent.parent
INK2, SURFACE, GOOD, BAD = "#52514e", "#fcfcfb", "#1baf7a", "#d64545"
A = "bm25_visible_text_ocr_"
ROWS = [  # (label, run, method)
    ("Independent top-2", "eval_djoin_wdi_v1_k20", A + "top2"),
    ("CHORD learned pair (so400m + OCR, seed 42)", "eval_wdi_v1_bm25ocr", A + "learned_pair_so400m_ocr_wdi_v1_s42"),
    ("Derender-then-join (7B tables)", "eval_djoin_wdi_v1_k20", A + "derender_join_vlmtable7b_wdi_v1"),
]


def _load(dr: DataRoot, run: str, method: str, kind: str) -> dict:
    p = dr.path(f"runs/{run}/test/{kind}/{method}{'_rows' if kind == 'eval' else ''}.jsonl")
    return {r["question_id"]: r for r in map(json.loads, p.read_text().splitlines())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--question-id", default=None,
                    help="default: the first test question where top-2 fails and the learned pair succeeds")
    a = ap.parse_args()
    dr = DataRoot(a.data_root)
    ds = load_dataset(dr, "data/datasets/chartlake_lite_wdi_v1")
    corpus = ds.store.public_corpus()
    tables = load_ocr(dr, "runs/vlmtable7b_wdi_v1", corpus)
    ocr = load_ocr(dr, "runs/ocr_qwen25vl3b_wdi_v1", corpus)
    rows = {label: (_load(dr, run, m, "eval"), _load(dr, run, m, "selections")) for label, run, m in ROWS}
    qid = a.question_id or next(
        q for q in sorted(rows[ROWS[0][0]][0])
        if not rows[ROWS[0][0]][0][q]["strict_composable_success"] and rows[ROWS[1][0]][0][q]["strict_composable_success"])
    q = ds.questions_by_id()[qid]
    labels = {}
    for cid in ds.store.charts:
        t = ds.store.table(cid)
        labels.update(dict(zip(t["entity_id"], t["entity_label"])))
    gold_text = labels.get(q.gold_answer, q.gold_answer) if q.answer_type == "entity" else q.gold_answer
    fig, axes = plt.subplots(len(ROWS), 2, figsize=(9, 3.3 * len(ROWS)), dpi=130, facecolor=SURFACE)
    record = {"question_id": qid, "question": q.question, "gold_answer": str(gold_text), "rows": []}
    for (label, _, _), ax_row in zip(ROWS, axes):
        ev, sel = rows[label][0][qid], rows[label][1][qid]
        chosen = sel["selected_chart_ids"]
        res = answer(q.question, [tables[c] for c in chosen], [ocr[c] for c in chosen])
        g = grade(res["answer"], q, labels)
        ok = bool(ev["strict_composable_success"])
        for ax, cid in zip(ax_row, chosen):
            c = ds.store.chart(cid)
            ax.imshow(mpimg.imread(str(dr.path(c.image_path))))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{c.measure_id} · {c.mutation or 'original'}", fontsize=7.5, color=INK2, loc="left")
        compat = sel.get("pair_compatibility")
        head = (f"{label}: {'VALID' if ok else 'INVALID (' + ', '.join(ev.get('oracle_reasons') or []) + ')'}"
                + (f" · compatibility {compat:.2f}" if compat is not None else "")
                + f" · reader answer: {res['answer'] or '(none)'} ({'correct' if g['correct'] else 'wrong'})")
        ax_row[0].annotate(head, (0, 1.16), xycoords="axes fraction", fontsize=8.5, color=GOOD if ok else BAD)
        record["rows"].append({"method": label, "selected": chosen, "valid": ok, "compatibility": compat,
                               "reader_answer": res["answer"], "correct": g["correct"]})
    fig.suptitle(textwrap.fill(f"Q: {q.question}   (gold answer: {gold_text})", 110), fontsize=9.5, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.0)
    out = REPO / "reports" / "figures"
    fig.savefig(out / "demo_panel.png", facecolor=SURFACE)
    (out / "demo_panel.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
