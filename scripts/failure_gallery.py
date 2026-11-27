"""Failure gallery and demo panels for the presentation (analysis only; reads private provenance).

    python scripts/failure_gallery.py --data-root /scratch/<user>/chord

Each case shows one question and the charts a method selected, with the oracle's verdict and reason codes.
Charts are labelled with their (private) mutation so a reader can see *why* a set fails; nothing here is a model
input. Cases are picked deterministically: the first test question (by id) whose row matches the requested
method, failure category and gold size. Writes ``reports/figures/gallery/<case>.png`` and ``gallery.json``.

Case 10 is a reader misread: the reference (gold) charts of a dense-track question, read by the frozen 15-value
LoRA table reader, with each cell the reference program needs shown as true vs read value. It is picked as the
first test question (by id) with a numeric answer graded wrong whose needed cells were all transcribed and at least
one is off by more than 5%: selection is right, the answer is lost to value reading.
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
from chord.storage import DataRoot

REPO = Path(__file__).resolve().parent.parent
INK, INK2, SURFACE, GOOD, BAD = "#0b0b0b", "#52514e", "#fcfcfb", "#1baf7a", "#d64545"
A = "bm25_visible_text_ocr_"

# (case name, dataset, run, method, failure category, gold size or None, caption[, question id])
CASES = [
    ("01_top2_same_measure", "chartlake_lite_wdi_v1", "eval_djoin_wdi_v1_k20", A + "top2",
     "redundant_same_measure", None, "Independent top-2 returns two charts of the same measure"),
    ("02_top2_invalid_twin", "chartlake_lite_wdi_v1", "eval_djoin_wdi_v1_k20", A + "top2",
     "invalid_twin_preferred", None, "Independent top-2 takes a near-duplicate twin that breaks the alignment"),
    ("03_learned_success", "chartlake_lite_wdi_v1", "eval_wdi_v1_bm25ocr", A + "learned_pair_so400m_ocr_wdi_v1_s42",
     "success", None, "Learned compatibility picks a valid pair from the same pool"),
    ("04_llm_same_measure", "chartlake_lite_wdi_v1", "llm7b_wdi_v1_k20", "llm_listwise_Qwen2.5-VL-7B-Instruct",
     "redundant_same_measure", None, "LLM listwise (7B, no reasoning) also pairs two charts of one measure"),
    ("05_bridge_set_success", "chartlake_lite_wdi_v1_bridge", "evalsets_covpool4050_bridge_k50",
     "learned_setcovpool_so400m_ocr_bridge_s42", "success", 3,
     "Set model assembles a 3-chart bridge set (female chart + two complementary male parts)"),
    ("06_bridge_set_twin", "chartlake_lite_wdi_v1_bridge", "evalsets_covpool4050_bridge_k50",
     "learned_setcovpool_so400m_ocr_bridge_s42", "invalid_twin_preferred", 3,
     "Set model error on a 3-chart question: a twin replaces a needed part"),
    ("07_retrieval_miss", "chartlake_lite_wdi_v1_bridge", "evalsets_djoin_bridge_k50",
     "derender_join_vlmtable7b_bridge", "candidate_retrieval_failure", 3,
     "No valid set in the BM25+OCR pool: no selector can recover it"),
    ("08_join_role_not_visible", "chartlake_lite_publisher_holdout_owid_bridge", "evalsets_djoin_pubbridge_k40",
     "derender_join_vlmtable7b_pubbridge", "invalid_twin_preferred", None,
     "Join fails: the title shows 'women' but the OCR transcript missed it, so the chart has no role",
     "q_07730080ade45664"),
    ("09_join_unit_in_title", "chartlake_lite_publisher_holdout_owid_bridge", "evalsets_djoin_pubbridge_k40",
     "derender_join_vlmtable7b_pubbridge", None, None,
     "Join rejects a valid chart: OCR merged the unit into its title ('deaths' is not a question word)",
     "q_0d70e7f0e7a89821"),
]


def pick(rows: list[dict], category: str | None, size: int | None, qid: str | None = None) -> dict | None:
    for r in sorted(rows, key=lambda r: r["question_id"]):
        if qid is not None:
            if r["question_id"] == qid:
                return r
        elif r["failure_category"] == category and (size is None or r["gold_size"] == size):
            return r
    return None


def render(case: str, dr: DataRoot, ds, row: dict, sel: list[str], caption: str, method: str, out: Path) -> dict:
    q = ds.questions_by_id()[row["question_id"]]
    gold = set(q.gold_chart_ids)
    n = max(1, len(sel))
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.1), dpi=130, facecolor=SURFACE)
    axes = [axes] if n == 1 else list(axes)
    info = []
    for ax, cid in zip(axes, sel):
        c = ds.store.chart(cid)
        ax.imshow(mpimg.imread(str(dr.path(c.image_path))))
        ax.set_xticks([])
        ax.set_yticks([])
        tag = c.mutation or "original"
        colour = GOOD if cid in gold else INK2
        ax.set_title(f"{cid[-8:]} · {c.measure_id} · {tag}" + (" · gold" if cid in gold else ""),
                     fontsize=7.5, color=colour, loc="left")
        for sp in ax.spines.values():
            sp.set_color(colour)
            sp.set_linewidth(2 if cid in gold else 0.8)
        info.append({"chart_id": cid, "measure": c.measure_id, "mutation": c.mutation, "gold": cid in gold})
    ok = bool(row["strict_composable_success"])
    verdict = "VALID" if ok else f"INVALID ({', '.join(row.get('oracle_reasons') or [row['failure_category']])})"
    question = textwrap.fill(f"Q: {q.question}", width=60 * n)
    fig.suptitle(f"{caption}\n{question}\n{method} → {verdict}", fontsize=8.5, color=GOOD if ok else BAD,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(out / f"{case}.png", facecolor=SURFACE)
    plt.close(fig)
    return {"case": case, "question_id": q.question_id, "question": q.question, "method": method,
            "failure_category": row["failure_category"], "oracle_reasons": row.get("oracle_reasons"),
            "selected": info, "gold": sorted(gold)}


READER_CASE = ("10_reader_misread", "chartlake_lite_dense", "tableqaap_eval_dense_rrf_k20", "loratable7b_r42_dense",
               "Reader misread: the right charts, but the table reader misreads a value on a dense chart (8 countries x 10 years)")


def reader_case(dr: DataRoot, out: Path) -> dict | None:
    from chord.retrieval.derender import match_series, parse_deplot
    from chord.retrieval.ocr_optional import load_ocr

    case, dsn, run, tables, caption = READER_CASE
    rows_p = dr.path(f"runs/{run}/gold_evidence_rows.jsonl")
    if not rows_p.exists() or not dr.path(f"runs/{tables}").exists():
        print(f"skip {case}: {run} or {tables} missing")
        return None
    ds = load_dataset(dr, f"data/datasets/{dsn}")
    full = load_ocr(dr, f"runs/{tables}", ds.store.public_corpus())
    qs = ds.questions_by_id()
    for r in sorted(map(json.loads, rows_p.read_text().splitlines()), key=lambda r: r["question_id"]):
        if r["answer_type"] != "number" or r["correct"]:
            continue
        q = qs[r["question_id"]]
        p = q.program
        ents = set(p.get("entities") or ([p["entity"]] if p.get("entity") else []))
        years = ({int(p["start"]), int(p["end"])} if p.get("op") == "relative_change_compare"
                 else ({int(p["year"])} if p.get("year") is not None else set()))
        cells = []
        for c in q.gold_chart_ids:
            series = parse_deplot(full[c])["series"]
            t = ds.store.table(c)
            sub = t[t["entity_id"].isin(ents) & t["year"].astype(int).isin(years)]
            for lab, y, v in zip(sub["entity_label"], sub["year"].astype(int), sub["value"]):
                k = match_series(lab, series)
                got = series.get(k, {}).get(y) if k is not None else None
                cells.append({"chart_id": c, "entity": lab, "year": int(y), "true": float(v),
                              "read": None if got is None else float(got)})
        if not cells or any(x["read"] is None for x in cells):
            continue
        if not any(abs(x["read"] - x["true"]) > 0.05 * max(abs(x["true"]), 1e-9) for x in cells):
            continue
        sel = list(q.gold_chart_ids)
        n = len(sel)
        fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.6), dpi=130, facecolor=SURFACE)
        axes = [axes] if n == 1 else list(axes)
        for ax, cid in zip(axes, sel):
            ch = ds.store.chart(cid)
            ax.imshow(mpimg.imread(str(dr.path(ch.image_path))))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{cid[-8:]} · {ch.measure_id} · gold", fontsize=7.5, color=GOOD, loc="left")
            lines = []
            for x in (x for x in cells if x["chart_id"] == cid):
                off = abs(x["read"] - x["true"]) > 0.05 * max(abs(x["true"]), 1e-9)
                lines.append(f"{x['entity']} {x['year']}: true {x['true']:.2f}, read {x['read']:.2f}"
                             + ("  ✗" if off else "  ✓"))
            ax.set_xlabel("\n".join(lines), fontsize=7.5, color=INK, loc="left")
        question = textwrap.fill(f"Q: {q.question}", width=64 * n)
        fig.suptitle(f"{caption}\n{question}\nreader answer {r['parsed']} vs gold {r['gold']} → WRONG (selection is "
                     "the gold set)", fontsize=8.5, color=BAD, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        fig.savefig(out / f"{case}.png", facecolor=SURFACE)
        plt.close(fig)
        print(f"wrote {case}.png ({q.question_id})")
        return {"case": case, "question_id": q.question_id, "question": q.question, "method": "gold_evidence",
                "reader": tables, "answer": r["parsed"], "gold_answer": r["gold"], "cells": cells, "gold": sel}
    print(f"skip {case}: no matching question")
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    dr = DataRoot(ap.parse_args().data_root)
    out = REPO / "reports" / "figures" / "gallery"
    out.mkdir(parents=True, exist_ok=True)
    datasets, made = {}, []
    for case, dsn, run, method, cat, size, caption, *qid in CASES:
        rows_p = dr.path(f"runs/{run}/test/eval/{method}_rows.jsonl")
        sels_p = dr.path(f"runs/{run}/test/selections/{method}.jsonl")
        if not rows_p.exists() or not sels_p.exists():
            print(f"skip {case}: {run}/{method} missing")
            continue
        rows = [json.loads(line) for line in rows_p.read_text().splitlines()]
        row = pick(rows, cat, size, qid[0] if qid else None)
        if row is None:
            print(f"skip {case}: no {cat} row")
            continue
        sel = next(json.loads(line)["selected_chart_ids"] for line in sels_p.read_text().splitlines()
                   if json.loads(line)["question_id"] == row["question_id"])
        if dsn not in datasets:
            datasets[dsn] = load_dataset(dr, f"data/datasets/{dsn}")
        made.append(render(case, dr, datasets[dsn], row, sel, caption, method, out))
        print(f"wrote {case}.png ({row['question_id']})")
    rc = reader_case(dr, out)
    if rc is not None:
        made.append(rc)
    (out / "gallery.json").write_text(json.dumps(made, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
