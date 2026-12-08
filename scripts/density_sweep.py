"""Matched-concept density sweep (sg035, lanes DS / DSE): reference-chart answer accuracy by series count (analysis only).

    python scripts/density_sweep.py --data-root /scratch/<user>/chord

The tracks chartlake_lite_dense{_n2,_n4,} differ only in countries per chart (2 / 4 / 8; same concepts, years, snapshots
and country order). Reads each reader's ``gold_evidence_rows.jsonl`` (answers from the reference charts) and the test
questions' reference programs (private; evaluation side only). Prints, per n and reader: raw accuracy, accuracy
standardized to the n = 8 operation mix (the primary read-out, fixed in q_DS_density_gpu.sh before any answer), per-operation
accuracy, numeric-answer accuracy, and n - 8 differences with unpaired lineage-bootstrap CIs; then the paired targeted -
full-table difference per n. Writes ``reports/density_sweep.json`` (``--stage b``: the bridge replication, lane DSB,
``reports/density_sweep_stage_b.json``).

``--grade propagated`` (sg001, post hoc, a sensitivity analysis for the team's tolerance decision; not the reported metric)
re-grades the scalar female-minus-male gap questions with the cell tolerance carried through the subtraction: correct iff
|x - g| <= max(0.1, 0.02 * (|a| + |b|)), where a and b are the two reference cells. A reader whose every cell is within 2%
always passes it; the stored strict grade (max(0.1, 2% of the gap)) does not. ``--grade lenient`` uses the stored lenient
flag (max(0.5, 10%)). Other answers keep the strict grade. Output gets a ``_grade-<name>`` suffix.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATASETS = {2: "chartlake_lite_dense_n2", 4: "chartlake_lite_dense_n4", 8: "chartlake_lite_dense",
            12: "chartlake_lite_dense_n12"}  # n12: lane BK extension (sg035)
READERS = ["loratable7b_r42", "loratable7b_r43", "loratable7b_r44", "vlmtable7b", "targeted7b"]
STAGE = "a"  # "b": the set-setting replication (lane DSB) on chartlake_lite_dense_bridge{_n2,_n4,}
DATASETS_B = {2: "chartlake_lite_dense_bridge_n2", 4: "chartlake_lite_dense_bridge_n4", 8: "chartlake_lite_dense_bridge"}


GRADE = "strict"
SPLIT = "test"  # "dev": our renderer's World Bank charts at the same density (lane RD, sg032)


def run_dir(n: int, reader: str) -> str:
    sfx = "_t1536" if n == 12 and reader != "targeted7b" else ""  # 768 tokens truncate 12 x 10 tables (lane BKT)
    if SPLIT == "dev":
        ev = "eval_dense_bm25_k20" if n == 8 else f"eval_dense_n{n}_bm25_k20"
        return f"tableqadev_{reader}{sfx}_{ev}"
    if STAGE == "b":
        if n == 8:
            return {"loratable7b_r42": "tableqaap_evalsets_denseb_rrf_k40", "loratable7b_r43": "tableqaap_evalsets_denseb_rrf_r43_k40",
                    "loratable7b_r44": "tableqaap_evalsets_denseb_rrf_r44_k40", "vlmtable7b": "tableqa7b_evalsets_denseb_rrf_k40",
                    "targeted7b": "tableqatg7b_evalsets_denseb_rrf_k40"}[reader]
        return f"tableqa_{reader}_evalsets_denseb_n{n}_bm25_k40"
    if n == 8:
        return {"loratable7b_r42": "tableqaap_eval_dense_rrf_k20", "loratable7b_r43": "tableqaap_eval_dense_rrf_r43_k20",
                "loratable7b_r44": "tableqaap_eval_dense_rrf_r44_k20", "vlmtable7b": "tableqa7b_eval_dense_rrf_k20",
                "targeted7b": "tableqatg7b_eval_dense_rrf_k20"}[reader]
    ev = f"eval_dense_n{n}_bm25_k20"
    return f"tableqatg7b_{ev}" if reader == "targeted7b" else f"tableqa_{reader}{sfx}_{ev}"


def load_rows(runs: Path, n: int, reader: str, ops: dict, cells: dict | None = None) -> list[dict] | None:
    f = runs / run_dir(n, reader) / "gold_evidence_rows.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    for r in rows:
        r["op"] = ops[r["question_id"]]
        if GRADE == "lenient" and r.get("answer_type") == "number":
            r["correct"] = bool(r.get("correct_lenient"))
        elif GRADE == "propagated" and r.get("answer_type") == "number":
            x = r.get("parsed")
            r["correct"] = x is not None and abs(float(x) - float(r["gold"])) <= max(0.1, 0.02 * cells[r["question_id"]])
    return rows


def gap_cells(qf: Path, split: str) -> dict:
    """|a| + |b| of each scalar-difference question's two reference cells (private tables; evaluation side only)."""
    import pandas as pd
    tables, out = {}, {}
    for line in qf.read_text().splitlines():
        q = json.loads(line)
        pr = q["program"]
        if q["split"] != split or q["answer_type"] != "number":
            continue
        assert pr.get("op") == "scalar" and pr.get("inner_op") == "difference" and len(q["gold_chart_ids"]) == 2, q["question_id"]
        tot = 0.0
        for cid in q["gold_chart_ids"]:
            if cid not in tables:
                tables[cid] = pd.read_parquet(qf.parent.parent / "tables" / f"{cid}.parquet")
            t = tables[cid]
            v = t[(t.entity_id == pr["entity"]) & (t.year == pr["year"])].value
            assert len(v) == 1, (q["question_id"], cid)
            tot += abs(float(v.iloc[0]))
        out[q["question_id"]] = tot
    return out


def standardized(rows: list[dict], weights: dict) -> float:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["op"]].append(float(r["correct"]))
    tot = sum(w for o, w in weights.items() if by.get(o))
    return sum(w * np.mean(by[o]) for o, w in weights.items() if by.get(o)) / tot


def boot(rows: list[dict], stat, rng, n_boot: int = 2000) -> np.ndarray:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["lineage_group"]].append(r)
    keys = sorted(groups)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        out.append(stat([r for k in pick for r in groups[keys[k]]]))
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--stage", choices=["a", "b"], default="a")
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--grade", choices=["strict", "propagated", "lenient"], default="strict")
    a = ap.parse_args()
    global STAGE, DATASETS, SPLIT, GRADE
    STAGE, SPLIT, GRADE = a.stage, a.split, a.grade
    if STAGE == "b":
        DATASETS = DATASETS_B
    runs = Path(a.data_root) / "runs"
    root = runs.parent
    ops, mix, cells = {}, {}, {}
    for n, d in list(DATASETS.items()):
        c = collections.Counter()
        qf = root / "data" / "datasets" / d / "questions" / "questions.jsonl"
        if not qf.exists():
            del DATASETS[n]
            continue
        for line in qf.read_text().splitlines():
            q = json.loads(line)
            if q["split"] == SPLIT:
                ops[q["question_id"]] = q["program"].get("op")
                c[q["program"].get("op")] += 1
        mix[n] = dict(c)
        if GRADE == "propagated":
            cells.update(gap_cells(qf, SPLIT))
    w8 = mix[8]
    raw = lambda rs: float(np.mean([r["correct"] for r in rs]))  # noqa: E731
    std = lambda rs: standardized(rs, w8)  # noqa: E731
    rng = np.random.default_rng(0)
    res = {"mix": mix, "by_n": {}, "diff_vs_8": {}, "targeted_minus_full": {}}
    allrows = {(n, rd): load_rows(runs, n, rd, ops, cells) for n in DATASETS for rd in READERS}
    print("| n | reader | questions | raw [95% CI] | standardized to n8 mix [95% CI] | numeric | " +
          " | ".join(sorted(w8)) + " |")
    print("|---:|---|---:|---:|---:|---:|" + "---:|" * len(w8))
    for n in DATASETS:
        for rd in READERS:
            rows = allrows[(n, rd)]
            if rows is None:
                continue
            br, bs = boot(rows, raw, rng), boot(rows, std, rng)
            per_op = {o: float(np.mean([r["correct"] for r in rows if r["op"] == o])) for o in sorted(w8)
                      if any(r["op"] == o for r in rows)}
            num = [r["correct"] for r in rows if r.get("answer_type") == "number"]
            e = {"n_questions": len(rows), "raw": raw(rows), "raw_ci": list(np.quantile(br, [.025, .975])),
                 "std": std(rows), "std_ci": list(np.quantile(bs, [.025, .975])), "per_op": per_op,
                 "numeric": float(np.mean(num)) if num else None}
            res["by_n"][f"{n}/{rd}"] = e
            print(f"| {n} | {rd} | {len(rows)} | {e['raw']:.3f} [{e['raw_ci'][0]:.3f}, {e['raw_ci'][1]:.3f}] | "
                  f"{e['std']:.3f} [{e['std_ci'][0]:.3f}, {e['std_ci'][1]:.3f}] | "
                  f"{e['numeric']:.3f} | " + " | ".join(f"{per_op.get(o, float('nan')):.3f}" for o in sorted(w8)) + " |")
    print("\nn - 8 differences (unpaired lineage bootstrap, independent resampling per track):")
    for n in (x for x in DATASETS if x != 8):
        for rd in READERS:
            a, b = allrows[(n, rd)], allrows[(8, rd)]
            if a is None or b is None:
                continue
            for name, f in (("raw", raw), ("std", std)):
                d = boot(a, f, rng) - boot(b, f, rng)
                pt = f(a) - f(b)
                lo, hi = np.quantile(d, [.025, .975])
                res["diff_vs_8"][f"{n}/{rd}/{name}"] = {"diff": pt, "ci": [float(lo), float(hi)]}
                print(f"  n{n} - n8, {rd:16s} {name}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("\nTargeted - full-table r42, paired on the same questions (lineage bootstrap):")
    for n in DATASETS:
        t, f_ = allrows[(n, "targeted7b")], allrows[(n, "loratable7b_r42")]
        if t is None or f_ is None:
            continue
        fm = {r["question_id"]: r for r in f_}
        pr = [{"lineage_group": r["lineage_group"], "op": r["op"],
               "correct": float(r["correct"]) - float(fm[r["question_id"]]["correct"])} for r in t if r["question_id"] in fm]
        d = boot(pr, raw, rng)
        lo, hi = np.quantile(d, [.025, .975])
        res["targeted_minus_full"][str(n)] = {"diff": raw(pr), "ci": [float(lo), float(hi)], "n": len(pr)}
        print(f"  n{n}: {raw(pr):+.3f} [{lo:+.3f}, {hi:+.3f}] (n = {len(pr)})")
    res["grade"] = GRADE
    name = ("density_sweep.json" if STAGE == "a" else "density_sweep_stage_b.json").replace(
        ".json", "_dev.json" if SPLIT == "dev" else ".json")
    if GRADE != "strict":
        name = name.replace(".json", f"_grade-{GRADE}.json")
    (REPO / "reports" / name).write_text(json.dumps(res, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
