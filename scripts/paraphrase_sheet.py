"""Human spot-check sheet for track T1 paraphrases (analysis only).

    python scripts/paraphrase_sheet.py --data-root /scratch/<user>/chord [--run runs/para_phi4_t1] [--n 60]

Samples accepted paraphrases deterministically, stratified by question template, plus every question whose
paraphrase was never accepted, and writes ``reports/t1_paraphrase/review.{md,csv}`` with empty
``same_meaning`` (yes / no / unclear) and ``notes`` columns. The automatic checks (years, entity names, one
question) and the LLM judge both miss some meaning changes, e.g. "percentage change" turned into "change",
so the agreement rate a reviewer finds is the number to report next to T1 results.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chord.hashing import stable_hash
from chord.storage import DataRoot

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--run", default="runs/para_phi4_t1")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    dr = DataRoot(a.data_root)
    rows = [json.loads(x) for x in dr.path(f"{a.run}/replies.jsonl").read_text().splitlines()]
    best: dict[str, dict] = {}  # the accepted attempt (as run_paraphrase uses it), else the last one
    for r in sorted(rows, key=lambda r: r["attempt"]):
        if r["question"] not in best or best[r["question"]]["reasons"]:
            best[r["question"]] = r
    templates = {}
    for d in json.loads(dr.path(f"{a.run}/run.json").read_text())["params"]["datasets"]:
        for line in dr.path(f"{d}/questions/questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            templates.setdefault(q["question"], q["template_id"].split("/")[0])
    accepted = defaultdict(list)
    failed = []
    for text, r in best.items():
        (failed if r["reasons"] else accepted[templates.get(text, "?")]).append(r)
    per = max(1, a.n // max(1, len(accepted)))
    sample = [r for t in sorted(accepted)
              for r in sorted(accepted[t], key=lambda r: stable_hash(r["question"], 8))[:per]]
    out = REPO / "reports" / "t1_paraphrase"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "review.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "template", "status", "original", "paraphrase", "attempt", "auto_reasons",
                    "same_meaning", "notes"])
        for i, r in enumerate(sample + failed, 1):
            w.writerow([f"P{i:03d}", templates.get(r["question"], "?"), "rejected" if r["reasons"] else "accepted",
                        r["question"], r["paraphrase"], r["attempt"], " ".join(r["reasons"]), "", ""])
    n_acc = sum(len(v) for v in accepted.values())
    md = ["# T1 paraphrase review sheet", "",
          f"{n_acc} of {len(best)} distinct questions have an accepted paraphrase; {len(failed)} kept their original "
          f"text. {len(sample)} accepted ones are sampled below ({per} per template), followed by the rejected ones. "
          "Fill `same_meaning` (yes / no / unclear) in `review.csv`: does the paraphrase ask for exactly the same "
          "thing (measure, groups, countries, years, computation, direction)?", ""]
    for i, r in enumerate(sample + failed, 1):
        md += [f"**P{i:03d}** · {templates.get(r['question'], '?')} · "
               f"{'rejected: ' + ', '.join(r['reasons']) if r['reasons'] else 'accepted'}  ",
               f"Original: {r['question']}  ", f"Paraphrase: {r['paraphrase']}", ""]
    (out / "review.md").write_text("\n".join(md) + "\n")
    print(f"wrote {len(sample)} sampled + {len(failed)} rejected to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
