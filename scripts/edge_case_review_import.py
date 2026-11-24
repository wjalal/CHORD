"""Read a reviewer's answers from the blind review pack back into the edge-case sheet.

    python scripts/edge_case_review_import.py --answers chart_check_answers_<name>.csv [--force]

``--answers``: the CSV the review page downloads (``item,answer,notes,reviewer``) or the pack's filled
``answers_sheet.csv`` (``item,question,charts,answer,notes``). Each item is mapped through
``reports/edge_cases/review_key.csv`` (written by ``scripts/edge_case_review_pack.py``) to every sheet case it stands
for, and ``human_verdict`` / ``notes`` in ``reports/edge_cases/edge_cases.csv`` are filled: YES -> valid, NO -> invalid,
CANT_TELL -> ambiguous. Cases already filled are left alone unless ``--force``. Prints agreement with the oracle and
lists the disagreements.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SHEET = REPO / "reports" / "edge_cases" / "edge_cases.csv"
KEY = REPO / "reports" / "edge_cases" / "review_key.csv"
VERDICT = {"YES": "valid", "NO": "invalid", "CANT_TELL": "ambiguous"}


def _norm(ans: str) -> str | None:
    a = re.sub(r"[^A-Z]", "", ans.upper())
    return {"YES": "YES", "Y": "YES", "NO": "NO", "N": "NO", "CANTTELL": "CANT_TELL", "CANNOTTELL": "CANT_TELL",
            "UNSURE": "CANT_TELL"}.get(a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite cases that already have a human_verdict")
    a = ap.parse_args()
    key = {r["item"]: r["cases"].split() for r in csv.DictReader(KEY.open())}
    answers, bad = {}, []
    for r in csv.DictReader(Path(a.answers).open(encoding="utf-8-sig")):
        item = (r.get("item") or "").strip()
        if not item:
            continue
        if item not in key:
            bad.append(f"{item}: not in review_key.csv")
            continue
        v = _norm(r.get("answer") or "")
        if v is None:
            bad.append(f"{item}: unanswered or unreadable answer {r.get('answer')!r}")
            continue
        note = (r.get("notes") or "").strip()
        who = (r.get("reviewer") or "").strip()
        answers[item] = (VERDICT[v], f"{who}: {note}" if who and note else note)

    with SHEET.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    by_case = {r["case"]: r for r in rows}
    filled = skipped = 0
    for item, (verdict, note) in answers.items():
        for case in key[item]:
            r = by_case[case]
            if r["human_verdict"].strip() and not a.force:
                skipped += 1
                continue
            r["human_verdict"], r["notes"] = verdict, note
            filled += 1
    with SHEET.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"items answered {len(answers)} / {len(key)}; cases filled {filled}, kept (already filled) {skipped}")
    for b in bad:
        print("  skipped", b)
    done = [r for r in rows if r["human_verdict"].strip()]
    agree = sum(r["human_verdict"] == r["oracle_verdict"] for r in done)
    print(f"cases with a human verdict {len(done)} / {len(rows)}; agree with oracle {agree} "
          f"({Counter(r['human_verdict'] for r in done)})")
    for r in done:
        if r["human_verdict"] != r["oracle_verdict"]:
            print(f"  {r['case']} {r['stratum']}: oracle {r['oracle_verdict']} ({r['oracle_reasons']}), "
                  f"human {r['human_verdict']}: {r['notes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
