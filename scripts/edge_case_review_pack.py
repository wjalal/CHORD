"""Blind review pack for the edge-case sheet: a self-contained folder a reviewer with no project context can use.

    python scripts/edge_case_review_pack.py --data-root /scratch/<user>/chord --out /scratch/<user>/chord/edge_case_review

Reads ``reports/edge_cases/edge_cases.csv`` (built by ``scripts/edge_case_sheet.py``) and writes ``--out`` (plus
``<out>.zip``) with only what the reviewer needs: each question and its chart images, nothing else. Not in the pack:
the oracle verdict and reasons, the twin type (stratum / mutations), chart and question ids, dataset names. Cases with
the same question and byte-identical images (the WDI v1 and v1-bridge sheets share some) are shown once. Item order
and the chart order within an item are shuffled (fixed seed), because the sheet groups cases by stratum.

The key from review items back to sheet cases is written to ``reports/edge_cases/review_key.csv`` (never into the
pack). ``scripts/edge_case_review_import.py`` reads the reviewer's answers back into ``edge_cases.csv``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SHEET = REPO / "reports" / "edge_cases" / "edge_cases.csv"
KEY = REPO / "reports" / "edge_cases" / "review_key.csv"
SEED = 20261123

INSTRUCTIONS = """\
CHART CHECK: INSTRUCTIONS
=========================

What this is
------------
There are 45 items. Each item is one question and two or three charts. For each item,
decide one thing:

    Using ONLY these charts together, could someone answer the question correctly?

You do NOT need to work out the answer. You only judge whether the charts contain
what is needed to answer it.

How to start
------------
1. Unzip the folder if it is zipped. Keep review.html and the "images" folder together.
2. Open review.html in a web browser (Chrome, Firefox, Edge or Safari). No internet is needed.
3. Type your name at the top, read the short guide on the page, and start with item 1.

How to judge an item
--------------------
Answer YES if, between them, the charts show everything the question needs:

  * The exact measure(s) the question asks about. Read each chart's title and y-axis
    label. For example, if the question is about "female unemployment rate", a chart of
    "unemployment rate, total" or "male unemployment rate" is not the same thing.
  * Every country the question names (check the legends).
  * Every year the question needs (check the x-axis).
  * Values in a form that lets you answer. Different chart styles (lines or bars),
    units (for example % versus per 1,000) or a logarithmic axis are fine if you could
    still read and compare the values.
    Some charts show an INDEX instead of real values (the axis says something like
    "index, 2016 = 100"). An index shows how much a value changed relative to the base
    year, in percent, but not the actual value. Decide whether the question can still
    be answered from that.

Answer NO if something needed is missing or wrong. Say what in the notes, for example
"Chart 2 shows the total rate, not the female rate" or "Ghana is not in any chart".

Answer CAN'T TELL only if you really cannot decide, for example if a chart is unreadable
or the question is unclear. Say why in the notes.

Good to know
------------
  * Some items are YES and some are NO. There is no target number of either.
  * The same chart may appear in more than one item. Judge each item on its own.
  * Don't look anything up and don't use outside knowledge. Use the charts only.
  * Exact values don't matter. Approximate reading is fine.
  * It takes about 1-2 minutes per item, so about an hour in total.

Saving and sending your answers
-------------------------------
  * Your answers are saved automatically in this browser on this computer, so you can
    close the page and come back later. Use the same browser.
  * When you are done (or before you take a long break), click "Download answers".
    This saves a file named like chart_check_answers_<your name>.csv. Send that file back
    to the person who gave you this task.
  * If the page ever loses your answers, click "Load answers" and choose the file you
    downloaded.
  * No browser? Fill answers_sheet.csv in Excel or Google Sheets instead. For each item
    number, put YES, NO or CANT_TELL in the "answer" column and anything useful in "notes".
    The charts are in the images folder, named by item number (item01_chart1.png, ...).
"""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chart Check</title>
<style>
  :root { --bg:#f6f6f4; --card:#ffffff; --ink:#1d1d1f; --muted:#5f6368; --line:#d9d9d6;
          --yes:#1e7d4f; --no:#b3261e; --unsure:#8a6d00; --accent:#1a56db; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#16171a; --card:#1f2125; --ink:#ececec; --muted:#a3a7ad; --line:#383b40;
            --yes:#4cc38a; --no:#f2726a; --unsure:#e0b84a; --accent:#7aa2ff; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 1200px; margin: 0 auto; padding: 16px; }
  header { display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }
  h1 { font-size: 22px; margin: 0; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin-top:14px; }
  details summary { cursor:pointer; font-weight:600; }
  .guide li { margin: 4px 0; }
  .who input { font:inherit; padding:6px 10px; border:1px solid var(--line); border-radius:6px;
               background:var(--card); color:var(--ink); width: 220px; }
  .progress { color:var(--muted); }
  .bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; margin-top:6px; }
  .bar > div { height:100%; background:var(--accent); width:0; }
  .qnum { color:var(--muted); font-size:14px; }
  .question { font-size: 20px; font-weight: 600; margin: 4px 0 0; }
  .charts { display:grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap:14px; margin-top:14px; }
  figure { margin:0; border:1px solid var(--line); border-radius:8px; padding:8px; background:#fff; }
  figure img { width:100%; height:auto; display:block; }
  figcaption { color:#333; font-weight:600; font-size:14px; margin-bottom:6px; }
  figure a { color:#1a56db; font-size:13px; }
  .choices { display:flex; flex-wrap:wrap; gap:10px; margin-top:6px; }
  .choice { flex: 1 1 220px; border:2px solid var(--line); border-radius:8px; padding:10px 12px; cursor:pointer;
            background:var(--card); color:var(--ink); font:inherit; text-align:left; }
  .choice b { display:block; }
  .choice small { color:var(--muted); }
  .choice[data-v="YES"].on { border-color:var(--yes); box-shadow: inset 0 0 0 2px var(--yes); }
  .choice[data-v="NO"].on { border-color:var(--no); box-shadow: inset 0 0 0 2px var(--no); }
  .choice[data-v="CANT_TELL"].on { border-color:var(--unsure); box-shadow: inset 0 0 0 2px var(--unsure); }
  textarea { width:100%; min-height:70px; font:inherit; padding:8px; border:1px solid var(--line); border-radius:6px;
             background:var(--card); color:var(--ink); margin-top:8px; }
  .hint { color:var(--muted); font-size:14px; }
  .nav { display:flex; flex-wrap:wrap; gap:10px; justify-content:space-between; margin-top:14px; }
  button.btn { font:inherit; padding:8px 14px; border-radius:6px; border:1px solid var(--line); background:var(--card);
               color:var(--ink); cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
  .grid { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .grid button { width:40px; height:32px; border-radius:6px; border:1px solid var(--line); background:var(--card);
                 color:var(--ink); cursor:pointer; font: 13px system-ui, sans-serif; }
  .grid button.done { background:var(--accent); color:#fff; border-color:var(--accent); }
  .grid button.cur { outline: 2px solid var(--ink); outline-offset: 1px; }
  .warn { color:var(--no); font-size:14px; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Chart Check</h1>
    <label class="who">Your name: <input id="name" placeholder="type your name"></label>
  </header>

  <div class="card">
    <details id="guideBox" open>
      <summary>How to do this (read once)</summary>
      <div class="guide">
        <p>Each item is a <b>question</b> and <b>2–3 charts</b>. Decide: <b>using only these charts together, could someone
          answer the question correctly?</b> You don't need to work out the answer.</p>
        <p><b>Yes</b> if, between them, the charts show everything the question needs:</p>
        <ul>
          <li>the <b>exact measure(s)</b> asked about. Read each chart's title and y-axis label: "unemployment rate, total"
            is not "female unemployment rate";</li>
          <li><b>every country</b> the question names (check the legends);</li>
          <li><b>every year</b> the question needs (check the x-axis);</li>
          <li>values in a form that lets you answer. Different chart styles, units or a logarithmic axis are fine. Some charts
            show an <b>index</b> (e.g. "index, 2016 = 100"): it shows the change relative to the base year in percent, not the
            actual value. Decide whether the question can still be answered from that.</li>
        </ul>
        <p><b>No</b> if something needed is missing or wrong. Say what in the notes (e.g. "Chart 2 shows the total rate,
          not the female rate").<br><b>Can't tell</b> only if you really can't decide. Say why.</p>
        <p class="hint">Some items are Yes and some No; there is no quota. The same chart can appear in several items.
          Use only the charts; don't look anything up. Approximate reading is fine. Answers save automatically in this
          browser. When finished, click <b>Download answers</b> and send the file back.</p>
      </div>
    </details>
  </div>

  <div class="card">
    <div class="progress"><span id="count"></span></div>
    <div class="bar"><div id="barFill"></div></div>
    <div class="grid" id="grid"></div>
  </div>

  <div class="card" id="item">
    <div class="qnum" id="qnum"></div>
    <p class="question" id="question"></p>
    <div class="charts" id="charts"></div>
  </div>

  <div class="card">
    <div><b>Could these charts, together, answer the question?</b></div>
    <div class="choices" id="choices">
      <button class="choice" data-v="YES"><b>Yes</b><small>everything needed is there</small></button>
      <button class="choice" data-v="NO"><b>No</b><small>something needed is missing or wrong</small></button>
      <button class="choice" data-v="CANT_TELL"><b>Can't tell</b><small>I really can't decide</small></button>
    </div>
    <textarea id="notes" placeholder="Notes: what is missing or wrong, or why you can't tell (optional for Yes)"></textarea>
    <div class="warn" id="warn"></div>
    <div class="nav">
      <div>
        <button class="btn" id="prev">&larr; Previous</button>
        <button class="btn primary" id="next">Next &rarr;</button>
      </div>
      <div>
        <button class="btn" id="load">Load answers</button>
        <button class="btn primary" id="download">Download answers</button>
        <input type="file" id="file" accept=".csv,text/csv" hidden>
      </div>
    </div>
  </div>
</main>

<script>
const ITEMS = __ITEMS__;
const STORE = "chart_check_answers_v1";
let answers = {};   // item -> {answer, notes}
let cur = 0;

function load() {
  try { const s = localStorage.getItem(STORE); if (s) { const o = JSON.parse(s); answers = o.answers || {}; cur = o.cur || 0;
        document.getElementById("name").value = o.name || ""; } } catch (e) {}
}
function save() {
  try { localStorage.setItem(STORE, JSON.stringify({answers, cur, name: document.getElementById("name").value})); } catch (e) {}
}
function done(id) { return answers[id] && answers[id].answer; }

function render() {
  const it = ITEMS[cur];
  document.getElementById("qnum").textContent = `Item ${cur + 1} of ${ITEMS.length}`;
  document.getElementById("question").textContent = it.question;
  const box = document.getElementById("charts"); box.innerHTML = "";
  it.charts.forEach((src, i) => {
    const f = document.createElement("figure");
    f.innerHTML = `<figcaption>Chart ${i + 1}</figcaption><img alt="Chart ${i + 1}" src="${src}">` +
                  `<a href="${src}" target="_blank" rel="noopener">open full size</a>`;
    box.appendChild(f);
  });
  const a = answers[it.id] || {};
  document.querySelectorAll(".choice").forEach(b => b.classList.toggle("on", b.dataset.v === a.answer));
  document.getElementById("notes").value = a.notes || "";
  document.getElementById("warn").textContent = "";
  document.getElementById("prev").disabled = cur === 0;
  document.getElementById("next").textContent = cur === ITEMS.length - 1 ? "Finish" : "Next →";
  const n = ITEMS.filter(x => done(x.id)).length;
  document.getElementById("count").textContent = `${n} of ${ITEMS.length} answered`;
  document.getElementById("barFill").style.width = (100 * n / ITEMS.length) + "%";
  const g = document.getElementById("grid"); g.innerHTML = "";
  ITEMS.forEach((x, i) => { const b = document.createElement("button"); b.textContent = i + 1;
    b.className = (done(x.id) ? "done " : "") + (i === cur ? "cur" : ""); b.title = done(x.id) ? "answered" : "not answered";
    b.onclick = () => go(i); g.appendChild(b); });
  save();
}
function go(i) { cur = Math.max(0, Math.min(ITEMS.length - 1, i)); render(); window.scrollTo(0, 0); }
function setAnswer(v) { const id = ITEMS[cur].id; answers[id] = Object.assign({}, answers[id], {answer: v}); render(); }

document.querySelectorAll(".choice").forEach(b => b.onclick = () => setAnswer(b.dataset.v));
document.getElementById("notes").oninput = e => { const id = ITEMS[cur].id;
  answers[id] = Object.assign({}, answers[id], {notes: e.target.value}); save(); };
document.getElementById("name").oninput = save;
document.getElementById("prev").onclick = () => go(cur - 1);
document.getElementById("next").onclick = () => {
  const a = answers[ITEMS[cur].id] || {};
  if (!a.answer) { document.getElementById("warn").textContent = "Pick Yes, No or Can't tell (or use the numbers above to skip)."; return; }
  if (cur === ITEMS.length - 1) {
    const left = ITEMS.map((x, i) => done(x.id) ? null : i + 1).filter(Boolean);
    document.getElementById("warn").textContent = left.length ? `Still unanswered: items ${left.join(", ")}.`
      : "All items answered. Click “Download answers” and send the file back. Thank you!";
    return;
  }
  go(cur + 1);
};

function csvCell(s) { s = String(s == null ? "" : s); return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }
document.getElementById("download").onclick = () => {
  const name = document.getElementById("name").value.trim();
  const rows = [["item", "answer", "notes", "reviewer"]].concat(
    ITEMS.map(x => [x.id, (answers[x.id] || {}).answer || "", (answers[x.id] || {}).notes || "", name]));
  const blob = new Blob([rows.map(r => r.map(csvCell).join(",")).join("\r\n") + "\r\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "chart_check_answers_" + (name.replace(/[^A-Za-z0-9_-]+/g, "_") || "reviewer") + ".csv";
  document.body.appendChild(a); a.click(); a.remove();
};

function parseCsv(text) {
  const rows = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) { const c = text[i];
    if (q) { if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; } else if (c === '"') q = false; else cell += c; }
    else if (c === '"') q = true; else if (c === ",") { row.push(cell); cell = ""; }
    else if (c === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; } else if (c !== "\r") cell += c; }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}
document.getElementById("load").onclick = () => document.getElementById("file").click();
document.getElementById("file").onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  f.text().then(t => { const rows = parseCsv(t); const h = rows.shift() || [];
    const ix = k => h.indexOf(k); let n = 0;
    rows.forEach(r => { const id = r[ix("item")]; if (!ITEMS.some(x => x.id === id)) return;
      answers[id] = {answer: (r[ix("answer")] || "").trim().toUpperCase(), notes: r[ix("notes")] || ""}; n++;
      if (ix("reviewer") >= 0 && r[ix("reviewer")]) document.getElementById("name").value = r[ix("reviewer")]; });
    render(); alert(`Loaded answers for ${n} items.`); });
};

load(); render();
</script>
</body>
</html>
"""


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True, help="pack folder to create (must not exist)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new --out")
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    charts_dir = lambda ds: Path(a.data_root) / "data" / "datasets" / f"chartlake_lite_{ds}" / "charts"

    # One review item per (question, set of image contents); duplicates map to the same item.
    groups: dict[tuple, dict] = {}
    for r in rows:
        paths = [charts_dir(r["dataset"]) / f"{c}.png" for c in r["chart_ids"].split()]
        key = (r["question"], tuple(sorted(_sha(p) for p in paths)))
        g = groups.setdefault(key, {"question": r["question"], "paths": paths, "chart_ids": r["chart_ids"].split(),
                                    "cases": []})
        g["cases"].append(r["case"])
    rng = random.Random(SEED)
    items = list(groups.values())
    rng.shuffle(items)

    (out / "images").mkdir(parents=True)
    page_items, key_rows = [], []
    for n, g in enumerate(items, 1):
        item = f"item{n:02d}"
        order = list(range(len(g["paths"])))
        rng.shuffle(order)
        srcs = []
        for k, j in enumerate(order, 1):
            name = f"images/{item}_chart{k}.png"
            shutil.copyfile(g["paths"][j], out / name)
            srcs.append(name)
        page_items.append({"id": item, "question": g["question"], "charts": srcs})
        key_rows.append({"item": item, "cases": " ".join(g["cases"]),
                         "chart_order": " ".join(g["chart_ids"][j] for j in order)})

    (out / "review.html").write_text(PAGE.replace("__ITEMS__", json.dumps(page_items, ensure_ascii=False)), encoding="utf-8")
    (out / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    with (out / "answers_sheet.csv").open("w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel reads UTF-8
        w = csv.writer(f)
        w.writerow(["item", "question", "charts", "answer", "notes"])
        for it in page_items:
            w.writerow([it["id"], it["question"], " ".join(Path(s).name for s in it["charts"]), "", ""])
    with KEY.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "cases", "chart_order"])
        w.writeheader()
        w.writerows(key_rows)
    with zipfile.ZipFile(f"{out}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            z.write(p, Path(out.name) / p.relative_to(out))
    print(json.dumps({"items": len(page_items), "cases": len(rows), "pack": str(out), "zip": f"{out}.zip",
                      "key": str(KEY.relative_to(REPO))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
