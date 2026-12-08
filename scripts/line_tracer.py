"""Pixel line tracer for multi-series line charts (sg001, a candidate fix for dense-chart value reading; analysis tool).

    python scripts/line_tracer.py --data-root /scratch/<user>/chord --dataset data/datasets/chartlake_lite_dense \
        --ocr runs/ocr_qwen25vl3b_dense --base runs/loratable7b_r42_dense --splits train --output-dir runs/trace_dense_train

Reads only public inputs: the chart PNG, its OCR text and a VLM derender run (``--base``). Per line chart:

1. y calibration: the axis's tick values from the OCR text (numbers on their own line, e.g. "80%") and the light-gray
   gridline rows in the image; the lowest tick sits on the lowest gridline. Linear or log (geometric ticks).
2. x calibration: the plot block is the first contiguous run of coloured columns; the years are the title's range
   (OCR "2011 to 2020", else the base table's years), equally spaced across the block.
3. Series: the plot's exact pixel colours, most frequent first (anti-aliased blends are rare per exact value), pruned
   to distinct colours. Each year's value is the median row of the pixels nearest each colour in a 5-px column window.
4. Names: traced series are assigned to the base table's series by minimum mean |difference| (Hungarian). The base
   table supplies the names, and the values where tracing fails (bars, shared colours, hidden overlaps).

Writes a derender run (``ocr.json`` + ``ocr_manifest.json``, the format ``load_ocr`` / ``table-qa --derender`` read) for
the whole corpus. Charts outside ``--splits`` keep the base text unchanged, so development can stay off the test split.
``trace.jsonl`` records, per chart, whether it was traced and why not.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chord.data.build import load_dataset  # noqa: E402
from chord.hashing import sha256_file, stable_hash  # noqa: E402
from chord.io import read_json, write_json, write_jsonl  # noqa: E402
from chord.retrieval.derender import parse_deplot  # noqa: E402
from chord.retrieval.ocr_optional import load_ocr  # noqa: E402
from chord.storage import DataRoot  # noqa: E402

_TICK = re.compile(r"^\s*([-+−]?\d[\d,]*(?:\.\d+)?)\s*(%|k|K|M|B|bn|billion|million)?\s*$")
_SCALE = {"k": 1e3, "K": 1e3, "M": 1e6, "million": 1e6, "B": 1e9, "bn": 1e9, "billion": 1e9}


def tick_values(ocr: str) -> list[float]:
    vals = set()
    for ln in ocr.split("\n"):
        m = _TICK.match(ln)
        if not m:
            continue
        v = float(m.group(1).replace(",", "").replace("−", "-").lstrip("+")) * _SCALE.get(m.group(2) or "", 1.0)
        if m.group(2) is None and float(v).is_integer() and 1900 <= v <= 2100:
            continue  # a year label
        vals.add(v)
    return sorted(vals)


def year_range(ocr: str, base_years: list[int]) -> list[int] | None:
    first = ocr.split("\n", 1)[0]
    m = re.search(r"\b((?:19|20)\d{2})\s*(?:to|-|–)\s*((?:19|20)\d{2})\b", first)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    return sorted(base_years) or None


def gridlines(im: np.ndarray) -> list[int]:
    """Rows with a long run of light-gray pixels (dashed gridlines and the solid baseline)."""
    mx, mn = im.max(2), im.min(2)
    gray = ((mx - mn) < 14) & (mx > 170) & (mx < 245)
    cnt = gray.sum(1)
    w = im.shape[1]
    nonwhite = (mx < 235).sum(1)  # text rows are dense in non-white pixels above and below; a gridline is thin
    rows = [y for y in range(3, im.shape[0] - 3) if cnt[y] > 0.22 * w
            and nonwhite[y - 3] < 0.6 * cnt[y] and nonwhite[y + 3] < 0.6 * cnt[y]]
    out: list[list[int]] = []
    for y in rows:
        if out and y - out[-1][-1] <= 1:
            out[-1].append(y)
        else:
            out.append([y])
    return [int(round(np.mean(g))) for g in out]


def calibrate(rows: list[int], ticks: list[float], log_axis: bool = False) -> tuple | None:
    """-> (value_of_row function, y_top, y_bottom) or None.

    Linear axes: the gridlines form a lattice (bottom row yb, spacing s) found from the gray rows alone (text rows also
    pass the gray-row test, so the lattice most rows support wins; misses inside its span count against it). The
    lowest tick sits on yb and each gridline adds the ticks' common step. The OCR's tick list only has to give the lowest
    tick and the step, so a hallucinated or missing tick does not break it. Log axes ("log axis" in the OCR): the
    gridline rows are matched one to one with the sorted ticks, else None.
    """
    if len(ticks) < 2 or len(rows) < 2:
        return None
    rows = sorted(rows)
    if log_axis:
        if any(t <= 0 for t in ticks) or len(rows) != len(ticks):
            return None
        ys = np.array(rows[::-1], float)  # bottom to top <-> ascending ticks
        lv = np.log(np.array(ticks, float))
        b_, a_ = np.polyfit(ys, lv, 1)
        if np.max(np.abs(a_ + b_ * ys - lv)) > 0.05:
            return None
        return (lambda y: float(np.exp(a_ + b_ * y))), float(rows[0]), float(rows[-1])
    d = np.diff(ticks)
    step = float(np.min(d))
    if step <= 0:
        return None
    on = [abs((t - ticks[0]) / step - round((t - ticks[0]) / step)) < 0.02 for t in ticks]
    if sum(on) < max(2, 0.8 * len(ticks)):
        return None
    best = None
    for yb in rows:
        for c in rows:
            if c >= yb:
                continue
            for m_ in range(1, 13):
                s_ = (yb - c) / m_
                if s_ < 8:
                    continue
                kmax = int((yb - rows[0]) / s_ + 0.2)
                hitk = [k for k in range(kmax + 1) if any(abs(yb - k * s_ - r) <= 1.5 for r in rows)]
                top = max(hitk)
                misses = (top + 1) - len(hitk)
                key = (len(hitk) - 0.5 * misses, round(s_, 1), yb)
                if best is None or key > best[0]:
                    best = (key, yb, s_, top)
    if best is None or best[0][0] < 3:
        return None
    _, yb, s, top = best
    yt = yb - top * s
    t0 = ticks[0]
    if len(ticks) == 2 and top > 1:  # the OCR kept only the end ticks: the axis spans them over the lattice
        step = (ticks[-1] - ticks[0]) / top
    # Gridlines near the top are often hidden behind crowded lines: the plot reaches the highest tick, not just the
    # highest visible gridline (a hallucinated extra tick only widens the band).
    yt = min(yt, yb - (ticks[-1] - t0) / step * s)
    if yt < 0:
        return None
    return (lambda y: t0 + (yb - y) / s * step), yt, yb


def colored(im: np.ndarray) -> np.ndarray:
    mx, mn = im.max(2), im.min(2)
    return (mx - mn) > 40


def plot_block(col: np.ndarray, yt: float, yb: float, max_gap: int = 6) -> tuple[int, int] | None:
    band = col[max(0, int(yt) - 6): int(yb) + 3]
    cs = np.flatnonzero(band.sum(0) > 0)
    if not len(cs):
        return None
    x0 = x1 = int(cs[0])
    for x in cs[1:]:
        if x - x1 > max_gap:
            break
        x1 = int(x)
    return x0, x1


def palette(im: np.ndarray, col: np.ndarray, box: tuple, k_max: int, min_dist: float = 32.0) -> list[np.ndarray]:
    x0, x1, yt, yb = box
    sub, m = im[int(yt) - 6:int(yb) + 3, x0:x1 + 1], col[int(yt) - 6:int(yb) + 3, x0:x1 + 1]
    cnt = collections.Counter(map(tuple, sub[m]))
    if not cnt:
        return []
    top = cnt.most_common()
    floor = 0.04 * top[0][1]
    pal: list[np.ndarray] = []
    for c, n in top:
        if n < max(6, floor) or len(pal) >= k_max:
            break
        c = np.array(c, float)
        if all(np.linalg.norm(c - p) > min_dist for p in pal) and not any(_blend(c, p) for p in pal):
            pal.append(c)
    return pal


def blend_dist(px: np.ndarray, pal: np.ndarray, t_max: float = 0.75) -> np.ndarray:
    """Distance of each pixel to each colour's anti-aliasing segment (the colour mixed with up to t_max white)."""
    d = 255.0 - pal  # (k, 3)
    diff = px[:, None, :] - pal[None]  # (n, k, 3)
    t = np.clip((diff * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-9)[None], 0.0, t_max)
    return np.linalg.norm(diff - t[..., None] * d[None], axis=2)


def _blend(c: np.ndarray, p: np.ndarray, tol: float = 14.0) -> bool:
    """c is an anti-aliased mix of colour p with the white background."""
    w = np.full(3, 255.0)
    d = w - p
    t = float(np.dot(c - p, d) / max(np.dot(d, d), 1e-9))
    return 0.1 < t < 0.9 and float(np.linalg.norm(p + t * d - c)) < tol


def trace_chart(im: np.ndarray, ocr: str, base_series: dict) -> tuple[dict | None, str]:
    ticks = tick_values(ocr)
    grid = gridlines(im)
    cal = calibrate(grid, ticks, log_axis="log axis" in ocr.lower())
    if cal is None:
        return None, f"calibration ({len(ticks)} ticks)"
    f, yt, yb = cal
    col = colored(im)
    blk = plot_block(col, yt, yb)
    if blk is None:
        return None, "no plot block"
    x0, x1 = blk
    # v2 (post hoc, after lane TR's test read-out): when the end labels sit right against the line ends, the coloured
    # block runs on into the labels. The gridlines stop at the plot's right edge, so cap the block there.
    mx_, mn_ = im.max(2), im.min(2)
    gray = ((mx_ - mn_) < 14) & (mx_ > 170) & (mx_ < 245)
    ends = [int(np.flatnonzero(gray[y]).max()) for y in grid if gray[y].any()]
    if ends:
        gx1 = int(np.median(ends))
        if x0 + 20 < gx1 < x1:
            x1 = gx1 + 1
    years = year_range(ocr, sorted({y for s in base_series.values() for y in s}))
    if not years or len(years) < 2:
        return None, "years"
    k = max(1, len(base_series))
    pal = palette(im, col, (x0, x1, yt, yb), k_max=k)
    if len(pal) < k:
        return None, f"palette {len(pal)} < {k} series"
    pal_arr = np.stack(pal)
    m = 2.0  # marker radius: the first and last points sit about 2 px inside the block
    xs = np.linspace(x0 + m, x1 - m, len(years))
    traced = [dict() for _ in pal]
    for yr, xc in zip(years, xs):
        xa, xb = int(round(xc)) - 2, int(round(xc)) + 2
        sub = im[int(yt) - 6:int(yb) + 3, xa:xb + 1].reshape(-1, 3).astype(float)
        rr = np.repeat(np.arange(int(yt) - 6, int(yb) + 3), xb - xa + 1)
        dist = blend_dist(sub, pal_arr, t_max=0.5)
        best = dist.argmin(1)
        bd = dist.min(1)
        srt = np.sort(dist, 1)
        ok = (bd < 14) & ((srt[:, 1] - srt[:, 0]) > 8 if len(pal) > 1 else True)
        for i in range(len(pal)):
            sel = ok & (best == i)
            if sel.sum() >= 2:
                traced[i][yr] = f(float(np.median(rr[sel])))
    keep = [i for i, t in enumerate(traced) if len(t) >= max(2, len(years) // 2)]
    if len(keep) < k:
        return None, f"{len(keep)} traceable series < {k}"
    names = list(base_series)
    # Names from the end labels: each label is drawn in its line's colour and the OCR lists the labels top to bottom.
    # The base table's names are right, but its values are often attached to the wrong name (VLM reads swap series),
    # so matching values to the base table is only the fallback.
    order = ocr_label_order(ocr, names)
    lab_y = label_rows(im, [pal[i] for i in keep], x1, yt, yb)
    how = "labels"
    if len(order) == len(keep) and all(v is not None for v in lab_y):
        ranked = [keep[i] for i in np.argsort(lab_y)]
    elif len(order) == len(keep):  # labels not found in colour: OWID stacks the labels in end-value order
        last = [traced[i][max(traced[i])] for i in keep]
        ranked = [keep[i] for i in np.argsort(-np.array(last))]
        how = "end order"
    else:
        ranked = None
    out = {}
    if ranked is not None:
        for nm, i in zip(order, ranked):
            out[nm] = fill(traced[i], years, base_series.get(nm, {}))
    else:
        how = "base match"
        span = max(ticks[-1] - ticks[0], 1e-9)
        cost = np.full((len(keep), len(names)), 1e3)
        for a_, i in enumerate(keep):
            for j, nm in enumerate(names):
                common = [y for y in traced[i] if y in base_series[nm]]
                if common:
                    cost[a_, j] = float(np.mean([abs(traced[i][y] - base_series[nm][y]) for y in common])) / span
        for a_, j in zip(*linear_sum_assignment(cost)):
            if cost[a_, j] < 1e3:
                out[names[j]] = fill(traced[keep[a_]], years, base_series[names[j]])
    for nm in names:  # a series not traced keeps its base values
        out.setdefault(nm, base_series[nm])
    return out, f"traced ({how})"


def fill(t: dict, years: list[int], base: dict) -> dict:
    """Interpolate a hidden point between two traced neighbours, else keep the base value."""
    s = dict(t)
    for y in years:
        if y not in s:
            prev, nxt = [z for z in t if z < y], [z for z in t if z > y]
            if prev and nxt:
                a, b = max(prev), min(nxt)
                s[y] = t[a] + (t[b] - t[a]) * (y - a) / (b - a)
            elif y in base:
                s[y] = base[y]
    return s


def ocr_label_order(ocr: str, names: list[str]) -> list[str]:
    """Base-table names in the order their own OCR lines appear (the end labels, top to bottom)."""
    seen, out = set(), []
    low = {n.lower().strip(): n for n in names}
    for ln in ocr.split("\n"):
        key = ln.lower().strip()
        hit = low.get(key) or next((n for k_, n in low.items() if k_ and (key.startswith(k_) or k_.startswith(key))
                                    and len(key) > 3), None)
        if hit and hit not in seen:
            seen.add(hit)
            out.append(hit)
    return out


def label_rows(im: np.ndarray, pal: list, x1: int, yt: float, yb: float) -> list:
    """Median row of each colour's pixels right of the plot block (its end label), or None."""
    area = im[max(0, int(yt) - 25): int(yb) + 12, x1 + 4:].reshape(-1, 3).astype(float)
    w = im.shape[1] - (x1 + 4)
    rr = np.repeat(np.arange(max(0, int(yt) - 25), int(yb) + 12), w)[: len(area)]
    if not len(area):
        return [None] * len(pal)
    dist = blend_dist(area, np.stack(pal))
    best, bd = dist.argmin(1), dist.min(1)
    srt = np.sort(dist, 1)
    ok = (bd < 14) & ((srt[:, 1] - srt[:, 0]) > 8 if len(pal) > 1 else True)
    out = []
    for i in range(len(pal)):
        sel = ok & (best == i)
        if sel.sum() < 5:
            out.append(None)
            continue
        ys = rr[sel]  # the densest 14-row band: anti-aliased edges of other labels add a few stray pixels
        lo = max(range(int(ys.min()), int(ys.max()) + 1), key=lambda y0: int(((ys >= y0) & (ys < y0 + 14)).sum()))
        band = ys[(ys >= lo) & (ys < lo + 14)]
        out.append(float(np.median(band)) if len(band) >= 5 else None)
    return out


def to_text(title: str, series: dict) -> str:
    names = list(series)
    years = sorted({y for s in series.values() for y in s})
    lines = [f"TITLE | {title}", "Year | " + " | ".join(names)]
    for y in years:
        lines.append(f"{y} | " + " | ".join("" if series[n].get(y) is None else f"{series[n][y]:.2f}" for n in names))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--base", required=True, help="VLM derender run: series names and the fallback values")
    ap.add_argument("--splits", nargs="+", required=True, help="splits whose line charts are traced")
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    dr = DataRoot(a.data_root)
    ds = load_dataset(dr, a.dataset)
    corpus = ds.store.public_corpus()
    ocr = load_ocr(dr, a.ocr, corpus)
    base = load_ocr(dr, a.base, corpus)
    split_of = {json.loads(ln)["chart_id"]: json.loads(ln)["split"]
                for ln in (dr.path(a.dataset) / "provenance" / "charts.jsonl").read_text().splitlines()}
    texts, log = {}, []
    for c in corpus:
        cid = c.chart_id
        text = base[cid]
        why = "split not traced"
        if split_of.get(cid) in a.splits:
            parsed = parse_deplot(base[cid])
            im = np.asarray(Image.open(dr.path(c.image_path)).convert("RGB")).astype(int)
            try:
                series, why = trace_chart(im, ocr[cid], parsed["series"])
            except Exception as e:  # noqa: BLE001 - a tracing failure falls back to the base table
                series, why = None, f"error {type(e).__name__}: {e}"
            if series is not None:
                text = to_text(parsed["title"], series)
        texts[cid] = {"chart_id": cid, "image_sha256": c.image_sha256, "text": text}
        log.append({"chart_id": cid, "split": split_of.get(cid), "status": why})
    out = dr.path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bman = read_json(dr.path(a.base) / "ocr_manifest.json")
    info = {"transcriber": "line_tracer+" + bman.get("transcriber", "?"), "base": a.base, "traced_splits": a.splits}
    key = stable_hash(info, 16)
    write_json(out / "ocr.json", {"info": info, "key": key, "texts": texts})
    write_json(out / "ocr_manifest.json", {**info, "charts": bman["charts"], "key": key, "n": len(texts),
                                           "ocr_sha256": sha256_file(out / "ocr.json"), "derived_from": a.base})
    write_jsonl(out / "trace.jsonl", log)
    st = collections.Counter((r["split"], r["status"].split(" <")[0]) for r in log)
    for k_, v in sorted(st.items(), key=str):
        print(k_, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
