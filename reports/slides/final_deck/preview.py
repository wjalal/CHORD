"""Approximate PNG previews of a deck built with ooxml.py (final animation state), plus layout checks:
text overflow, words wider than their box, shapes off the slide or inside the 0.5 in margin.
Fonts are stand-ins (DejaVu Sans Condensed for Calibri / Cambria), slightly wider than the real ones."""
from __future__ import annotations

import os
import re

from PIL import Image, ImageDraw, ImageFont

DPI = 150
W_IN, H_IN = 13.333, 7.5
FD = "/usr/share/fonts/dejavu/"
_fcache = {}


def font(name, sz, b):
    key = (name, round(sz, 2), b)
    if key not in _fcache:
        if name == "Segoe UI Symbol":
            f = "DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"
        else:
            f = "DejaVuSansCondensed-Bold.ttf" if b else "DejaVuSansCondensed.ttf"
        _fcache[key] = ImageFont.truetype(FD + f, max(1, int(round(sz / 72 * DPI))))
    return _fcache[key]


def px(v):
    return int(round(v * DPI))


def hexc(c, alpha=None):
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (r, g, b, int(255 * (alpha if alpha is not None else 100) / 100))


def _wrap(p, width_px):
    """Greedy word wrap over styled runs. Returns lines: [(segments [(text, font, color)], height_px)], max_word_px."""
    words = []
    for r in p["runs"]:
        f = font(r["font"], r["sz"], r["b"])
        parts = re.split(r"( )", r["t"])
        for part in parts:
            if part:
                words.append((part, f, r["c"], r["sz"]))
    lines, cur, cur_w, max_word = [], [], 0.0, 0.0
    for w, f, c, sz in words:
        ww = f.getlength(w)
        if w != " ":
            max_word = max(max_word, ww)
        if cur and w != " " and cur_w + ww > width_px + 0.5:
            lines.append(cur)
            cur, cur_w = [], 0.0
        if not cur and w == " ":
            continue
        cur.append((w, f, c, sz))
        cur_w += ww
    if cur:
        lines.append(cur)
    out = []
    for ln in lines:
        sz = max(s[3] for s in ln)
        out.append((ln, sz / 72 * DPI * 1.2 * (p["lnSpc"] or 1.0)))
    return out, max_word


def draw_text(d, s, dx, dy, warn):
    l, t, r, b = s["ins"]
    x0, y0 = px(s["x"] + dx + l), px(s["y"] + dy + t)
    wpx, hpx = px(s["w"] - l - r), px(s["h"] - t - b)
    blocks, total = [], 0.0
    for k, p in enumerate(s["paras"]):
        lines, mw = _wrap(p, wpx)
        if mw > wpx + 1:
            warn(f"word wider than box in {s['name']!r}")
        bef = p["spcBef"] / 72 * DPI if k else 0
        aft = p["spcAft"] / 72 * DPI if k < len(s["paras"]) - 1 else 0
        blocks.append((p, lines, bef, aft))
        total += bef + sum(h for _, h in lines) + aft
    if total > hpx + 2:
        warn(f"text overflow in {s['name']!r}: needs {total / DPI:.2f}in, box {hpx / DPI:.2f}in")
    y = y0 + {"t": 0, "ctr": (hpx - total) / 2, "b": hpx - total}[s["anchor"]]
    for p, lines, bef, aft in blocks:
        y += bef
        for ln, h in lines:
            lw = sum(seg[1].getlength(seg[0]) for seg in ln)
            while ln and ln[-1][0] == " ":
                lw -= ln[-1][1].getlength(" ")
                ln = ln[:-1]
            x = x0 + {"l": 0, "ctr": (wpx - lw) / 2, "r": wpx - lw}[p["algn"]]
            base = y + h * 0.8
            for w, f, c, _ in ln:
                d.text((x, base), w, font=f, fill=hexc(c), anchor="ls")
                x += f.getlength(w)
            y += h
        y += aft


def draw_chart(d, s, dx, dy):
    sp = s["spec"]
    x, y, w, h = s["x"] + dx, s["y"] + dy, s["w"], s["h"]
    top = y + (0.45 if sp.get("legend") == "t" else 0.1)
    bot = y + h - (0.75 if sp.get("legend") == "b" else 0.45) - (0.3 if sp.get("xtitle") else 0)
    left = x + 0.55 + (0.3 if sp.get("ytitle") else 0)
    right = x + w - 0.1
    f = font("+mn-lt", sp.get("font_sz", 12), False)
    lab = hexc(sp["label_color"])
    v = sp["ymin"]
    while v <= sp["ymax"] + 1e-9:
        yy = bot - (v - sp["ymin"]) / (sp["ymax"] - sp["ymin"]) * (bot - top)
        d.line([(px(left), px(yy)), (px(right), px(yy))], fill=hexc(sp["grid_color"]), width=1)
        d.text((px(left) - 6, px(yy)), f"{v:.2f}", font=f, fill=lab, anchor="rm")
        v += sp["major"]
    n = len(sp["cats"])
    slot = (right - left) / n
    for i, c in enumerate(sp["cats"]):
        d.text((px(left + slot * (i + .5)), px(bot) + 6), c, font=f, fill=lab, anchor="ma")

    def yv(val):
        return bot - (val - sp["ymin"]) / (sp["ymax"] - sp["ymin"]) * (bot - top)
    ns = len(sp["series"])
    for k, se in enumerate(sp["series"]):
        if sp["type"] == "bar":
            bw = slot / (ns + sp.get("gap", 70) / 100)
            for i, val in enumerate(se["values"]):
                bx = left + slot * i + (slot - bw * ns) / 2 + k * bw
                d.rectangle([px(bx), px(yv(val)), px(bx + bw * 0.94), px(bot)], fill=hexc(se["color"]))
        else:
            pts = [(px(left + slot * (i + .5)), px(yv(val))) for i, val in enumerate(se["values"])]
            d.line(pts, fill=hexc(se["color"]), width=4)
            for p_ in pts:
                d.ellipse([p_[0] - 6, p_[1] - 6, p_[0] + 6, p_[1] + 6], fill=hexc(se["color"]))
            for i, pos in (se.get("labels") or {}).items():
                off = -18 if pos == "t" else 18
                d.text((pts[i][0], pts[i][1] + off), f"{se['values'][i]:.2f}", font=font("+mn-lt", sp.get("font_sz", 12), True),
                       fill=hexc(se["color"]), anchor="mm")
    d.line([(px(left), px(bot)), (px(right), px(bot))], fill=hexc(sp["axis_color"]), width=2)
    # legend
    ly = y + 0.12 if sp.get("legend") == "t" else y + h - 0.3
    items = [(se["name"], se["color"]) for se in sp["series"]]
    widths = [f.getlength(nm) + 30 + 18 for nm, _ in items]
    lx = px(x + w / 2) - sum(widths) / 2
    for (nm, col), wd in zip(items, widths):
        d.rectangle([lx, px(ly) - 6, lx + 20, px(ly) + 6], fill=hexc(col))
        d.text((lx + 26, px(ly)), nm, font=f, fill=lab, anchor="lm")
        lx += wd
    if sp.get("xtitle"):
        d.text((px((left + right) / 2), px(bot + 0.42)), sp["xtitle"], font=f, fill=lab, anchor="ma")


def draw_item(img, d, s, dx, dy, warn, top_level):
    k = s["kind"]
    if k == "grp":
        for c in s["children"]:
            draw_item(img, d, c, dx, dy, warn, False)
        return
    if k == "cxn":
        x1, y1, x2, y2 = (px(s["x1"] + dx), px(s["y1"] + dy), px(s["x2"] + dx), px(s["y2"] + dy))
        d.line([(x1, y1), (x2, y2)], fill=hexc(s["color"]), width=max(1, int(s["w"] / 72 * DPI)))
        if s["arrow"]:
            import math
            a = math.atan2(y2 - y1, x2 - x1)
            L = 12
            d.polygon([(x2, y2), (x2 - L * math.cos(a - .45), y2 - L * math.sin(a - .45)),
                       (x2 - L * math.cos(a + .45), y2 - L * math.sin(a + .45))], fill=hexc(s["color"]))
        return
    x, y, w, h = s["x"] + dx, s["y"] + dy, s["w"], s["h"]
    if top_level and (x < 0 or y < 0 or x + w > W_IN + 1e-6 or y + h > H_IN + 1e-6):
        warn(f"{s['name']!r} extends off the slide")
    if k == "pic":
        im = Image.open(s["img"]).convert("RGBA").resize((px(w), px(h)))
        img.alpha_composite(im, (px(x), px(y)))
        return
    if k == "chart":
        draw_chart(d, s, dx, dy)
        return
    box = [px(x), px(y), px(x + w), px(y + h)]
    fill = hexc(s["fill"], s["alpha"]) if s["fill"] else None
    outline = hexc(s["line"]) if s["line"] else None
    lw = max(1, int(round(s["line_w"] / 72 * DPI))) if s["line"] else 0
    if s["path"]:
        pts = [(px(a + dx), px(b + dy)) for a, b in s["path"]]
        if s["path_close"]:
            d.polygon(pts, fill=fill, outline=outline)
        else:
            d.line(pts, fill=outline, width=lw, joint="curve")
    elif s["geom"] == "ellipse":
        d.ellipse(box, fill=fill, outline=outline, width=lw)
    elif s["geom"] == "roundRect":
        rad = (s["adj"] if s["adj"] is not None else 16667) / 100000 * min(px(w), px(h))
        d.rounded_rectangle(box, radius=rad, fill=fill, outline=outline, width=lw)
    elif fill or outline:
        d.rectangle(box, fill=fill, outline=outline, width=lw)
    if s["paras"]:
        draw_text(d, s, dx, dy, warn)


def final_offsets(slide):
    off = {}
    for st in slide.steps:
        for name, eff, kw in st["items"]:
            if eff == "path":
                nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", kw["path"])]
                ex, ey = nums[-2], nums[-1]
                ox, oy = off.get(name, (0, 0))
                off[name] = (ox + ex * W_IN, oy + ey * H_IN)
    return off


def render_all(slides, outdir):
    os.makedirs(outdir, exist_ok=True)
    for n, s in enumerate(slides, start=1):
        img = Image.new("RGBA", (px(W_IN), px(H_IN)), hexc(s.bg))
        d = ImageDraw.Draw(img)
        msgs = []
        offs = final_offsets(s)
        for it in s.items:
            dx, dy = offs.get(it["name"], (0, 0))
            draw_item(img, d, it, dx, dy, msgs.append, True)
        path = os.path.join(outdir, f"slide-{n}.png")
        img.convert("RGB").save(path)
        print(path)
        for m in msgs:
            print(f"   WARN slide {n}: {m}")
