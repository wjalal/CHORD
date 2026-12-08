"""Build the 5-minute CHORD final presentation (8 slides, click-driven animations, speaker notes with [Click] cues).

    python reports/slides/final_deck/build_deck.py [--out reports/slides/CHORD_final_5min.pptx] [--preview DIR]

Each slide opens with its title showing; every right arrow / space / click reveals the next build.
Every number is taken from interim_report/main.tex, NEXT_NODE_PLAN.md and IMPLEMENTATION_STATUS.md (Round 11).
Stdlib only for the .pptx; --preview needs Pillow.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ooxml import (P, R, T, Slide, chart, group, line, pic_fit, shape, text, write_pptx)  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FIG = os.path.join(REPO, "interim_report", "figures")

# ---------------------------------------------------------------- palette
INK = "1B1E33"          # text on light
MUTED = "5B6078"        # secondary text on light
BG_DARK = "131528"      # dark slides
CARD_DARK = "1E2140"
LINE_DARK = "33386A"
SOFT = "C3C8E0"         # secondary text on dark
PANEL = "F3F4F8"        # card tint on light
LINE_LIGHT = "DFE2EC"
TEAL = "1FA990"         # composable / cascade / valid
TEAL_SOFT = "E3F5F0"
BLUE = "3C7DD9"         # learned compatibility
AMBER = "F0A030"        # extraction / accent on dark
AMBER_INK = "A35F00"    # accent on light (contrast)
PURPLE = "8A5CD1"       # LLM / VLM
CORAL = "E2553F"        # invalid / relevance failure
GRAY = "AEB3C2"         # relevance only
SLATE = "8A8FA8"        # oracle / neutral marks

HEAD = "+mj-lt"         # Cambria (theme heading font)
BODY = "+mn-lt"         # Calibri (theme body font)
SYM = "Segoe UI Symbol"

THEME = dict(name="CHORD", major="Cambria", minor="Calibri", colors=dict(
    dk1=INK, lt1="FFFFFF", dk2=BG_DARK, lt2=PANEL, accent1=TEAL, accent2=BLUE, accent3=AMBER,
    accent4=PURPLE, accent5=CORAL, accent6=GRAY, hlink=BLUE, folHlink=PURPLE))


def kicker(s, label, dark=False):
    s.add(text("kicker", 0.6, 0.42, 8.0, 0.3, T(label, 12, AMBER if dark else AMBER_INK, b=True, spc=250)))


def title(s, t, dark=False):
    s.add(text("title", 0.6, 0.72, 12.1, 0.72, T(t, 32, "FFFFFF" if dark else INK, b=True, font=HEAD), anchor="t"))


def badge(name, x, y, d, fill, label, sz=14, color="FFFFFF", font=BODY):
    return shape(name, x, y, d, d, geom="ellipse", fill=fill,
                 paras=T(label, sz, color, b=True, algn="ctr", font=font), anchor="ctr")


# ================================================================ 1. title
def slide_title():
    s = Slide(bg=BG_DARK)
    s.add(text("t_kicker", 0.8, 1.45, 6.2, 0.32, T("CSE 576  ·  FINAL PROJECT  ·  DECEMBER 2026", 12, AMBER, b=True, spc=250)))
    s.add(text("t_title", 0.8, 1.85, 6.2, 1.25, T("CHORD", 72, "FFFFFF", b=True, font=HEAD, spc=300), anchor="t"))
    s.add(text("t_sub", 0.8, 3.15, 6.2, 0.6, T("Finding charts that work together", 28, "FFFFFF")))
    s.add(text("t_desc", 0.8, 3.85, 5.8, 0.75,
               T("Composable multi-chart retrieval: return the small set of charts that, together, answer a question.",
                 16, SOFT, lnSpc=1.05)))
    s.add(text("t_team", 0.8, 5.25, 6.2, 0.7,
               T("Sachin Deb  ·  Wasif Jalal\nS M Nayeemul Islam  ·  Mohammad Dalwai", 15, "FFFFFF")))
    s.add(text("t_repo", 0.8, 6.1, 6.2, 0.35, T("github.com/wjalal/CHORD", 13, SOFT)))

    def tile(name, x, y, kind, hot=False, heights=(0.45, 0.7, 0.55, 0.9), pts=(0.75, 0.55, 0.62, 0.3, 0.2)):
        w, h = 1.6, 1.15
        col = TEAL if hot else "4D5384"
        kids = [shape(f"{name}_card", x, y, w, h, geom="roundRect", adj=9000, fill=CARD_DARK,
                      line=TEAL if hot else LINE_DARK, line_w=2 if hot else 1),
                shape(f"{name}_ttl", x + 0.16, y + 0.14, 0.62, 0.07, geom="roundRect", adj=50000,
                      fill="5A608F" if not hot else "8FD9C9")]
        px0, py0, pw, ph = x + 0.18, y + 0.32, w - 0.36, h - 0.48
        if kind == "bars":
            bw = pw / (len(heights) * 1.6)
            for k, hh in enumerate(heights):
                bx = px0 + k * bw * 1.6 + bw * 0.3
                kids.append(shape(f"{name}_b{k}", bx, py0 + ph * (1 - hh), bw, ph * hh, fill=col))
        else:
            n = len(pts)
            P_ = [(px0 + pw * k / (n - 1), py0 + ph * v) for k, v in enumerate(pts)]
            kids.append(shape(f"{name}_ln", px0, py0, pw, ph, line=col, line_w=2.25, path=P_))
        kids.append(shape(f"{name}_ax", px0, py0 + ph, pw, 0.012, fill="6A70A0"))
        return group(name, kids)

    s.add(tile("d1", 7.55, 0.9, "bars"), tile("d2", 9.75, 0.75, "line", pts=(0.2, 0.5, 0.35, 0.7, 0.8)),
          tile("A", 11.2, 1.3, "line", hot=True), tile("d3", 7.35, 5.3, "line", pts=(0.8, 0.6, 0.7, 0.4, 0.45)),
          tile("B", 9.5, 5.75, "bars", hot=True, heights=(0.6, 0.85, 0.4, 0.7)),
          tile("d4", 11.3, 4.95, "bars", heights=(0.8, 0.5, 0.3, 0.6)))
    # final positions after the motion paths: A -> (8.4, 3.05), B -> (10.3, 3.05)
    s.add(shape("setframe", 8.22, 2.87, 3.86, 1.51, geom="roundRect", adj=12000, line=TEAL, line_w=2, dash="dash"))
    s.add(text("setlabel", 8.22, 4.47, 3.86, 0.36,
               [P([R("✓ ", 15, TEAL, b=True, font=SYM), R("a composable set", 15, TEAL, b=True)], algn="ctr")]))

    W, H = 13.333, 7.5
    s.go(["d1", "d2", "A", "d3", "B", "d4"], "zoom", dur=450, stagger=110)
    s.go("A", "path", dur=1500, path=f"M 0 0 L {(8.4 - 11.2) / W:.4f} {(3.05 - 1.3) / H:.4f} E")
    s.also("B", "path", dur=1500, path=f"M 0 0 L {(10.3 - 9.5) / W:.4f} {(3.05 - 5.75) / H:.4f} E")
    s.then("setframe", "zoom", dur=500)
    s.also("setlabel", "float", dur=500, offset=200)
    s.notes = """
Hi everyone, we are the CHORD team.

[Click] Reports and dashboards hold thousands of charts, and many questions cannot be answered from any single one.

[Click] So we ask: can a system find a small set of charts that actually combine to answer a question? We call this composable multi-chart retrieval.
"""
    return s


# ================================================================ 2. problem
def slide_problem():
    s = Slide()
    kicker(s, "01  ·  THE PROBLEM")
    title(s, "Some questions need two or three charts at once")

    s.add(group("q", [
        shape("q_card", 0.6, 1.6, 12.1, 0.82, geom="roundRect", adj=14000, fill=PANEL),
        badge("q_badge", 0.82, 1.78, 0.46, INK, "Q", 16, font=HEAD),
        text("q_text", 1.5, 1.6, 8.9, 0.82,
             T("Which was greater in Costa Rica in 2020: the female or the male unemployment rate?", 18, INK),
             anchor="ctr"),
        text("q_gold", 10.4, 1.6, 2.1, 0.82,
             [P([R("gold answer  ", 13, MUTED), R("female", 15, INK, b=True)], algn="r")], anchor="ctr"),
    ]))

    def panel(prefix, x, ok):
        color = TEAL if ok else CORAL
        return group(f"{prefix}_head", [
            shape(f"{prefix}_bg", x, 2.62, 5.9, 3.25, geom="roundRect", adj=5000, fill="FAFBFD", line=LINE_LIGHT),
            badge(f"{prefix}_badge", x + 0.22, 2.78, 0.42, color, "✓" if ok else "✗", 16, font=SYM),
            text(f"{prefix}_title", x + 0.78, 2.78, 5.0, 0.42,
                 T("Compatibility-aware set" if ok else "Relevance top-2", 18, INK, b=True), anchor="ctr"),
        ])

    def card(name, x, img, label_runs, descr):
        return group(name, [
            shape(f"{name}_frame", x, 3.35, 2.6, 1.92, geom="roundRect", adj=5000, fill="FFFFFF", line=LINE_LIGHT,
                  shadow=True),
            pic_fit(f"{name}_img", img, x + 0.08, 3.43, 2.44, 1.76, descr=descr),
            text(f"{name}_lbl", x, 5.33, 2.6, 0.4, [P(label_runs, algn="ctr")], anchor="t"),
        ])

    f_bar = os.path.join(FIG, "twin_chart_type.png")
    s.add(panel("L", 0.6, ok=False), panel("Rt", 6.8, ok=True))
    s.add(card("l1", 0.85, f_bar, [R("female · bar chart", 14, INK)], "Female unemployment rate, Costa Rica, bar chart"))
    s.add(card("l2", 3.65, os.path.join(FIG, "twin_time_slice.png"),
               [R("male · ", 14, INK), R("ends in 2018", 14, CORAL, b=True)],
               "Male unemployment rate, Costa Rica, series ending in 2018"))
    s.add(card("r1", 7.05, f_bar, [R("female · bar chart", 14, INK)], "Female unemployment rate, Costa Rica, bar chart"))
    s.add(card("r2", 9.85, os.path.join(FIG, "twin_unit_convert.png"),
               [R("male · ", 14, INK), R("as a fraction", 14, TEAL, b=True)],
               "Male unemployment rate, Costa Rica, shown as a fraction (lookalike twin)"))
    s.add(shape("tag_bad", 4.95, 3.2, 1.45, 0.32, geom="roundRect", adj=50000, fill=CORAL,
                paras=T("no 2020 value", 12, "FFFFFF", b=True, algn="ctr"), anchor="ctr"))
    s.add(shape("tag_ok", 10.85, 3.2, 1.75, 0.32, geom="roundRect", adj=50000, fill=TEAL,
                paras=T("13% → 0.13: joins", 12, "FFFFFF", b=True, algn="ctr"), anchor="ctr"))

    chips = [("Relevant", "each chart is on topic", False), ("Composable · our target", "entities, years, units line up", True),
             ("Answerable", "a reader gets the right number", False)]
    for k, (h, b, hot) in enumerate(chips):
        x = 0.6 + k * 4.2
        s.add(shape(f"chip{k}", x, 6.08, 3.7, 0.8, geom="roundRect", adj=18000, fill=TEAL_SOFT if hot else PANEL,
                    line=TEAL if hot else None, line_w=1.5,
                    paras=[P(R(h, 15, TEAL if hot else INK, b=True)), P(R(b, 14, MUTED))], anchor="ctr",
                    ins=(0.22, 0.04, 0.15, 0.04)))
    s.add(line("chipar0", 4.36, 6.48, 4.74, 6.48, GRAY, 2), line("chipar1", 8.56, 6.48, 8.94, 6.48, GRAY, 2))

    s.go("q", "float", dur=600)
    s.go("L_head", "fade", dur=400)
    s.then(["l1", "l2"], "fly", dur=650, stagger=200, dir="left")
    s.then("tag_bad", "zoom", dur=400)
    s.go("Rt_head", "fade", dur=400)
    s.then(["r1", "r2"], "fly", dur=650, stagger=200, dir="right")
    s.then("tag_ok", "zoom", dur=400)
    s.go(["chip0", "chipar0", "chip1", "chipar1", "chip2"], "wipe", dur=450, stagger=220, dir="left")
    s.notes = """
Here is a real question from our test set. [Click] Which was greater in Costa Rica in 2020: female or male unemployment? You need one chart per series.

[Click] A standard retriever scores each chart alone and keeps the top two. Both are on topic, but the male chart stops in 2018, so the pair cannot answer.

[Click] The valid set on the right even uses a lookalike, the male series as a fraction, which still joins. So avoiding lookalikes is not the fix; the set must be checked against the question.

[Click] A set must be relevant, composable and answerable. CHORD targets composability.
"""
    return s


# ================================================================ 3. motivation
def slide_motivation():
    s = Slide()
    kicker(s, "02  ·  WHY IT MATTERS")
    title(s, "Lookalike charts break relevance-only retrieval")
    s.add(text("c_lbl", 0.6, 1.58, 7.0, 0.36,
               [P([R("Strict success as lookalike twins are added", 15, INK, b=True),
                   R("   WDI test, 66 questions", 13, MUTED)])]))
    spec = dict(type="line", cats=["0%", "25%", "50%", "100%"], ymin=0, ymax=1, major=0.25,
                xtitle="Share of charts that have lookalike twins", ytitle="Strict success",
                label_color=MUTED, grid_color="E6E8EF", axis_color="C9CCD6", font_sz=12, legend="b",
                series=[dict(name="Oracle (best possible)", values=[0.848, 1.0, 1.0, 1.0], color=SLATE, dash="dash", width=2),
                        dict(name="Learned compatibility", values=[0.833, 0.970, 0.970, 0.924], color=BLUE,
                             labels={3: "b"}),
                        dict(name="Relevance top-2", values=[0.803, 0.606, 0.303, 0.288], color=CORAL,
                             labels={0: "b", 3: "b"})])
    s.add(chart("c_chart", 0.6, 1.98, 7.0, 3.42, spec))

    def stat(name, y, big, color, label):
        return group(name, [
            shape(f"{name}_bg", 7.95, y, 4.75, 1.72, geom="roundRect", adj=8000, fill=PANEL),
            text(f"{name}_big", 8.2, y + 0.16, 4.3, 0.7, T(big, 38, color, b=True, font=HEAD), anchor="ctr"),
            text(f"{name}_lbl", 8.2, y + 0.9, 4.3, 0.72, T(label, 14, MUTED, lnSpc=0.95)),
        ])
    s.add(stat("st1", 1.62, "0.80 → 0.29", CORAL,
               "Relevance top-2 success once lookalike twins exist. Learned compatibility stays near the oracle."))
    s.add(stat("st2", 3.62, "≤ 0.105", CORAL,
               "Composable Recall of relevance-only selection on every track, while a valid set is in the pool 94–100% of the time."))

    gaps = [("Multi-chart QA", "MultiChartQA, ChartQAPro: the model is handed the gold charts"),
            ("Chart & page retrieval", "ColPali, CRBench: every chart is scored on its own"),
            ("Join-aware table retrieval", "Needs text schemas; a chart's schema lives in its pixels")]
    for k, (h, b) in enumerate(gaps):
        x = 0.6 + k * 4.1
        s.add(group(f"gap{k}", [
            shape(f"gap{k}_bg", x, 5.7, 3.9, 1.2, geom="roundRect", adj=10000, fill="FFFFFF", line=LINE_LIGHT),
            badge(f"gap{k}_b", x + 0.2, 5.88, 0.36, GRAY, "×", 15, font=SYM),
            text(f"gap{k}_t", x + 0.7, 5.84, 3.05, 1.0,
                 [P(R(h, 15, INK, b=True), spcAft=2), P(R(b, 14, MUTED), lnSpc=0.95)]),
        ]))
    s.add(text("gap_lbl", 0.6, 5.42, 6, 0.28, T("WHAT PRIOR WORK MISSES", 11, MUTED, b=True, spc=200)))

    s.go(["c_lbl", "c_chart"], "wipe", dur=1300, dir="left")
    s.then("st1", "zoom", dur=500, delay=150)
    s.go("st2", "zoom", dur=500)
    s.go("gap_lbl", "fade", dur=300)
    s.then(["gap0", "gap1", "gap2"], "float", dur=550, stagger=200)
    s.notes = """
Why does this matter? Report collections are full of lookalikes: log axes, indexes, other units, shorter time ranges.

[Click] When we add such twins, relevance-only selection falls from 0.80 to 0.29, while a learned compatibility model stays near the oracle.

[Click] And retrieval is not the problem: a valid set is in the candidate pool 94 to 100 percent of the time, yet relevance picks one at most about 10 percent of the time.

[Click] Prior work misses this: multi-chart QA is handed the gold charts, chart retrievers score charts one at a time, and join-aware table retrieval needs text schemas that charts do not have.
"""
    return s


# ================================================================ 4. benchmark
def slide_benchmark():
    s = Slide()
    kicker(s, "03  ·  THE BENCHMARK")
    title(s, "ChartLake-Lite: real data, planted lookalikes")

    steps = ["Real WDI / OWID table rows", "Split by lineage group", "Render the original chart",
             "7 single-facet twins", "Program-first question", "Oracle labels each set"]
    for k, st in enumerate(steps):
        x = 0.6 + k * 2.05
        s.add(shape(f"pp{k}", x, 1.62, 1.85, 0.58, geom="roundRect", adj=20000, fill=INK if k in (3, 5) else PANEL,
                    paras=T(st, 12.5, "FFFFFF" if k in (3, 5) else INK, b=True, algn="ctr", lnSpc=0.9), anchor="ctr",
                    ins=(0.08, 0.02, 0.08, 0.02)))
        if k < 5:
            s.add(line(f"ppa{k}", x + 1.88, 1.91, x + 2.02, 1.91, GRAY, 1.75))

    twins = [("twin_female_original", "Original", "female", True), ("twin_log_display", "Log axis", "female", True),
             ("twin_measure_swap", "Measure swap", "total rate", False), ("twin_unit_convert", "Unit change", "male", True),
             ("twin_index_normalize", "Indexed", "male, as index", False), ("twin_time_slice", "Time slice", "ends 2018", False),
             ("twin_entity_drop", "Entity drop", "no Costa Rica", False), ("twin_chart_type", "Chart type", "female", True)]
    for k, (img, name, sub, ok) in enumerate(twins):
        x = 0.6 + (k % 4) * 3.083
        y = 2.4 + (k // 4) * 1.55
        s.add(group(f"tw{k}", [
            shape(f"tw{k}_bg", x, y, 2.85, 1.42, geom="roundRect", adj=6000, fill="FFFFFF", line=LINE_LIGHT, shadow=True),
            pic_fit(f"tw{k}_img", os.path.join(FIG, img + ".png"), x + 0.08, y + 0.08, 1.62, 1.26,
                    descr=f"{name} twin of the Costa Rica unemployment chart ({sub})"),
            badge(f"tw{k}_b", x + 1.83, y + 0.14, 0.36, TEAL if ok else CORAL, "✓" if ok else "✗", 13, font=SYM),
            text(f"tw{k}_t", x + 1.8, y + 0.58, 1.0, 0.8,
                 [P(R(name, 13, INK, b=True), lnSpc=0.9), P(R(sub, 11, MUTED), lnSpc=0.9)]),
        ]))
    s.add(text("tw_cap", 0.6, 5.5, 12.1, 0.3,
               [P([R("One lineage group.  ", 12, INK, b=True),
                   R("✓ / ✗ = valid for the Costa Rica question. Validity is per question: the indexed twin "
                     "would be valid for a growth question.", 12, MUTED)])]))

    s.add(text("tr_lbl", 0.6, 6.0, 1.55, 0.7, T("4 STRESS\nTRACKS", 12, AMBER_INK, b=True, spc=200), anchor="ctr"))
    tracks = [("Reworded questions", "same programs, new words"), ("OWID's own images", "real published charts"),
              ("Unseen renderer", "a second house style"), ("Dense charts", "8 series per chart")]
    for k, (h, b) in enumerate(tracks):
        x = 2.25 + k * 2.63
        s.add(shape(f"tr{k}", x, 5.95, 2.45, 0.8, geom="roundRect", adj=16000, fill=PANEL,
                    paras=[P(R(h, 14, INK, b=True)), P(R(b, 12, MUTED))], anchor="ctr", ins=(0.18, 0.03, 0.1, 0.03)))

    names = [f"pp{k}" for k in range(6)]
    arrows = [f"ppa{k}" for k in range(5)]
    seq = [n for pair in zip(names, arrows + [None]) for n in pair if n]
    s.go(seq, "wipe", dur=350, stagger=160, dir="left")
    s.go([f"tw{k}" for k in range(4)], "float", dur=550, stagger=180)
    s.go([f"tw{k}" for k in range(4, 8)], "float", dur=550, stagger=180)
    s.then("tw_cap", "fade", dur=500)
    s.go(["tr_lbl", "tr0", "tr1", "tr2", "tr3"], "fly", dur=550, stagger=150, dir="bottom")
    s.notes = """
To study this we built ChartLake-Lite.

[Click] We take real World Bank and Our World in Data tables, split them by lineage so related charts never cross splits, render each chart and plant single-facet twins. Questions are written program-first, so an oracle can label any set by executing it.

[Click] Here is one lineage group: the original, a log axis, a measure swap and a unit change.

[Click] Then an indexed version, a time slice, an entity drop and a chart-type change. Validity is per question.

[Click] Four stress tracks remove easy assumptions: reworded questions, OWID's own chart images, an unseen renderer and dense charts.
"""
    return s


# ================================================================ 5. architecture
def slide_arch():
    s = Slide(bg=BG_DARK)
    kicker(s, "04  ·  ARCHITECTURE", dark=True)
    title(s, "CHORD: retrieve a pool, then pick a set that joins", dark=True)

    xs = [(0.6, 1.95), (2.825, 1.95), (5.05, 1.9), (7.225, 3.25), (10.75, 1.95)]
    top, h = 1.95, 3.05
    s.add(text("lane_off", 0.6, 1.5, 4.175, 0.3, T("OFFLINE  ·  once per chart", 12, SOFT, b=True, algn="ctr", spc=150)))
    s.add(text("lane_on", 5.05, 1.5, 7.65, 0.3, T("ONLINE  ·  per question", 12, SOFT, b=True, algn="ctr", spc=150)))
    s.add(shape("lane_sep", 4.9125, 1.5, 0.01, 3.55, line="4A5080", line_w=1.25, dash="dash"))

    stages = [("S1", "ChartLake-Lite", ["WDI + OWID tables", "7 kinds of twins", "Program per question",
                                         "Oracle-checked sets"], "8C93B8"),
              ("S2", "Chart features", ["OCR · Qwen2.5-VL 3B", "Image · SigLIP2", "Visual · ColQwen2",
                                         "Tables · LoRA 7B"], PURPLE),
              ("S3", "Candidate pool", ["BM25 over OCR text", "+ ColQwen2 ranks", "Rank fusion (RRF)",
                                         "→ top-k candidates"], GRAY)]
    for k, (tag, head, items, col) in enumerate(stages):
        x, w = xs[k]
        s.add(group(f"s{k + 1}", [
            shape(f"s{k + 1}_bg", x, top, w, h, geom="roundRect", adj=6000, fill=CARD_DARK, line=col, line_w=1.5),
            badge(f"s{k + 1}_badge", x + 0.18, top + 0.18, 0.5, col, tag, 13),
            text(f"s{k + 1}_head", x + 0.18, top + 0.8, w - 0.24, 0.4, T(head, 15, "FFFFFF", b=True)),
            text(f"s{k + 1}_body", x + 0.18, top + 1.3, w - 0.28, 1.65,
                 [P(R(it, 12, SOFT), spcAft=6) for it in items]),
        ]))

    x4, w4 = xs[3]
    s.add(group("s4", [
        shape("s4_bg", x4, top, w4, h, geom="roundRect", adj=5000, fill=CARD_DARK, line=TEAL, line_w=2),
        badge("s4_badge", x4 + 0.18, top + 0.18, 0.5, TEAL, "S4", 13),
        text("s4_head", x4 + 0.8, top + 0.18, w4 - 0.95, 0.5,
             [P(R("Composable set", 16, "FFFFFF", b=True)), P(R("a 3-stage cascade", 12, SOFT))], anchor="ctr"),
    ]))
    bx, bw, bh = x4 + 0.5, 1.95, 0.5
    by = [top + 0.85, top + 1.6, top + 2.35]
    inner = [("1  Rule join", "tables + OCR", AMBER), ("2  VLM-schema join", "32B reads the axes", AMBER),
             ("3  Learned model", "pair / set scorer", BLUE)]
    for k, (hd, sub, col) in enumerate(inner):
        s.add(shape(f"c{k}", bx, by[k], bw, bh, geom="roundRect", adj=12000, fill="262A52", line=col, line_w=1.5,
                    paras=[P(R(hd, 12, "FFFFFF", b=True)), P(R(sub, 10.5, SOFT))], anchor="ctr",
                    ins=(0.1, 0.02, 0.05, 0.02)))
    for k in range(2):
        s.add(line(f"ab{k}", bx + 0.35, by[k] + bh + 0.02, bx + 0.35, by[k + 1] - 0.02, "8C93B8", 1.25))
        s.add(text(f"abl{k}", bx + 0.45, by[k] + bh + 0.03, 1.0, 0.2, T("abstain", 10, SOFT, i=True)))
    ox, oy, od = x4 + w4 - 0.6, by[1] + bh / 2 - 0.2, 0.4
    s.add(badge("c_out", ox, oy, od, TEAL, "set", 10.5))
    for k in range(3):
        s.add(line(f"o{k}", bx + bw + 0.02, by[k] + bh / 2, ox - 0.02, oy + od / 2, TEAL, 1.25))
    tok_d = 0.26
    s.add(badge("tok", x4 + 0.14, by[0] + bh / 2 - tok_d / 2, tok_d, AMBER, "q", 10, color=BG_DARK))

    x5, w5 = xs[4]
    s.add(group("s5", [
        shape("s5_bg", x5, top, w5, h, geom="roundRect", adj=6000, fill=CARD_DARK, line=AMBER, line_w=1.5),
        badge("s5_badge", x5 + 0.18, top + 0.18, 0.5, AMBER, "S5", 13, color=BG_DARK),
        text("s5_head", x5 + 0.18, top + 0.8, w5 - 0.24, 0.4, T("Answer reader", 15, "FFFFFF", b=True)),
        text("s5_body", x5 + 0.18, top + 1.3, w5 - 0.28, 1.65,
             [P(R(it, 12, SOFT), spcAft=6) for it in
              ["Parse the operation", "Derender to tables", "Join rows by role", "Execute → answer"]]),
    ]))
    mid = top + h / 2
    for k in range(4):
        x_end = xs[k][0] + xs[k][1]
        s.add(line(f"ar{k}", x_end + 0.04, mid, xs[k + 1][0] - 0.04, mid, "8C93B8", 2))

    s.add(group("s6", [
        shape("s6_bg", 0.6, 5.3, 12.1, 0.95, geom="roundRect", adj=12000, fill=CARD_DARK, line=LINE_DARK),
        badge("s6_badge", 0.8, 5.525, 0.5, "5A608F", "S6", 13),
        text("s6_text", 1.5, 5.3, 11.0, 0.95,
             [P([R("Evaluation by execution.  ", 14, "FFFFFF", b=True),
                 R("An oracle runs each question's program on the rows the chosen charts display: strict success, "
                   "pool ceiling, Composable Recall@k and answer accuracy. Seeds 42 / 43 / 44, bootstrap CIs.", 14, SOFT)])],
             anchor="ctr"),
    ]))
    s.add(text("arch_foot", 0.6, 6.45, 12.1, 0.4,
               T("Models train on our rendered charts only. No stage ever sees the tables, render specs or provenance "
                 "of the charts it scores.", 12, SOFT, i=True)))

    s.go(["lane_off", "lane_sep"], "fade", dur=400)
    s.then("s1", "float", dur=500)
    s.then("ar0", "wipe", dur=300, dir="left")
    s.then("s2", "float", dur=500)
    s.go("lane_on", "fade", dur=400)
    s.then("ar1", "wipe", dur=300, dir="left")
    s.then("s3", "float", dur=500)
    s.go("ar2", "wipe", dur=300, dir="left")
    s.then("s4", "float", dur=500)
    s.then(["c0", "ab0", "abl0", "c1", "ab1", "abl1", "c2"], "float", dur=400, stagger=140)
    s.go("tok", "zoom", dur=350)
    dy = (by[2] - by[0]) / 7.5
    s.then("tok", "path", dur=1800, path=f"M 0 0 L 0 {dy / 2:.4f} L 0 {dy:.4f} E")
    s.then(["o0", "o1", "o2"], "wipe", dur=350, stagger=80, dir="left")
    s.also("c_out", "zoom", dur=400, offset=250)
    s.go("ar3", "wipe", dur=300, dir="left")
    s.then("s5", "float", dur=500)
    s.go("s6", "wipe", dur=700, dir="left")
    s.then("arch_foot", "fade", dur=500)
    s.notes = """
Here is the system.

[Click] Offline, once per chart, we extract and cache features: OCR, SigLIP and ColQwen2 embeddings, and LoRA-tuned table reads.

[Click] Online, BM25 over the OCR text is fused with ColQwen2 rankings into a candidate pool.

[Click] The core is a three-stage cascade.

[Click] A question first goes to a rule join over the extracted tables. If it abstains, a 32B vision-language model reads each chart's schema from the pixels. If that abstains too, our learned pair or set model picks the set.

[Click] A reader then derenders the chosen charts, joins rows by role and executes the program.

[Click] Everything is scored by execution over three seeds, and no model ever sees the hidden tables.
"""
    return s


# ================================================================ 6. results
def slide_results():
    s = Slide()
    kicker(s, "05  ·  RESULTS")
    title(s, "The cascade reaches the retrieval ceiling")
    s.add(text("r_lbl", 0.6, 1.58, 7.7, 0.36,
               [P([R("Strict success on six test sets", 15, INK, b=True), R("   keyword pools, mean of 3 seeds", 13, MUTED)])]))
    spec = dict(type="bar", cats=["Clean pairs", "OWID bridge", "Reworded", "OWID images", "New renderer", "Dense charts"],
                ymin=0, ymax=1, major=0.25, label_color=MUTED, grid_color="E6E8EF", axis_color="C9CCD6", font_sz=12,
                legend="t", gap=60, overlap=-6,
                series=[dict(name="Relevance top-k", values=[0.248, 0.458, 0.175, 0.280, 0.110, 0.455], color=GRAY),
                        dict(name="LLM reranker 32B", values=[0.927, 0.649, 0.549, 0.600, 0.710, 0.624], color=PURPLE),
                        dict(name="Learned alone (zero-shot)", values=[0.903, 0.857, 0.524, 0.352, 0.067, 0.161], color=BLUE),
                        dict(name="CHORD cascade", values=[1.000, 0.931, 0.733, 0.986, 0.642, 0.963], color=TEAL)])
    s.add(chart("r_chart", 0.6, 1.98, 7.7, 4.4, spec))
    s.add(text("r_foot", 0.6, 6.42, 7.7, 0.5,
               T("Bridges mix 2- and 3-chart questions. Keyword pools cap the reworded and new-renderer sets (ceilings "
                 "0.73 / 0.80); fusing ColQwen2 into the pool lifts the cascade to 0.96–1.00 on every set shown.", 11, MUTED)))

    stats = [("10 of 12", TEAL, "test sets where the cascade hits the pool ceiling, with no labels from the test publisher"),
             ("0.71 vs 0.21", BLUE, "3-chart questions solved: learned set model vs. the 32B LLM reranker"),
             ("2.5 ms vs 10–19 s", AMBER_INK, "per question: learned compatibility model vs. the 32B LLM reranker"),
             ("0.36 → 0.70+", BLUE, "zero-shot learned sets on OWID's own images after training on two renderers")]
    for k, (big, col, lbl) in enumerate(stats):
        y = 1.6 + k * 1.33
        s.add(group(f"k{k}", [
            shape(f"k{k}_bg", 8.6, y, 4.1, 1.18, geom="roundRect", adj=9000, fill=PANEL),
            text(f"k{k}_big", 8.82, y + 0.1, 3.7, 0.5, T(big, 26, col, b=True, font=HEAD), anchor="ctr"),
            text(f"k{k}_lbl", 8.82, y + 0.6, 3.75, 0.55, T(lbl, 13, MUTED, lnSpc=0.92)),
        ]))

    s.go(["r_lbl", "r_chart"], "wipe", dur=1300, dir="bottom")
    s.also("r_foot", "fade", dur=500, offset=900)
    for k in range(4):
        s.go(f"k{k}", "fly", dur=600, dir="right")
    s.notes = """
[Click] Here is strict success on six test sets. Relevance alone, in gray, never passes 0.46. The 32B LLM reranker, purple, is strong on pairs but weak on three-chart bridges. The learned model alone, blue, transfers unevenly to new renderers. The cascade, teal, is best on every set.

[Click] With visual retrieval fused in, it reaches the pool ceiling on 10 of 12 test sets, with no labels from the test publisher.

[Click] Learned set models solve three-chart questions the LLM rarely does: 0.71 versus 0.21.

[Click] And they take 2.5 milliseconds per question, against 10 to 19 seconds.

[Click] Training on two renderers, with no OWID labels, lifts learned sets on OWID's real images from 0.36 to 0.70 and above.
"""
    return s


# ================================================================ 7. answers / reading
def slide_reading():
    s = Slide()
    kicker(s, "06  ·  ANSWERS")
    title(s, "Answers are limited by reading, not selection")
    s.add(text("a_lbl", 0.6, 1.58, 7.7, 0.36,
               [P([R("What moved answer accuracy", 15, INK, b=True), R("   from the dot to the arrow tip", 13, MUTED)])]))

    def X(v):
        return 4.2 + (v - 0.40) * 9.5
    for k, v in enumerate([0.4, 0.5, 0.6, 0.7, 0.8]):
        s.add(shape(f"g{k}", X(v) - 0.005, 2.0, 0.01, 4.0, fill="E6E8EF"))
        s.add(text(f"gl{k}", X(v) - 0.3, 6.05, 0.6, 0.28, T(f"{v:.1f}", 12, MUTED, algn="ctr")))
    s.add(text("ax_t", X(0.4), 6.35, X(0.8) - X(0.4), 0.3, T("answer accuracy", 12, MUTED, algn="ctr")))

    rows = [("Derender, then execute", "vs. direct VLM answer · gold charts", 0.477, 0.701, TEAL),
            ("7B VLM table reader", "vs. DePlot tables · gold charts", 0.617, 0.718, TEAL),
            ("32B instead of 7B reader", "4.5× larger · gold charts", 0.718, 0.665, CORAL),
            ("LoRA reader, our charts", "cascade answers · v1 bridge", 0.613, 0.727, TEAL),
            ("Pixel line tracer (ours)", "dense charts · pre-registered", 0.551, 0.733, TEAL)]
    for k, (h, sub, a, b, col) in enumerate(rows):
        yc = 2.4 + k * 0.8
        s.add(text(f"rl{k}", 0.6, yc - 0.36, 3.45, 0.72, [P(R(h, 14, INK, b=True)), P(R(sub, 12, MUTED))], anchor="ctr"))
        s.add(shape(f"rd{k}", X(a) - 0.1, yc - 0.1, 0.2, 0.2, geom="ellipse", fill=SLATE))
        up = b > a
        s.add(line(f"ra{k}", X(a) + (0.11 if up else -0.11), yc, X(b), yc, col, 3))
        vx = X(b) + 0.08 if up else X(b) - 0.68
        s.add(text(f"rv{k}", vx, yc - 0.16, 0.6, 0.32, T(f"{b:.2f}", 13, col, b=True, algn="l" if up else "r"),
                   anchor="ctr"))

    s.add(group("rp_head", [
        shape("rp_bg", 8.65, 1.58, 4.05, 4.77, geom="roundRect", adj=6000, fill=PANEL),
        text("rp_h", 8.9, 1.75, 3.6, 0.4, T("Selection is not the bottleneck", 16, INK, b=True)),
        text("rp_s", 8.9, 2.13, 3.6, 0.3, T("answer accuracy · v2 bridge · 7B reader", 12, MUTED)),
    ]))
    bars = [("Learned set", 0.599, BLUE), ("Oracle set", 0.623, SLATE), ("Gold charts", 0.728, AMBER)]
    for k, (lbl, v, col) in enumerate(bars):
        y = 2.65 + k * 0.55
        w = v / 0.8 * 1.85
        s.add(text(f"bl{k}", 8.9, y, 1.15, 0.36, T(lbl, 13, INK), anchor="ctr"))
        s.add(shape(f"bb{k}", 10.08, y + 0.04, w, 0.28, geom="roundRect", adj=25000, fill=col))
        s.add(text(f"bv{k}", 10.08 + w + 0.08, y, 0.55, 0.36, T(f"{v:.2f}", 13, INK, b=True), anchor="ctr"))
    s.add(text("rp_f", 8.9, 4.4, 3.6, 1.85,
               [P([R("49%", 14, INK, b=True), R(" of charts have every cell read within 5% (grouped bars 31%, "
                                                  "single lines 83%).", 14, MUTED)], spcAft=8),
                P([R("+0.019", 14, INK, b=True), R(" is all a selector that knew true readability would add.", 14, MUTED)])]))

    s.go(["rl0", "rd0"], "fade", dur=350)
    for k in range(3):
        if k:
            s.then([f"rl{k}", f"rd{k}"], "fade", dur=350)
        s.then(f"ra{k}", "wipe", dur=650, dir="left" if rows[k][3] > rows[k][2] else "right")
        s.then(f"rv{k}", "fade", dur=300)
    s.go(["rl3", "rd3"], "fade", dur=350)
    for k in (3, 4):
        if k == 4:
            s.then([f"rl{k}", f"rd{k}"], "fade", dur=350)
        s.then(f"ra{k}", "wipe", dur=650, dir="left")
        s.then(f"rv{k}", "fade", dur=300)
    s.go("rp_head", "fade", dur=400)
    s.then(["bl0", "bl1", "bl2"], "fade", dur=300)
    s.then(["bb0", "bb1", "bb2"], "wipe", dur=700, stagger=150, dir="left")
    s.then(["bv0", "bv1", "bv2"], "fade", dur=300)
    s.go("rp_f", "float", dur=550)
    s.notes = """
Once selection works, answers are limited by reading.

[Click] Derendering to tables and executing beats asking a vision-language model directly by 22 points. A 7B table reader beats DePlot, but a 4.5-times larger 32B reader was worse.

[Click] Training data helped instead: a LoRA reader trained on our charts added 11 points, and our pixel line tracer lifted dense-chart answers from 0.55 to 0.73, meeting a bar fixed before the run.

[Click] Selection is near optimal: learned-set answers are within 0.03 of the oracle set but 0.13 below gold charts.

[Click] Only about half of charts have every cell read within 5 percent.
"""
    return s


# ================================================================ 8. summary
def slide_summary():
    s = Slide(bg=BG_DARK)
    kicker(s, "07  ·  SUMMARY", dark=True)
    title(s, "What we learned", dark=True)
    cards = [("1", TEAL, "Relevance ≠ composability",
              "With lookalike twins, top-2 relevance drops from 0.80 to 0.29, even when a valid set is in the pool."),
             ("2", BLUE, "Complementary signals",
              "Extraction first, learned fallback: at the ceiling on 10 of 12 sets. Learned models win 3-chart "
              "questions and run in 2.5 ms, vs 10–19 s for a 32B LLM."),
             ("3", AMBER, "Reading is the bottleneck",
              "Better training data beat a bigger reader: LoRA tables +5–13 pts; the pixel tracer lifts dense charts "
              "from 0.55 to 0.73."),
             ("4", CORAL, "Negatives, reported",
              "Reward training (GRPO) and encoder fine-tuning hurt. Zero-shot transfer was renderer-specific; "
              "mixed-renderer training lifts it from 0.36 to 0.70+.")]
    for k, (num, col, head, body) in enumerate(cards):
        x = 0.6 + (k % 2) * 6.15
        y = 1.65 + (k // 2) * 2.2
        s.add(group(f"m{k}", [
            shape(f"m{k}_bg", x, y, 5.95, 2.0, geom="roundRect", adj=7000, fill=CARD_DARK, line=LINE_DARK),
            badge(f"m{k}_b", x + 0.25, y + 0.25, 0.55, col, num, 18, color=BG_DARK if col == AMBER else "FFFFFF",
                  font=HEAD),
            text(f"m{k}_h", x + 0.98, y + 0.22, 4.8, 0.6, T(head, 19, "FFFFFF", b=True), anchor="ctr"),
            text(f"m{k}_t", x + 0.98, y + 0.85, 4.8, 1.1, T(body, 14, SOFT, lnSpc=0.98)),
        ]))
    s.add(text("sum_foot", 0.6, 6.25, 8.3, 0.6,
               T("ChartLake-Lite  ·  16 test sets  ·  4 stress tracks  ·  1,000+ logged runs\ngithub.com/wjalal/CHORD",
                 13, SOFT)))
    s.add(text("thanks", 8.9, 6.2, 3.8, 0.65,
               [P([R("Thank you", 24, AMBER, b=True, font=HEAD), R("  ·  questions?", 16, SOFT)], algn="r")],
               anchor="ctr"))

    for k in range(4):
        s.go(f"m{k}", "zoom", dur=500)
    s.then(["sum_foot", "thanks"], "float", dur=600, stagger=200, delay=300)
    s.notes = """
To sum up.

[Click] Relevance is not composability.

[Click] Extraction and learned compatibility are complementary: extract first, fall back to the learned model.

[Click] The remaining bottleneck is reading charts, not selecting them.

[Click] And we report negatives: reward training and encoder fine-tuning hurt, and zero-shot transfer needed renderer-diverse training. Thank you; we are happy to take questions.
"""
    return s


def build():
    return [slide_title(), slide_problem(), slide_motivation(), slide_benchmark(), slide_arch(), slide_results(),
            slide_reading(), slide_summary()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "reports", "slides", "CHORD_final_5min.pptx"))
    ap.add_argument("--preview", default=None, help="directory for PNG previews (needs Pillow)")
    a = ap.parse_args()
    slides = build()
    info = write_pptx(a.out, slides, THEME, title="CHORD: Finding Charts That Work Together", author="CHORD team")
    words = [len(s.notes.replace("[Click]", "").split()) for s in slides]
    print(f"wrote {a.out}")
    for k, ((clicks, ms), w, s) in enumerate(zip(info, words, slides), start=1):
        cues = s.notes.count("[Click]")
        flag = "" if cues == clicks else f"   <-- MISMATCH: {cues} [Click] cues in notes"
        print(f"  slide {k}: {clicks} clicks, {ms / 1000:.1f}s of animation, notes {w} words "
              f"(~{w / 2.5:.0f}s at 150 wpm){flag}")
    print(f"  total notes {sum(words)} words (~{sum(words) / 2.5 / 60:.1f} min at 150 wpm), "
          f"{sum(c for c, _ in info)} clicks")
    if a.preview:
        from preview import render_all
        render_all(slides, a.preview)


if __name__ == "__main__":
    main()
