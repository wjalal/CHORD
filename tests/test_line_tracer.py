"""scripts/line_tracer.py: tick parsing, gridline calibration and tracing a synthetic two-series line chart."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import line_tracer as lt  # noqa: E402

OCR = "Share of things 2011 to 2015\nSubtitle text\n0%\n20%\n40%\n60%\nAlpha\nBeta\n2011\n2013\n2015\n100%\n80%"


def _chart() -> tuple[np.ndarray, dict]:
    """800 x 600 white chart, gridlines every 80 px from y = 500 (0%) to 100 (100%), two lines, end labels."""
    im = np.full((600, 800, 3), 255, int)
    for k in range(6):
        y = 500 - 80 * k
        im[y, 60:700:2] = 221  # dashed light-gray gridline
    im[500, 60:700] = 204  # solid baseline
    true = {"Alpha": {2011: 90.0, 2012: 85.0, 2013: 80.0, 2014: 82.0, 2015: 84.0},
            "Beta": {2011: 30.0, 2012: 35.0, 2013: 42.5, 2014: 40.0, 2015: 50.0}}
    cols = {"Alpha": (44, 132, 101), "Beta": (177, 53, 7)}
    xs = np.linspace(60, 699, 5)
    for name, s in true.items():
        ys = [500 - v * 4.0 for v in s.values()]
        for x in range(60, 700):
            y = np.interp(x, xs, ys)
            im[int(round(y)) - 1:int(round(y)) + 1, x] = cols[name]
        ly = int(round(ys[-1]))
        im[ly - 5:ly + 5, 712:760:2] = cols[name]  # the end label, in the line's colour
    return im, true


def test_tick_values_skip_years_and_parse_signs():
    assert lt.tick_values(OCR) == [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]
    assert lt.tick_values("+15%\n0%\n-15%\n−30%\n2016") == [-30.0, -15.0, 0.0, 15.0]


def test_calibrate_tolerates_hidden_gridline_and_text_rows():
    rows = [40, 60, 100, 180, 260, 420, 500, 545]  # 340 hidden behind a line; 40 / 60 / 545 are text rows
    f, yt, yb = lt.calibrate(rows, [0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    assert yb == 500 and abs(yt - 100) < 1e-6
    assert abs(f(300) - 50.0) < 1e-6


def test_blend_detects_antialiased_mix_only():
    p = np.array([0.0, 41.0, 91.0])
    assert lt._blend(p + 0.4 * (255 - p), p)
    assert not lt._blend(np.array([76.0, 106.0, 156.0]), np.array([177.0, 53.0, 7.0]))


def test_trace_synthetic_chart_names_and_values():
    im, true = _chart()
    base = {"Alpha": {y: v - 9 for y, v in true["Beta"].items()},  # a VLM table with the values swapped between names
            "Beta": {y: v + 9 for y, v in true["Alpha"].items()}}
    out, why = lt.trace_chart(im, OCR, base)
    assert why.startswith("traced"), why
    for name, s in true.items():
        for y, v in s.items():
            assert abs(out[name][y] - v) < 1.0, (name, y, out[name][y], v)
