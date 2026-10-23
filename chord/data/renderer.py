"""Deterministic Matplotlib renderer with style randomization and legibility rejection sampling.

Uses the object-oriented Agg API (no pyplot global state). Same rows + same seed + same pinned
environment -> byte-identical PNG (PNG ``Software`` metadata is suppressed). Only fonts bundled
with Matplotlib (DejaVu family) are used, so output does not depend on system fonts.

Captions are *accompanying text* (like an HTML figcaption), stored in the public record and not
drawn into the pixels. Titles, when present, are drawn and also stored as ``visible_title``.
"""

from __future__ import annotations

import io
import textwrap
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

from chord import RENDER_VERSION
from chord.data.units import get_measure, get_unit
from chord.seed import rng

THEMES: dict[str, dict] = {
    "plain": {"axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
              "axes.edgecolor": "#333333", "text.color": "#111111", "axes.labelcolor": "#111111",
              "xtick.color": "#222222", "ytick.color": "#222222"},
    "grid": {"axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": True,
             "grid.color": "#d0d0d0", "grid.linewidth": 0.8, "axes.edgecolor": "#444444",
             "text.color": "#111111", "axes.labelcolor": "#111111", "xtick.color": "#222222",
             "ytick.color": "#222222"},
    "dark": {"axes.facecolor": "#262626", "figure.facecolor": "#1e1e1e", "axes.grid": True,
             "grid.color": "#444444", "axes.edgecolor": "#bbbbbb", "text.color": "#f0f0f0",
             "axes.labelcolor": "#f0f0f0", "xtick.color": "#e0e0e0", "ytick.color": "#e0e0e0",
             "legend.facecolor": "#262626", "legend.edgecolor": "#888888"},
    "soft": {"axes.facecolor": "#f7f3ea", "figure.facecolor": "#fbf8f1", "axes.grid": True,
             "grid.color": "#e2dccd", "axes.edgecolor": "#8a8070", "text.color": "#2b2620",
             "axes.labelcolor": "#2b2620", "xtick.color": "#3b352d", "ytick.color": "#3b352d"},
    "mono": {"axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": True,
             "grid.color": "#e5e5e5", "grid.linestyle": "--", "axes.edgecolor": "#222222",
             "text.color": "#000000", "axes.labelcolor": "#000000", "xtick.color": "#000000",
             "ytick.color": "#000000"},
}
PALETTES = {
    "tab10": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],
    "okabe_ito": ["#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7"],
    "muted": ["#4878D0", "#EE854A", "#6ACC64", "#D65F5F", "#956CB4", "#8C613C"],
    "bright_on_dark": ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462"],
    "gray": ["#111111", "#555555", "#999999", "#333333", "#777777", "#bbbbbb"],
}
THEME_PALETTES = {"dark": ["bright_on_dark"], "mono": ["gray"]}
FONTS = ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono"]
LEGEND_LOCS = ["upper left", "upper right", "lower left", "lower right", "center left", "best",
               "outside lower center"]
LINESTYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v"]


class RenderError(RuntimeError):
    pass


@dataclass
class RenderSpec:
    chart_type: str
    y_scale: str
    width_px: int
    height_px: int
    dpi: int
    theme: str
    palette: list
    font_family: str
    font_size: int
    title_size: int
    line_width: float
    linestyles: list
    markers: list
    legend_loc: str
    legend_order: list          # entity_ids in legend/color order
    show_title: bool
    title: str | None
    ylabel: str
    xlabel: str | None
    caption: str | None
    year_format: str            # "full" | "short"
    rotate_xticks: int
    y_nbins: int
    seed: int
    attempt: int
    render_version: str = RENDER_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def unit_text(rows: pd.DataFrame) -> str:
    if (rows["normalization"] == "index_base_year").any():
        return f"index, {int(rows['normalization_base'].iloc[0])} = 100"
    return get_unit(rows["unit"].iloc[0]).label


def describe(rows: pd.DataFrame) -> dict:
    measure = get_measure(rows["measure_id"].iloc[0])
    y0, y1 = int(rows["year"].min()), int(rows["year"].max())
    labels = rows.drop_duplicates("entity_id").sort_values("entity_id")["entity_label"].tolist()
    ut = unit_text(rows)
    return {
        "title": f"{measure.label}, {y0}–{y1}",
        "ylabel": f"{measure.label} ({ut})",
        "caption": f"{measure.label} by country ({ut}), {y0}–{y1}. "
                   f"Countries shown: {', '.join(labels)}.",
    }


def sample_spec(rows: pd.DataFrame, seed: int, chart_type: str, y_scale: str,
                themes: list[str], attempt: int = 0, width_choices=(800, 896, 960, 1024)) -> RenderSpec:
    r = rng(seed, "render_spec", attempt)
    width = int(r.choice(width_choices))
    aspect = float(r.choice([0.56, 0.62, 0.68, 0.75]))
    theme = str(r.choice(sorted(themes)))
    palette = PALETTES[str(r.choice(THEME_PALETTES.get(theme, ["tab10", "okabe_ito", "muted"])))]
    entities = sorted(rows["entity_id"].unique())
    order = [entities[i] for i in r.permutation(len(entities))]
    n = len(order)
    if theme == "mono" or r.random() < 0.3:
        styles = [LINESTYLES[i % len(LINESTYLES)] for i in r.permutation(len(LINESTYLES))][:n]
        styles = (styles * n)[:n]
    else:
        styles = ["-"] * n
    perm = [MARKERS[i] for i in r.permutation(len(MARKERS))]
    markers = [perm[k % len(perm)] for k in range(n)] if r.random() < 0.5 else [None] * n
    font_size = int(r.choice([10, 11, 12, 13]))
    text = describe(rows)
    show_title = bool(r.random() < 0.75)
    return RenderSpec(
        chart_type=chart_type, y_scale=y_scale, width_px=width, height_px=int(round(width * aspect)),
        dpi=100, theme=theme, palette=palette, font_family=str(r.choice(FONTS)),
        font_size=font_size, title_size=font_size + int(r.integers(1, 4)),
        line_width=float(r.choice([1.5, 2.0, 2.5])), linestyles=styles, markers=markers,
        legend_loc=str(r.choice(LEGEND_LOCS)), legend_order=order, show_title=show_title,
        title=text["title"] if show_title else None,
        ylabel=textwrap.fill(text["ylabel"], width=int(r.choice([30, 36, 44]))),
        xlabel="Year" if r.random() < 0.6 else None,
        caption=text["caption"] if r.random() < 0.5 else None,
        year_format=str(r.choice(["full", "full", "short"])),
        rotate_xticks=int(r.choice([0, 0, 30, 45])), y_nbins=int(r.choice([4, 5, 6, 7])),
        seed=int(seed), attempt=int(attempt),
    )


def _value_formatter(rows: pd.DataFrame):
    unit = rows["unit"].iloc[0]
    normalized = (rows["normalization"] != "none").any()

    def fmt(v, _pos=None):
        if unit in ("usd", "usd_per_person") and not normalized:
            a = abs(v)
            if a >= 1e9:
                return f"{v / 1e9:.3g}B"
            if a >= 1e6:
                return f"{v / 1e6:.3g}M"
            return f"{v:,.0f}"
        s = f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"
        return s + "%" if unit == "percent" and not normalized else s

    return FuncFormatter(fmt)


def _text_boxes(fig, ax, renderer):
    texts = [ax.title, ax.xaxis.label, ax.yaxis.label]
    lo, hi = ax.get_xlim()
    xt = [t.label1 for t in ax.xaxis.get_major_ticks() if lo <= t.get_loc() <= hi]
    lo, hi = ax.get_ylim()
    yt = [t.label1 for t in ax.yaxis.get_major_ticks() if min(lo, hi) <= t.get_loc() <= max(lo, hi)]
    legends = [lg for lg in [ax.get_legend()] + list(fig.legends) if lg is not None]
    leg_texts = [t for lg in legends for t in lg.get_texts()]
    boxes = {}
    for group, items in (("misc", texts), ("xtick", xt), ("ytick", yt), ("legend", leg_texts)):
        boxes[group] = [t.get_window_extent(renderer) for t in items
                        if t.get_visible() and t.get_text().strip()]
    return boxes


def check_legibility(fig, ax, min_font_pt: float = 8.0) -> list[str]:
    canvas = fig.canvas
    canvas.draw()
    renderer = canvas.get_renderer()
    w, h = fig.bbox.width, fig.bbox.height
    problems = []
    boxes = _text_boxes(fig, ax, renderer)
    for group, bbs in boxes.items():
        for bb in bbs:
            if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > w + 0.5 or bb.y1 > h + 0.5:
                problems.append(f"{group}_text_cut_off")
    if len(boxes["ytick"]) < 2:
        problems.append("too_few_y_ticks")
    xs = sorted(boxes["xtick"], key=lambda b: b.x0)
    for a, b in zip(xs, xs[1:]):
        if a.x1 > b.x0 + 1 and a.y1 > b.y0 and b.y1 > a.y0:
            problems.append("xtick_overlap")
            break
    ys = sorted(boxes["ytick"], key=lambda b: b.y0)
    for a, b in zip(ys, ys[1:]):
        if a.y1 > b.y0 + 1 and a.x1 > b.x0 and b.x1 > a.x0:
            problems.append("ytick_overlap")
            break
    for t in [ax.yaxis.label, ax.title] + list(ax.get_xticklabels()):
        if t.get_text().strip() and t.get_fontsize() < min_font_pt:
            problems.append("font_too_small")
            break
    return sorted(set(problems))


def _draw(rows: pd.DataFrame, spec: RenderSpec):
    fig = Figure(figsize=(spec.width_px / spec.dpi, spec.height_px / spec.dpi), dpi=spec.dpi,
                 layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    years = sorted(int(y) for y in rows["year"].unique())
    labels = rows.drop_duplicates("entity_id").set_index("entity_id")["entity_label"].to_dict()
    handles = []
    n = len(spec.legend_order)
    if spec.chart_type == "line":
        for k, ent in enumerate(spec.legend_order):
            s = rows[rows["entity_id"] == ent].sort_values("year")
            (line,) = ax.plot(s["year"].to_numpy(), s["value"].to_numpy(),
                              color=spec.palette[k % len(spec.palette)],
                              linestyle=spec.linestyles[k], marker=spec.markers[k],
                              linewidth=spec.line_width, label=labels[ent])
            handles.append(line)
        ax.set_xticks(years)
        ax.set_xlim(years[0] - 0.3, years[-1] + 0.3)
    elif spec.chart_type == "grouped_bar":
        width = 0.8 / n
        x = np.arange(len(years))
        for k, ent in enumerate(spec.legend_order):
            s = rows[rows["entity_id"] == ent].set_index("year")["value"]
            vals = np.array([s.get(y, np.nan) for y in years], dtype=float)
            bars = ax.bar(x - 0.4 + width * (k + 0.5), vals, width=width * 0.95,
                          color=spec.palette[k % len(spec.palette)], label=labels[ent])
            handles.append(bars)
        ax.set_xticks(x)
        ax.set_xlim(-0.6, len(years) - 0.4)
    else:
        raise RenderError(f"unknown chart_type {spec.chart_type}")

    tick_years = years
    fmt = (lambda y: f"'{y % 100:02d}") if spec.year_format == "short" else str
    ax.set_xticklabels([fmt(y) for y in tick_years], rotation=spec.rotate_xticks,
                       ha="right" if spec.rotate_xticks else "center")

    values = rows["value"].to_numpy(dtype=float)
    vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))
    if spec.y_scale == "log":
        if vmin <= 0:
            raise RenderError("log display needs positive values")
        if spec.chart_type != "line":
            raise RenderError("log display is only supported for line charts")
        ax.set_yscale("log")
        lo, hi = vmin / 1.03, vmax * 1.03
        ticks = [t for t in MaxNLocator(nbins=spec.y_nbins).tick_values(lo, hi) if lo <= t <= hi and t > 0]
        if len(ticks) < 2:
            ticks = [vmin, vmax]
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=spec.y_nbins))
        if spec.chart_type == "grouped_bar" and vmin >= 0:
            ax.set_ylim(0, vmax * 1.08)
    ax.yaxis.set_major_formatter(_value_formatter(rows))

    if spec.title:
        ax.set_title(spec.title, fontsize=spec.title_size)
    ax.set_ylabel(spec.ylabel)
    if spec.xlabel:
        ax.set_xlabel(spec.xlabel)
    if spec.legend_loc.startswith("outside"):
        fig.legend(handles=handles, loc=spec.legend_loc, ncol=n, frameon=False)
    else:
        ax.legend(handles=handles, loc=spec.legend_loc)
    return fig, ax


def render_png(rows: pd.DataFrame, spec: RenderSpec) -> tuple[bytes, list[str]]:
    """Render one chart. Returns (png_bytes, legibility_problems)."""
    rc = dict(THEMES[spec.theme])
    rc.update({"font.family": spec.font_family, "font.size": spec.font_size,
               "svg.hashsalt": "chord", "path.simplify": False})
    with rc_context(rc):
        fig, ax = _draw(rows, spec)
        problems = check_legibility(fig, ax)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=spec.dpi, metadata={"Software": None},
                    facecolor=fig.get_facecolor())
    return buf.getvalue(), problems


def render_with_rejection(rows: pd.DataFrame, seed: int, chart_type: str, y_scale: str,
                          themes: list[str], max_attempts: int = 8) -> tuple[bytes, RenderSpec, list]:
    """Resample styles deterministically until no legibility problem remains."""
    rejected = []
    for attempt in range(max_attempts):
        spec = sample_spec(rows, seed, chart_type, y_scale, themes, attempt)
        png, problems = render_png(rows, spec)
        if not problems:
            return png, spec, rejected
        rejected.append({"attempt": attempt, "problems": problems})
    raise RenderError(f"no legible style after {max_attempts} attempts: {rejected}")


def contact_sheet(images: list[bytes], captions: list[str], thumb_width: int = 300,
                  cols: int = 5) -> bytes:
    """A sample visualization sheet for QC."""
    from PIL import Image, ImageDraw

    thumbs = []
    for data in images:
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im = im.resize((thumb_width, int(im.height * thumb_width / im.width)))
        thumbs.append(im)
    if not thumbs:
        raise ValueError("no images")
    cell_h = max(t.height for t in thumbs) + 18
    rows_n = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_width, rows_n * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (t, cap) in enumerate(zip(thumbs, captions)):
        x, y = (k % cols) * thumb_width, (k // cols) * cell_h
        sheet.paste(t, (x, y))
        draw.text((x + 4, y + t.height + 2), cap[:48], fill="black")
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()
