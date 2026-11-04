"""A second chart renderer with its own conventions, for testing the readers on a style they were not built around.

Ground truth stays exact (it uses the same plans and provenance), but everything our main renderer makes predictable
changes: titles and measure words are reworded ("Labour force participation: women", "all adults"), the title is
left-aligned with a subtitle holding the unit, series are labelled at line ends instead of in a legend, there is no axis
frame and a source note sits below the plot. Relative charts use conventions absent from the main renderer and from OWID:
"% change from <year>" with signed ticks, or "<year> = 1.00" (chosen per chart by a stable hash; provenance keeps the
index rows, of which these are linear rescalings). A bar chart is a horizontal bar chart of the last year only, so its
provenance keeps that year alone. Matplotlib draws it; the point is the conventions, not the library.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from chord.data.units import get_unit
from chord.hashing import stable_hash

_TOPIC = {"labor_force_participation": "Labour force participation", "life_expectancy": "Life expectancy at birth",
          "unemployment": "Jobless rate"}
_GROUP = {"female": "women", "male": "men", "total": "all adults"}
_INK, _MUTED, _GRID = "#222222", "#6b6b6b", "#dddddd"
_COLOURS = ["#b5382a", "#2a6f97", "#6a994e", "#8d5a97"]


def house_title(measure_id: str) -> str:
    group, _, topic = measure_id.partition("_")
    return f"{_TOPIC.get(topic, topic.replace('_', ' ').capitalize())}: {_GROUP.get(group, group)}"


@dataclass
class HouseSpec:
    """Stands in for :class:`~chord.data.renderer.RenderSpec` in provenance (``render_specs/*.json``)."""

    key: str
    relative_style: str | None = None
    title: str | None = None  # public visible_title: left empty, the title is read from the pixels (OCR)
    theme: str = "house"
    caption: str | None = None
    attempt: int = 0
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"renderer": "house", "theme": self.theme, "key": self.key, "relative_style": self.relative_style,
                "params": self.params}


def draw(rows: pd.DataFrame, chart_type: str, y_scale: str, key: str) -> tuple[bytes, dict, pd.DataFrame]:
    """-> (png, spec fields, the rows actually displayed)."""
    measure = rows["measure_id"].iloc[0]
    y0, y1 = int(rows["year"].min()), int(rows["year"].max())
    relative = (rows["normalization"] == "index_base_year").any()
    style = None
    values = rows["value"].astype(float)
    unit = get_unit(rows["unit"].iloc[0]).label
    subtitle = f"{unit}, {y0} to {y1}"
    fmt = None
    if relative:
        base = int(rows["normalization_base"].iloc[0])
        style = "change" if int(stable_hash(["house_relative", key], 8), 16) % 2 == 0 else "ratio"
        if style == "change":
            values, subtitle = values - 100.0, f"% change from {base}"
            fmt = FuncFormatter(lambda v, _: f"{v:+.0f}%")
        else:
            values, subtitle = values / 100.0, f"{base} = 1.00"
    shown = rows
    plot = rows.assign(_v=values)
    fig = Figure(figsize=(8.6, 5.4), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.08, 0.13, 0.72, 0.68])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    labels = plot.drop_duplicates("entity_id").sort_values("entity_label")[["entity_id", "entity_label"]].values.tolist()
    if chart_type == "grouped_bar":
        shown = rows[rows["year"] == y1]
        last = plot[plot["year"] == y1]
        subtitle = f"{unit}, {y1}"
        vals = [float(last[last["entity_id"] == e]["_v"].iloc[0]) for e, _ in labels]
        ys = list(range(len(labels)))
        ax.barh(ys, vals, color=_COLOURS[0], height=0.55)
        ax.set_yticks(ys, [lab for _, lab in labels], color=_INK)
        ax.xaxis.grid(True, color=_GRID)
        ax.tick_params(axis="y", length=0)
        for y, v in zip(ys, vals):
            ax.text(v, y, f" {v:.1f}", va="center", color=_INK, fontsize=10)
    else:
        for k, (ent, lab) in enumerate(labels):
            s = plot[plot["entity_id"] == ent].sort_values("year")
            colour = _COLOURS[k % len(_COLOURS)]
            ax.plot(s["year"], s["_v"], color=colour, linewidth=2.2)
            ax.annotate(lab, (s["year"].iloc[-1], s["_v"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=colour, fontsize=10, annotation_clip=False)
        ax.yaxis.grid(True, color=_GRID)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks(sorted(int(y) for y in plot["year"].unique()))
        if y_scale == "log":
            ax.set_yscale("log")
            subtitle += " (logarithmic scale)"
        if fmt is not None:
            ax.yaxis.set_major_formatter(fmt)
    ax.set_axisbelow(True)
    fig.text(0.08, 0.93, house_title(measure), fontsize=15, fontweight="bold", color=_INK)
    fig.text(0.08, 0.875, subtitle, fontsize=11, color=_MUTED)
    fig.text(0.08, 0.03, "Source: World Bank.", fontsize=9, color=_MUTED)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", metadata={"Software": None}, facecolor="white")
    return buf.getvalue(), {"relative_style": style, "params": {"chart_type": chart_type, "y_scale": y_scale}}, shown


class HouseRenderer:
    """``plan -> (png, spec, displayed rows)`` for plans of ``prefix`` lineages, else ``None``."""

    def __init__(self, prefix: str):
        self.prefix = prefix

    def __call__(self, plan) -> tuple[bytes, HouseSpec, pd.DataFrame] | None:
        if not plan.lineage_group.startswith(self.prefix):
            return None
        png, fields, shown = draw(plan.rows, plan.chart_type, plan.y_scale, plan.key)
        return png, HouseSpec(key=plan.key, **fields), shown.reset_index(drop=True)
