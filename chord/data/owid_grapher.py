"""Track T4a: real-renderer charts from Our World in Data's grapher, with exact ground truth.

Each chart image is OWID's own export of a single-series grapher chart, parameterised by URL to show
exactly the rows of a :class:`~chord.data.twins.ChartPlan`. Rows come from the same chart's CSV, so the
provenance table is what the image plots and the oracle stays exact. The images carry OWID's real conventions:
a subtitle, source and note lines, labels at line ends instead of a legend box, and a logo.

Twin families map to URL parameters:

* time_slice and entity_drop / entity_split: ``time=Y0..Y1`` and ``country=A~B~C``;
* log_display: ``yScale=log``;
* index_normalize: ``stackMode=relative``. OWID plots the change since the first year shown (title "Change in
  ..."), which is the index series minus 100; provenance keeps the index rows (base year = first year);
* chart_type_variant: ``tab=discrete-bar``, a bar chart of the *last* year only, so its provenance table keeps
  that year alone;
* measure_swap: the total chart of the same family, where OWID has one.

unit_convert has no grapher counterpart and is not used. Line charts in the selected window are drawn from the
CSV points; only country groups with every year present are used, so no gap-filled value is plotted.

Fetching is polite (one request per second, retried, cached with SHA-256 sidecars); builds after the first are
offline. OWID data are CC BY 4.0 unless a chart says otherwise.
"""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from chord.data.fixture import FamilyTemplate, SourceFamily
from chord.data.normalize import NORMALIZED_COLUMNS, coerce, countries_only, validate_normalized
from chord.data.sources import SourceUnavailable, fetch
from chord.data.units import get_measure, get_unit
from chord.data.worldbank import country_groups
from chord.hashing import sha256_file, stable_hash
from chord.io import read_json, write_json

GRAPHER = "https://ourworldindata.org/grapher"
QUERY = "v=1&csvType=full&useColumnShortNames=false"
PREFIX = "owidg_"
# Grapher CSVs also carry region aggregates under non-ISO codes (OWID_*, WB_LAC, UN_AFR, UNSDG_SSA, ...); only
# ISO 3166 alpha-3 codes are countries. (OWID_KOS, Kosovo, is dropped with them.)
_ISO3 = re.compile(r"[A-Z]{3}")
# family -> measure_id -> slug; "a" is the female measure, "b" the male one, "total" optional
FAMILIES = {
    "labor_force": {"topic": "labor force participation rate", "unit": "percent",
                    "a": ("female_labor_force_participation", "female-labor-force-participation-rates"),
                    "b": ("male_labor_force_participation", "male-labor-participation-rate"),
                    "total": ("total_labor_force_participation", "labor-force-participation-rate")},
    "informal_employment": {"topic": "share of workers in informal employment", "unit": "percent",
                            "a": ("female_informal_employment", "share-in-informal-employment-female"),
                            "b": ("male_informal_employment", "share-in-informal-employment-male")},
    "smoking": {"topic": "share of adults who smoke or use tobacco", "unit": "percent",
                "a": ("female_smoking", "share-of-women-who-are-smoking"),
                "b": ("male_smoking", "share-of-men-who-are-smoking")},
    "survival_65": {"topic": "share of a cohort surviving to age 65", "unit": "percent",
                    "a": ("female_survival_65", "women-survival-to-age-65"),
                    "b": ("male_survival_65", "men-survival-to-age-65")},
    "retirement": {"topic": "average effective age of retirement", "unit": "year",
                   "a": ("female_retirement_age", "average-effective-retirement-women"),
                   "b": ("male_retirement_age", "average-effective-retirement-men")},
}


class GrapherError(ValueError):
    pass


def _slugs() -> dict[str, str]:
    """measure_id -> slug for every chart of every family."""
    return {m: s for f in FAMILIES.values() for k in ("a", "b", "total") if k in f for m, s in [f[k]]}


def _template(name: str) -> FamilyTemplate:
    f = FAMILIES[name]
    b = [{"mutation": "time_slice", "drop_last": 2}, {"mutation": "entity_drop"}, {"mutation": "index_normalize"}]
    if "total" in f:
        b.append({"mutation": "measure_swap", "to_measure": f["total"][0]})
    return FamilyTemplate(f"owidg_{name}", f["topic"], f["a"][0], f["unit"], f["b"][0], f["unit"],
                          aux_measures=((f["total"][0], f["unit"]),) if "total" in f else (),
                          twin_plan={"b": b, "a": [{"mutation": "log_display"},
                                                   {"mutation": "chart_type_variant"}]})


TEMPLATES = {name: _template(name) for name in FAMILIES}


def _check_csv(data: bytes) -> None:
    if data[:200].decode("utf-8", "replace").lstrip().startswith("{"):
        raise ValueError("OWID returned an error instead of CSV")
    pd.read_csv(io.BytesIO(data), nrows=5)


def fetch_grapher_snapshot(raw_dir: str | Path, snapshot: str, offline: bool = False) -> dict:
    """CSV, metadata and grapher config of every slug in :data:`FAMILIES`, pinned by SHA-256."""
    root = Path(raw_dir) / snapshot
    if (root / "snapshot.json").exists():
        return verify_grapher_snapshot(root)
    for slug in sorted(set(_slugs().values())):
        fetch(f"{GRAPHER}/{slug}.csv?{QUERY}", root / f"{slug}.csv", validate=_check_csv, offline=offline)
        fetch(f"{GRAPHER}/{slug}.metadata.json", root / f"{slug}.metadata.json", validate=lambda d: json.loads(d),
              offline=offline)
        try:  # the grapher config only records the chart title; some charts don't serve it (HTTP 404)
            fetch(f"{GRAPHER}/{slug}.config.json", root / f"{slug}.config.json", validate=lambda d: json.loads(d),
                  offline=offline)
        except SourceUnavailable:
            pass
    files = {p.name: sha256_file(p) for p in sorted(root.iterdir())
             if p.suffix in (".csv", ".json") and not p.name.endswith(".meta.json")}
    citations = {}
    for slug in sorted(set(_slugs().values())):
        meta = json.loads((root / f"{slug}.metadata.json").read_text())
        citations[slug] = {k: v.get("citationShort") or v.get("citationLong") for k, v in meta.get("columns", {}).items()}
    record = {"snapshot": snapshot, "publisher": "Our World in Data (grapher exports)", "families": FAMILIES,
              "citations": citations, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "license": {"name": "CC BY 4.0 (OWID); underlying data per citation", "verified": False},
              "files": files}
    write_json(root / "snapshot.json", record)
    return record


def verify_grapher_snapshot(root: str | Path) -> dict:
    root = Path(root)
    record = read_json(root / "snapshot.json")
    bad = [f for f, d in record["files"].items() if not (root / f).exists() or sha256_file(root / f) != d]
    if bad:
        raise GrapherError(f"grapher snapshot {root} corrupt or incomplete: {bad}")
    return record


def load_grapher_snapshot(raw_dir: str | Path, snapshot: str) -> tuple[pd.DataFrame, dict]:
    """Normalized rows of every slug. Each CSV has one value column (the fourth)."""
    root = Path(raw_dir) / snapshot
    record = verify_grapher_snapshot(root)
    rows = []
    for name, f in FAMILIES.items():
        for key in ("a", "b", "total"):
            if key not in f:
                continue
            measure_id, slug = f[key]
            df = pd.read_csv(root / f"{slug}.csv")
            if list(df.columns[:3]) != ["Entity", "Code", "Year"] or len(df.columns) != 4:
                raise GrapherError(f"{slug}: expected Entity, Code, Year and one value column, got {list(df.columns)}")
            m, u = get_measure(measure_id), get_unit(f["unit"])
            sub = df.dropna(subset=[df.columns[3]])
            for ent, code, year, value in sub.itertuples(index=False):
                code = code if isinstance(code, str) else ""
                rows.append({
                    "source_family": "owid_grapher", "indicator_id": f"{slug}:{df.columns[3]}",
                    "measure_id": measure_id, "concept_id": m.concept_id,
                    "entity_id": code or f"NAME:{ent}", "entity_label": ent,
                    "entity_type": "country" if _ISO3.fullmatch(code) else "aggregate",
                    "year": int(year), "value": float(value), "unit": f["unit"], "unit_dimension": u.dimension,
                    "normalization": "none", "normalization_base": float("nan"), "aggregation": "annual_value",
                    "time_granularity": "year", "source_version": snapshot,
                })
    table = coerce(pd.DataFrame(rows, columns=NORMALIZED_COLUMNS))
    validate_normalized(table)
    source = {"source": "owid_grapher", "snapshot": snapshot, "publisher": record["publisher"],
              "citations": record["citations"], "license": record["license"],
              "snapshot_completed_utc": record["completed_utc"]}
    return table, source


def grapher_families(table: pd.DataFrame, n_entities: int, max_families: int | None, years: tuple[int, int],
                     seed: int, names: list[str] | None = None) -> list[SourceFamily]:
    yrs = list(range(years[0], years[1] + 1))
    base = countries_only(table)
    base = base[base["year"].between(years[0], years[1])]
    out = []
    for name in names or list(FAMILIES):
        f = FAMILIES[name]
        measures = [f[k][0] for k in ("a", "b", "total") if k in f]
        out += country_groups(base, measures, TEMPLATES[name], f"{PREFIX}{name}", n_entities, max_families, yrs,
                              seed, f"owidg_group_{name}")
    return out


@dataclass
class GrapherSpec:
    """Stands in for :class:`~chord.data.renderer.RenderSpec` in provenance (``render_specs/*.json``)."""

    url: str
    title: str | None = None  # public visible_title: left empty, the title is read from the pixels (OCR)
    theme: str = "owid_grapher"
    caption: str | None = None
    attempt: int = 0
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"renderer": "owid_grapher", "url": self.url, "theme": self.theme, "params": self.params}


class GrapherRenderer:
    """``plan -> (png, spec, displayed rows)`` for plans of :data:`PREFIX` lineages, else ``None``."""

    def __init__(self, raw_dir: str | Path, snapshot: str, offline: bool = False, delay_s: float = 1.0):
        self.root = Path(raw_dir) / snapshot / "png"
        self.offline, self.delay_s = offline, delay_s
        self.slugs = _slugs()
        self.titles = {}
        for slug in set(self.slugs.values()):
            cfg = Path(raw_dir) / snapshot / f"{slug}.config.json"
            self.titles[slug] = read_json(cfg).get("title", slug) if cfg.exists() else slug
        self._last = 0.0

    def url(self, rows: pd.DataFrame, chart_type: str, y_scale: str) -> tuple[str, pd.DataFrame, dict]:
        measures = rows["measure_id"].unique()
        if len(measures) != 1:
            raise GrapherError(f"a grapher chart shows one measure, got {list(measures)}")
        slug = self.slugs[measures[0]]
        ents = sorted(rows["entity_id"].unique())
        y0, y1 = int(rows["year"].min()), int(rows["year"].max())
        params = {"country": "~".join(ents), "time": f"{y0}..{y1}"}
        if chart_type == "grouped_bar":
            params["tab"] = "discrete-bar"
            rows = rows[rows["year"] == y1]  # the bar chart shows the last year only
        else:
            params["tab"] = "chart"
        if y_scale == "log":
            params["yScale"] = "log"
        if (rows["normalization"] == "index_base_year").any():
            params["stackMode"] = "relative"
        query = "&".join(f"{k}={v}" for k, v in params.items())
        return f"{GRAPHER}/{slug}.png?{query}", rows, {**params, "slug": slug}

    def _fetch(self, url: str) -> bytes:
        dest = self.root / f"{stable_hash(url, 24)}.png"
        if not dest.exists() and not self.offline:
            wait = self.delay_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

        def png(d: bytes) -> None:
            if d[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError("grapher did not return a PNG")
        return fetch(url, dest, offline=self.offline, validate=png)

    def __call__(self, plan) -> tuple[bytes, GrapherSpec, pd.DataFrame] | None:
        if not plan.lineage_group.startswith(PREFIX):
            return None
        url, rows, params = self.url(plan.rows, plan.chart_type, plan.y_scale)
        data = self._fetch(url)
        params["config_title"] = self.titles.get(params["slug"], params["slug"])
        return data, GrapherSpec(url, params=params), rows.reset_index(drop=True)
