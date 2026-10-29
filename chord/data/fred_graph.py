"""Track T4c: real-renderer charts from FRED (St. Louis Fed), with exact ground truth.

A second publisher for the real-chart pilot, with conventions unlike OWID's: the series titles are in a legend
above the plot ("Infra-Annual Labor Statistics: ... Female: From 15 to 64 Years for Japan"), the unit is the y-axis
label, recession bars are shaded, and a relative chart is an index ("Index" axis, legend "..., 2016=100"), the
convention that the VLM schema reader misses on our own renderer. Each chart is FRED's own ``fredgraph.png``
export of one OECD series per country; the rows come from the same series' ``fredgraph.csv``, so the provenance
table is what the image plots and the oracle stays exact.

Twin families map to URL parameters:

* time_slice and entity_drop / entity_split: ``cosd`` / ``coed`` and the list of series ids;
* index_normalize: ``transformation=nbd`` with ``nd`` = the first year shown, which is the builder's index (value /
  first-year value * 100);
* measure_swap: the total (both sexes) series of the same family.

``fredgraph.png`` ignores bar-chart and log-scale parameters, so log_display, chart_type_variant and unit_convert
are not used. Only country groups with every year present are used. Fetching is polite (one request per second,
retried, cached with SHA-256 sidecars); builds after the first are offline. FRED asks for attribution ("Source:
... via FRED"), which every image carries; the OECD series are reproduced for research use only.
"""

from __future__ import annotations

import io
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

GRAPH = "https://fred.stlouisfed.org/graph/fredgraph"
PREFIX = "fredg_"
# OECD members: ISO 3166 alpha-3 -> (FRED's alpha-2 series code, label)
COUNTRIES = {
    "AUS": ("AU", "Australia"), "AUT": ("AT", "Austria"), "BEL": ("BE", "Belgium"), "CAN": ("CA", "Canada"),
    "CHL": ("CL", "Chile"), "COL": ("CO", "Colombia"), "CRI": ("CR", "Costa Rica"), "CZE": ("CZ", "Czechia"),
    "DNK": ("DK", "Denmark"), "EST": ("EE", "Estonia"), "FIN": ("FI", "Finland"), "FRA": ("FR", "France"),
    "DEU": ("DE", "Germany"), "GRC": ("GR", "Greece"), "HUN": ("HU", "Hungary"), "ISL": ("IS", "Iceland"),
    "IRL": ("IE", "Ireland"), "ISR": ("IL", "Israel"), "ITA": ("IT", "Italy"), "JPN": ("JP", "Japan"),
    "KOR": ("KR", "Korea"), "LVA": ("LV", "Latvia"), "LTU": ("LT", "Lithuania"), "LUX": ("LU", "Luxembourg"),
    "MEX": ("MX", "Mexico"), "NLD": ("NL", "Netherlands"), "NZL": ("NZ", "New Zealand"), "NOR": ("NO", "Norway"),
    "POL": ("PL", "Poland"), "PRT": ("PT", "Portugal"), "SVK": ("SK", "Slovakia"), "SVN": ("SI", "Slovenia"),
    "ESP": ("ES", "Spain"), "SWE": ("SE", "Sweden"), "CHE": ("CH", "Switzerland"), "TUR": ("TR", "Turkey"),
    "GBR": ("GB", "United Kingdom"), "USA": ("US", "United States"),
}
# family -> series prefix and the measure ids of the female ("a"), male ("b") and total series. Unemployment
# (LRHUTT) is left out: the WDI training families include unemployment, and T4c tests unseen concepts as T4a does.
FAMILIES = {
    "activity_rate": {"topic": "activity rate of people aged 15 to 64", "unit": "percent", "series": "LRAC64",
                      "a": "female_activity_rate_1564", "b": "male_activity_rate_1564",
                      "total": "total_activity_rate_1564"},
    "employment_rate": {"topic": "employment rate of people aged 15 to 64", "unit": "percent", "series": "LREM64",
                        "a": "female_employment_rate_1564", "b": "male_employment_rate_1564",
                        "total": "total_employment_rate_1564"},
}
_SEX = {"a": "FE", "b": "MA", "total": "TT"}


class FredError(ValueError):
    pass


def series_id(family: str, key: str, iso3: str) -> str:
    """e.g. ``LRAC64FEJPA156S``: annual, seasonally adjusted."""
    return f"{FAMILIES[family]['series']}{_SEX[key]}{COUNTRIES[iso3][0]}A156S"


def _template(name: str) -> FamilyTemplate:
    f = FAMILIES[name]
    b = [{"mutation": "time_slice", "drop_last": 2}, {"mutation": "entity_drop"}, {"mutation": "index_normalize"},
         {"mutation": "measure_swap", "to_measure": f["total"]}]
    return FamilyTemplate(f"fredg_{name}", f["topic"], f["a"], f["unit"], f["b"], f["unit"],
                          aux_measures=((f["total"], f["unit"]),),
                          twin_plan={"b": b, "a": [{"mutation": "entity_drop"}]})


TEMPLATES = {name: _template(name) for name in FAMILIES}


def _check_csv(data: bytes) -> None:
    head = data[:200].decode("utf-8", "replace").lstrip()
    if not head.startswith("observation_date,"):
        raise ValueError("FRED returned no CSV (unknown series?)")


def fetch_fred_snapshot(raw_dir: str | Path, snapshot: str, offline: bool = False, delay_s: float = 1.0) -> dict:
    """Full-history CSV of every family x sex x OECD country that FRED has, pinned by SHA-256."""
    root = Path(raw_dir) / snapshot
    if (root / "snapshot.json").exists():
        return verify_fred_snapshot(root)
    missing, last = [], 0.0
    for name in FAMILIES:
        for key in _SEX:
            for iso3 in COUNTRIES:
                sid = series_id(name, key, iso3)
                if not (root / f"{sid}.csv").exists() and not offline:
                    time.sleep(max(0.0, delay_s - (time.monotonic() - last)))
                    last = time.monotonic()
                try:
                    fetch(f"{GRAPH}.csv?id={sid}", root / f"{sid}.csv", validate=_check_csv, offline=offline, retries=2)
                except SourceUnavailable:
                    missing.append(sid)
    files = {p.name: sha256_file(p) for p in sorted(root.glob("*.csv"))}
    record = {"snapshot": snapshot, "publisher": "FRED, Federal Reserve Bank of St. Louis (OECD series)",
              "families": FAMILIES, "missing": missing, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "license": {"name": "FRED terms of use; OECD data, research use with attribution", "verified": False},
              "files": files}
    write_json(root / "snapshot.json", record)
    return record


def verify_fred_snapshot(root: str | Path) -> dict:
    root = Path(root)
    record = read_json(root / "snapshot.json")
    bad = [f for f, d in record["files"].items() if not (root / f).exists() or sha256_file(root / f) != d]
    if bad:
        raise FredError(f"FRED snapshot {root} corrupt or incomplete: {bad}")
    return record


def load_fred_snapshot(raw_dir: str | Path, snapshot: str) -> tuple[pd.DataFrame, dict]:
    """Normalized rows of every fetched series (annual observations dated YYYY-01-01; "." is missing)."""
    root = Path(raw_dir) / snapshot
    record = verify_fred_snapshot(root)
    rows = []
    for name, f in FAMILIES.items():
        for key in _SEX:
            measure_id = f[key]
            m, u = get_measure(measure_id), get_unit(f["unit"])
            for iso3, (_, label) in COUNTRIES.items():
                sid = series_id(name, key, iso3)
                if f"{sid}.csv" not in record["files"]:
                    continue
                df = pd.read_csv(root / f"{sid}.csv", na_values=["."])
                if list(df.columns) != ["observation_date", sid]:
                    raise FredError(f"{sid}: expected observation_date and one value column, got {list(df.columns)}")
                for date, value in df.dropna().itertuples(index=False):
                    rows.append({
                        "source_family": "fred_graph", "indicator_id": sid, "measure_id": measure_id,
                        "concept_id": m.concept_id, "entity_id": iso3, "entity_label": label,
                        "entity_type": "country", "year": int(str(date)[:4]), "value": float(value),
                        "unit": f["unit"], "unit_dimension": u.dimension, "normalization": "none",
                        "normalization_base": float("nan"), "aggregation": "annual_value",
                        "time_granularity": "year", "source_version": snapshot,
                    })
    table = coerce(pd.DataFrame(rows, columns=NORMALIZED_COLUMNS))
    validate_normalized(table)
    source = {"source": "fred_graph", "snapshot": snapshot, "publisher": record["publisher"],
              "license": record["license"], "snapshot_completed_utc": record["completed_utc"]}
    return table, source


def fred_families(table: pd.DataFrame, n_entities: int, max_families: int | None, years: tuple[int, int],
                  seed: int, names: list[str] | None = None) -> list[SourceFamily]:
    yrs = list(range(years[0], years[1] + 1))
    base = countries_only(table)
    base = base[base["year"].between(years[0], years[1])]
    out = []
    for name in names or list(FAMILIES):
        f = FAMILIES[name]
        out += country_groups(base, [f["a"], f["b"], f["total"]], TEMPLATES[name], f"{PREFIX}{name}", n_entities,
                              max_families, yrs, seed, f"fredg_group_{name}")
    return out


@dataclass
class FredSpec:
    """Stands in for :class:`~chord.data.renderer.RenderSpec` in provenance (``render_specs/*.json``)."""

    url: str
    title: str | None = None  # public visible_title: left empty, the title is read from the pixels (OCR)
    theme: str = "fred_graph"
    caption: str | None = None
    attempt: int = 0
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"renderer": "fred_graph", "url": self.url, "theme": self.theme, "params": self.params}


class FredRenderer:
    """``plan -> (png, spec, displayed rows)`` for plans of :data:`PREFIX` lineages, else ``None``."""

    def __init__(self, raw_dir: str | Path, snapshot: str, offline: bool = False, delay_s: float = 1.0):
        self.root = Path(raw_dir) / snapshot / "png"
        self.offline, self.delay_s = offline, delay_s
        self.ids = {}  # measure_id -> (family, key)
        for name, f in FAMILIES.items():
            for key in _SEX:
                self.ids[f[key]] = (name, key)
        self._last = 0.0

    def url(self, rows: pd.DataFrame) -> tuple[str, dict]:
        measures = rows["measure_id"].unique()
        if len(measures) != 1:
            raise FredError(f"a FRED chart here shows one measure, got {list(measures)}")
        name, key = self.ids[measures[0]]
        ents = sorted(rows["entity_id"].unique())
        y0, y1 = int(rows["year"].min()), int(rows["year"].max())
        n = len(ents)
        params = {"id": ",".join(series_id(name, key, e) for e in ents),
                  "cosd": ",".join([f"{y0}-01-01"] * n), "coed": ",".join([f"{y1}-01-01"] * n)}
        if (rows["normalization"] == "index_base_year").any():
            params["transformation"] = ",".join(["nbd"] * n)
            params["nd"] = ",".join([f"{y0}-01-01"] * n)
        query = "&".join(f"{k}={v}" for k, v in params.items())
        return f"{GRAPH}.png?{query}", params

    def _fetch(self, url: str) -> bytes:
        dest = self.root / f"{stable_hash(url, 24)}.png"
        if not dest.exists() and not self.offline:
            wait = self.delay_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

        def png(d: bytes) -> None:
            if d[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError("FRED did not return a PNG")
        return fetch(url, dest, offline=self.offline, validate=png)

    def __call__(self, plan) -> tuple[bytes, FredSpec, pd.DataFrame] | None:
        if not plan.lineage_group.startswith(PREFIX):
            return None
        if plan.chart_type != "line" or plan.y_scale != "linear":
            raise FredError(f"fredgraph.png draws linear line charts only, got {plan.chart_type} / {plan.y_scale}")
        url, params = self.url(plan.rows)
        return self._fetch(url), FredSpec(url, params=params), plan.rows.reset_index(drop=True)
