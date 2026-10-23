"""Our World in Data grapher adapter: a second data publisher for publisher-level holdouts.

Charts are fetched as ``<slug>.csv?csvType=full&useColumnShortNames=false`` plus
``<slug>.metadata.json`` into a pinned snapshot with SHA-256 records; parsing is offline. OWID
refuses non-redistributable charts with HTTP 403, and those are never used. Rows with codes
``OWID_*`` (regions, income groups) or no code are aggregates. The underlying data come from UNDP
(schooling) and WHO (cardiovascular mortality); per-chart citations are recorded from metadata.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from chord.data.fixture import FamilyTemplate, SourceFamily
from chord.data.normalize import NORMALIZED_COLUMNS, coerce, countries_only, validate_normalized
from chord.data.sources import fetch
from chord.data.units import get_measure, get_unit
from chord.data.worldbank import country_groups
from chord.hashing import sha256_file
from chord.io import read_json, write_json

GRAPHER = "https://ourworldindata.org/grapher"
QUERY = "v=1&csvType=full&useColumnShortNames=false"
CHARTS = {
    "schooling": {"slug": "average-years-of-schooling-males-vs-females",
                  "columns": {"Women": "female_mean_schooling", "Men": "male_mean_schooling"},
                  "unit": "year", "topic": "average years of schooling", "convert_to": "month"},
    "cvd_mortality": {"slug": "cardiovascular-disease-death-rate-males-vs-females",
                      "columns": {"Death rate in women": "female_cvd_death_rate",
                                  "Death rate in men": "male_cvd_death_rate"},
                      "unit": "per_100k", "topic": "age-standardized cardiovascular death rate",
                      "convert_to": "per_1000"},
}


class OWIDError(ValueError):
    pass


def _template(name: str) -> FamilyTemplate:
    c = CHARTS[name]
    a, b = c["columns"].values()
    return FamilyTemplate(
        f"owid_{name}", c["topic"], a, c["unit"], b, c["unit"], aux_measures=(),
        twin_plan={  # no total series in these charts, so no definition-swap twin
            "b": [{"mutation": "time_slice", "drop_last": 2},
                  {"mutation": "entity_drop"},
                  {"mutation": "index_normalize"},
                  {"mutation": "unit_convert", "to_unit": c["convert_to"]}],
            "a": [{"mutation": "log_display"}, {"mutation": "chart_type_variant"}],
        },
    )


TEMPLATES = {name: _template(name) for name in CHARTS}


def _check_csv(data: bytes) -> None:
    head = data[:200].decode("utf-8", "replace")
    if head.lstrip().startswith("{"):
        raise ValueError(f"OWID returned an error instead of CSV: {head[:120]}")
    pd.read_csv(io.BytesIO(data), nrows=5)


def fetch_owid_snapshot(raw_dir: str | Path, snapshot: str, offline: bool = False, opener=None,
                        charts: dict | None = None) -> dict:
    root = Path(raw_dir) / snapshot
    if (root / "snapshot.json").exists():
        return verify_owid_snapshot(root)
    charts = CHARTS if charts is None else charts
    kw = {"offline": offline, **({"opener": opener} if opener else {})}
    for name, c in charts.items():
        fetch(f"{GRAPHER}/{c['slug']}.csv?{QUERY}", root / f"{c['slug']}.csv", validate=_check_csv, **kw)
        fetch(f"{GRAPHER}/{c['slug']}.metadata.json?{QUERY}", root / f"{c['slug']}.metadata.json",
              validate=lambda d: json.loads(d), **kw)
    files = {p.name: sha256_file(p) for p in sorted(root.iterdir())
             if p.suffix in (".csv", ".json") and not p.name.endswith(".meta.json")}
    citations = {}
    for name, c in charts.items():
        meta = json.loads((root / f"{c['slug']}.metadata.json").read_text())
        citations[name] = {k: {"citation": v.get("citationShort") or v.get("citationLong"),
                               "unit": v.get("unit"), "last_updated": v.get("lastUpdated")}
                           for k, v in meta.get("columns", {}).items()
                           if k not in ("Population", "World region according to OWID")}
    record = {"snapshot": snapshot, "publisher": "Our World in Data", "charts": charts,
              "citations": citations, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "license": {"name": "CC BY 4.0 (OWID); underlying data per citation", "verified": False,
                          "note": "OWID grapher data are CC BY 4.0 unless the chart says otherwise; "
                                  "non-redistributable charts (HTTP 403) are excluded."},
              "files": files}
    write_json(root / "snapshot.json", record)
    return record


def verify_owid_snapshot(root: str | Path) -> dict:
    root = Path(root)
    record = read_json(root / "snapshot.json")
    bad = [f for f, d in record["files"].items() if not (root / f).exists() or sha256_file(root / f) != d]
    if bad:
        raise OWIDError(f"OWID snapshot {root} corrupt or incomplete: {bad}")
    return record


def load_owid_snapshot(raw_dir: str | Path, snapshot: str) -> tuple[pd.DataFrame, dict]:
    root = Path(raw_dir) / snapshot
    record = verify_owid_snapshot(root)
    rows = []
    for name, c in record["charts"].items():
        df = pd.read_csv(root / f"{c['slug']}.csv")
        year_col = next((y for y in ("Year", "year") if y in df.columns), None)
        if year_col is None:
            raise OWIDError(f"{c['slug']}: no Year column")
        u = get_unit(c["unit"])
        for col, measure_id in c["columns"].items():
            if col not in df.columns:
                raise OWIDError(f"{c['slug']}: missing column {col!r}")
            m = get_measure(measure_id)
            sub = df[["Entity", "Code", year_col, col]].dropna(subset=[col])
            sub.columns = ["entity", "code", "year", "value"]  # column names may contain spaces
            for r in sub.itertuples(index=False):
                code = r.code if isinstance(r.code, str) else ""
                rows.append({
                    "source_family": "owid", "indicator_id": f"{c['slug']}:{col}",
                    "measure_id": measure_id, "concept_id": m.concept_id,
                    "entity_id": code or f"NAME:{r.entity}", "entity_label": r.entity,
                    "entity_type": "country" if code and not code.startswith("OWID_") else "aggregate",
                    "year": int(r.year), "value": float(r.value),
                    "unit": c["unit"], "unit_dimension": u.dimension, "normalization": "none",
                    "normalization_base": float("nan"), "aggregation": "annual_value",
                    "time_granularity": "year", "source_version": record["snapshot"],
                })
    table = coerce(pd.DataFrame(rows, columns=NORMALIZED_COLUMNS))
    validate_normalized(table)
    source = {"source": "owid", "snapshot": snapshot, "publisher": record["publisher"],
              "citations": record["citations"], "license": record["license"],
              "snapshot_completed_utc": record["completed_utc"]}
    return table, source


def owid_families(table: pd.DataFrame, n_entities: int, max_families: int | None,
                  years: tuple[int, int], seed: int, names: list[str] | None = None) -> list[SourceFamily]:
    yrs = list(range(years[0], years[1] + 1))
    base = countries_only(table)
    base = base[base["year"].between(years[0], years[1])]
    out = []
    for name in names or list(CHARTS):
        out += country_groups(base, list(CHARTS[name]["columns"].values()), TEMPLATES[name],
                              f"owid_{name}", n_entities, max_families, yrs, seed, f"owid_group_{name}")
    return out
