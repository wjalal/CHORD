"""World Bank WDI adapter: life expectancy at birth (female, male, total).

* ``fetch_snapshot`` is the only network path. It downloads into
  ``data/raw/world_bank/<snapshot>/`` and writes ``snapshot.json`` with SHA-256 for every file;
  an existing complete snapshot is verified and never re-downloaded.
* ``load_snapshot`` parses offline into the normalized long-form schema. Aggregates are excluded
  via the API's country metadata (region "Aggregates"), never by name heuristics.
* ``wdi_families`` splits eligible countries into disjoint groups; each group is one lineage.
  With one indicator family this is an *entity holdout*, not a source-domain holdout.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from chord.data.fixture import FamilyTemplate, SourceFamily
from chord.data.normalize import NORMALIZED_COLUMNS, coerce, countries_only, validate_normalized
from chord.data.sources import fetch
from chord.data.units import get_measure, get_unit
from chord.hashing import sha256_file, stable_hash
from chord.io import read_json, write_json

API = "https://api.worldbank.org/v2"
# Indicator families: each has female/male measures (the question pair) and a total series used as
# a real definition-mismatch twin. Families are separate source families for holdout splits.
FAMILY_INDICATORS = {
    "life_expectancy": {"SP.DYN.LE00.FE.IN": "female_life_expectancy",
                        "SP.DYN.LE00.MA.IN": "male_life_expectancy",
                        "SP.DYN.LE00.IN": "total_life_expectancy"},
    "labor_force": {"SL.TLF.CACT.FE.ZS": "female_labor_force_participation",
                    "SL.TLF.CACT.MA.ZS": "male_labor_force_participation",
                    "SL.TLF.CACT.ZS": "total_labor_force_participation"},
    "unemployment": {"SL.UEM.TOTL.FE.ZS": "female_unemployment",
                     "SL.UEM.TOTL.MA.ZS": "male_unemployment",
                     "SL.UEM.TOTL.ZS": "total_unemployment"},
}
INDICATORS = {k: v for fam in FAMILY_INDICATORS.values() for k, v in fam.items()}
INDICATORS_V0 = FAMILY_INDICATORS["life_expectancy"]  # what snapshot wdi_2026-10-22 contains
# The unit is read from the indicator name in the API metadata.
UNIT_MARKERS = {"(years)": "year", "(% of": "percent"}
LICENSE = {
    "name": "CC BY 4.0",
    "url": "https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets",
    "verified": False,
    "note": "WDI is published under CC BY 4.0 per World Bank dataset terms; confirm for each "
            "indicator before redistributing derived charts. Attribution: World Bank, World "
            "Development Indicators.",
}

def _template(name: str, topic: str, unit: str, convert_to: str) -> FamilyTemplate:
    m = list(FAMILY_INDICATORS[name].values())
    return FamilyTemplate(
        f"wdi_{name}", topic, m[0], unit, m[1], unit, aux_measures=((m[2], unit),),
        twin_plan={
            "b": [{"mutation": "time_slice", "drop_last": 2},
                  {"mutation": "entity_drop"},
                  {"mutation": "index_normalize"},
                  {"mutation": "unit_convert", "to_unit": convert_to},
                  {"mutation": "measure_swap", "to_measure": m[2]}],
            "a": [{"mutation": "log_display"}, {"mutation": "chart_type_variant"}],
        },
    )


TEMPLATES = {
    "life_expectancy": _template("life_expectancy", "life expectancy at birth", "year", "month"),
    "labor_force": _template("labor_force", "labor force participation rate", "percent", "fraction"),
    "unemployment": _template("unemployment", "unemployment rate", "percent", "fraction"),
}
WDI_LIFE_EXPECTANCY = TEMPLATES["life_expectancy"]


class WDIError(ValueError):
    pass


def _check_payload(data: bytes) -> None:
    obj = json.loads(data)
    if not isinstance(obj, list) or not obj:
        raise ValueError("unexpected World Bank API payload")
    if isinstance(obj[0], dict) and "message" in obj[0]:
        raise ValueError(f"World Bank API error: {obj[0]['message']}")
    if len(obj) < 2:
        raise ValueError("World Bank API payload has no data section")


def _fetch_paged(base_url: str, dest_dir: Path, stem: str, **kw) -> list[Path]:
    sep = "&" if "?" in base_url else "?"
    first = dest_dir / f"{stem}_p1.json"
    meta = json.loads(fetch(f"{base_url}{sep}page=1", first, validate=_check_payload, **kw))[0]
    paths = [first]
    for page in range(2, int(meta.get("pages", 1)) + 1):
        p = dest_dir / f"{stem}_p{page}.json"
        fetch(f"{base_url}{sep}page={page}", p, validate=_check_payload, **kw)
        paths.append(p)
    return paths


def fetch_snapshot(raw_dir: str | Path, snapshot: str, years: tuple[int, int] = (2000, 2023),
                   offline: bool = False, per_page: int = 20000, opener=None,
                   indicators: dict | None = None) -> dict:
    root = Path(raw_dir) / snapshot
    manifest_path = root / "snapshot.json"
    if manifest_path.exists():
        return verify_snapshot(root)
    indicators = INDICATORS if indicators is None else indicators
    kw = {"offline": offline, **({"opener": opener} if opener else {})}
    _fetch_paged(f"{API}/country?format=json&per_page=1000", root, "countries", **kw)
    for ind in indicators:
        fetch(f"{API}/indicator/{ind}?format=json", root / "indicators" / f"{ind}.json",
              validate=_check_payload, **kw)
        _fetch_paged(f"{API}/country/all/indicator/{ind}?format=json&per_page={per_page}"
                     f"&date={years[0]}:{years[1]}", root / "data", ind, **kw)
    files = {p.relative_to(root).as_posix(): sha256_file(p)
             for p in sorted(root.rglob("*.json")) if not p.name.endswith(".meta.json")}
    record = {"snapshot": snapshot, "api": API, "years": list(years), "indicators": indicators,
              "license": LICENSE, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "files": files}
    write_json(manifest_path, record)
    return record


def verify_snapshot(root: str | Path) -> dict:
    root = Path(root)
    record = read_json(root / "snapshot.json")
    bad = [rel for rel, digest in record["files"].items()
           if not (root / rel).exists() or sha256_file(root / rel) != digest]
    if bad:
        raise WDIError(f"snapshot {root} is corrupt or incomplete: {bad[:5]}")
    return record


def _pages(root: Path, stem: str, sub: str = "") -> list:
    d = root / sub if sub else root
    paths = sorted((p for p in d.glob(f"{stem}_p*.json") if not p.name.endswith(".meta.json")),
                   key=lambda p: int(p.stem.rsplit("_p", 1)[1]))
    if not paths:
        raise WDIError(f"no pages for {stem} in {d}")
    return [json.loads(p.read_text()) for p in paths]


def parse_countries(pages: list) -> dict[str, dict]:
    out = {}
    for meta_and_rows in pages:
        for item in meta_and_rows[1] or []:
            region = item.get("region") or {}
            aggregate = region.get("id") == "NA" or region.get("value") == "Aggregates"
            out[item["id"]] = {"name": item.get("name"), "region": region.get("value"),
                               "entity_type": "aggregate" if aggregate else "country"}
    return out


def unit_from_metadata(indicator_meta: list) -> str:
    name = indicator_meta[1][0]["name"]
    for marker, unit in UNIT_MARKERS.items():
        if marker in name:
            return unit
    raise WDIError(f"cannot determine unit from indicator name {name!r}")


def parse_indicator_pages(pages: list, indicator_id: str, measure_id: str, unit: str,
                          countries: dict[str, dict]) -> tuple[pd.DataFrame, Counter]:
    m, u = get_measure(measure_id), get_unit(unit)
    if m.dimension != u.dimension:
        raise WDIError(f"{indicator_id}: unit {unit} does not fit measure {measure_id}")
    version = str(pages[0][0].get("lastupdated", "unknown"))
    dropped, rows = Counter(), []
    for meta_and_rows in pages:
        for item in meta_and_rows[1] or []:
            if item["indicator"]["id"] != indicator_id:
                raise WDIError(f"page for {indicator_id} contains {item['indicator']['id']}")
            iso3 = item.get("countryiso3code") or ""
            if not iso3:
                dropped["no_iso3"] += 1
                continue
            if item.get("value") is None:
                dropped["missing_value"] += 1
                continue
            rows.append({
                "source_family": "world_bank", "indicator_id": indicator_id,
                "measure_id": measure_id, "concept_id": m.concept_id, "entity_id": iso3,
                "entity_label": item["country"]["value"],
                "entity_type": countries.get(iso3, {}).get("entity_type", "unknown"),
                "year": int(item["date"]), "value": float(item["value"]), "unit": unit,
                "unit_dimension": u.dimension, "normalization": "none",
                "normalization_base": float("nan"), "aggregation": "annual_value",
                "time_granularity": "year", "source_version": version,
            })
    df = coerce(pd.DataFrame(rows, columns=NORMALIZED_COLUMNS))
    validate_normalized(df)
    return df, dropped


def load_snapshot(raw_dir: str | Path, snapshot: str) -> tuple[pd.DataFrame, dict]:
    """Offline parse of a verified snapshot into one normalized table plus a source record."""
    root = Path(raw_dir) / snapshot
    record = verify_snapshot(root)
    countries = parse_countries(_pages(root, "countries"))
    frames, info = [], {"dropped": {}, "indicator_names": {}, "source_version": {}}
    for ind, measure_id in record["indicators"].items():  # what this snapshot actually holds
        meta = json.loads((root / "indicators" / f"{ind}.json").read_text())
        unit = unit_from_metadata(meta)
        df, dropped = parse_indicator_pages(_pages(root, ind, "data"), ind, measure_id, unit, countries)
        frames.append(df)
        info["dropped"][ind] = dict(dropped)
        info["indicator_names"][ind] = meta[1][0]["name"]
        info["source_version"][ind] = df["source_version"].iloc[0] if len(df) else None
    table = coerce(pd.concat(frames, ignore_index=True))
    validate_normalized(table)
    types = Counter(v["entity_type"] for v in countries.values())
    source = {"source": "world_bank", "snapshot": snapshot, "api": record["api"],
              "snapshot_completed_utc": record["completed_utc"], "license": record["license"],
              "indicators": record["indicators"], "entity_types": dict(types), **info}
    return table, source


def wdi_families(table: pd.DataFrame, n_entities: int, max_families: int | None,
                 years: tuple[int, int], seed: int,
                 family_names: list[str] | None = None) -> list[SourceFamily]:
    """Per indicator family: disjoint country groups with complete data for all three of its
    measures in the window. Each group is one lineage ``wdi_<family>_gNNN``.
    ``max_families`` caps the number of groups per indicator family."""
    yrs = list(range(years[0], years[1] + 1))
    present = set(table["measure_id"])
    names = family_names or [n for n, inds in FAMILY_INDICATORS.items() if set(inds.values()) <= present]
    base = countries_only(table)
    base = base[base["year"].between(years[0], years[1])]
    families = []
    for name in names:
        salt = "wdi_group" if name == "life_expectancy" else f"wdi_group_{name}"  # v0-compatible
        families += country_groups(base, list(FAMILY_INDICATORS[name].values()), TEMPLATES[name],
                                   f"wdi_{name}", n_entities, max_families, yrs, seed, salt)
    return families


def country_groups(base: pd.DataFrame, measures: list[str], template: FamilyTemplate, prefix: str,
                   n_entities: int, max_groups: int | None, yrs: list[int], seed: int,
                   salt: str) -> list[SourceFamily]:
    """Disjoint groups of countries with complete data for every measure in ``yrs``; one
    lineage ``<prefix>_gNNN`` per group. ``base`` must already be countries-only and windowed."""
    t = base[base["measure_id"].isin(measures)]
    counts = t.groupby("entity_id").size()
    eligible = sorted(counts[counts == len(measures) * len(yrs)].index)
    order = sorted(eligible, key=lambda e: stable_hash([seed, salt, e]))
    n_groups = len(order) // n_entities
    if max_groups is not None:
        n_groups = min(n_groups, max_groups)
    out = []
    for k in range(n_groups):
        ents = sorted(order[k * n_entities:(k + 1) * n_entities])
        rows = coerce(t[t["entity_id"].isin(ents)])
        validate_normalized(rows)
        labels = rows.drop_duplicates("entity_id").set_index("entity_id")["entity_label"]
        out.append(SourceFamily(f"{prefix}_g{k:03d}", template, [(e, labels[e]) for e in ents],
                                yrs, rows))
    return out


def indicator_family(lineage_group: str) -> str:
    """``wdi_<family>_gNNN`` -> ``<family>``."""
    return lineage_group[len("wdi_"):].rsplit("_g", 1)[0]
