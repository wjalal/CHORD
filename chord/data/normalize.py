"""Canonical long-form table schema shared by all source adapters, plus its validator.

One row = one observation ``(measure_id, entity_id, year) -> value``. Per-chart tables (the data a
chart actually displays) use the same schema, so the alignment validator always works from rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from chord.data.units import AGGREGATIONS, GRANULARITIES, NORMALIZATIONS, get_measure, get_unit

NORMALIZED_COLUMNS = [
    "source_family",      # e.g. "world_bank" or "fixture"
    "indicator_id",       # source-native indicator code
    "measure_id",
    "concept_id",
    "entity_id",          # stable key (ISO3 for countries)
    "entity_label",
    "entity_type",        # "country" | "aggregate" | ...
    "year",
    "value",
    "unit",
    "unit_dimension",
    "normalization",      # "none" | "index_base_year"
    "normalization_base", # base year for index normalization, else NaN
    "aggregation",
    "time_granularity",
    "source_version",
]

KEY_COLUMNS = ["measure_id", "entity_id", "year"]


class SchemaError(ValueError):
    pass


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in NORMALIZED_COLUMNS})


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Order columns, set dtypes, drop missing values and sort deterministically."""
    missing = [c for c in NORMALIZED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    out = df[NORMALIZED_COLUMNS].copy()
    out["year"] = out["year"].astype("int64")
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
    out["normalization_base"] = pd.to_numeric(out["normalization_base"], errors="coerce")
    for c in NORMALIZED_COLUMNS:
        if c not in ("year", "value", "normalization_base"):
            out[c] = out[c].astype(str)
    out = out[np.isfinite(out["value"])]
    return out.sort_values(KEY_COLUMNS, kind="mergesort").reset_index(drop=True)


def validate_normalized(df: pd.DataFrame) -> None:
    """Raise SchemaError on any violation of the normalized-table contract."""
    missing = [c for c in NORMALIZED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    dup = df.duplicated(KEY_COLUMNS, keep=False)
    if dup.any():
        raise SchemaError(f"duplicate (measure, entity, year) keys:\n{df.loc[dup, KEY_COLUMNS]}")
    if not np.isfinite(df["value"].to_numpy(dtype=float)).all():
        raise SchemaError("non-finite values present; coerce() drops them")
    sorted_df = df.sort_values(KEY_COLUMNS, kind="mergesort")
    if not sorted_df.index.equals(df.index):
        raise SchemaError("rows are not sorted by (measure_id, entity_id, year)")
    for col, allowed in [("normalization", NORMALIZATIONS), ("aggregation", AGGREGATIONS),
                         ("time_granularity", GRANULARITIES)]:
        bad = set(df[col]) - allowed
        if bad:
            raise SchemaError(f"{col} has unknown values {sorted(bad)}")
    for (measure_id, concept, unit, dim), _ in df.groupby(
        ["measure_id", "concept_id", "unit", "unit_dimension"]
    ):
        measure = get_measure(measure_id)
        if measure.concept_id != concept:
            raise SchemaError(f"{measure_id}: concept {concept} != registered {measure.concept_id}")
        u = get_unit(unit)
        if u.dimension != dim:
            raise SchemaError(f"{measure_id}: unit {unit} has dimension {u.dimension}, row says {dim}")
        if measure.dimension != dim:
            raise SchemaError(f"{measure_id}: registered dimension {measure.dimension} != {dim}")
    per_measure = df.groupby("measure_id")
    for col in ("unit", "normalization", "concept_id", "source_family"):
        n = per_measure[col].nunique()
        if (n > 1).any():
            raise SchemaError(f"measure(s) {list(n[n > 1].index)} mix several {col} values")
    idx = df["normalization"] == "index_base_year"
    if idx.any() and df.loc[idx, "normalization_base"].isna().any():
        raise SchemaError("index_base_year rows need a normalization_base")
    raw = df["normalization"] == "none"  # index-normalized values are no longer in source units
    for unit, hi in (("percent", 100.0 + 1e-9), ("fraction", 1.0 + 1e-12)):
        vals = df.loc[raw & (df["unit"] == unit), "value"]
        if (vals < 0).any() or (vals > hi).any():
            raise SchemaError(f"{unit} values outside [0, {hi:.0f}]")


def countries_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep country rows using the adapter-supplied entity_type (never name heuristics)."""
    return df[df["entity_type"] == "country"].reset_index(drop=True)
