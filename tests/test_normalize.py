import numpy as np
import pandas as pd
import pytest

from chord.data.normalize import KEY_COLUMNS, SchemaError, coerce, countries_only, validate_normalized
from chord.data.units import UnitError, conversion_factor, convertible, is_per_capita_vs_absolute


def test_fixture_tables_satisfy_schema(families):
    for f in families:
        validate_normalized(f.table)
        assert not f.table.duplicated(KEY_COLUMNS).any()
        assert f.table.equals(f.table.sort_values(KEY_COLUMNS, kind="mergesort"))


def test_duplicate_keys_rejected(families):
    t = families[0].table
    with pytest.raises(SchemaError, match="duplicate"):
        validate_normalized(coerce(pd.concat([t, t.iloc[[0]]])))


def test_unsorted_rejected(families):
    t = families[0].table.iloc[::-1].reset_index(drop=True)
    with pytest.raises(SchemaError, match="sorted"):
        validate_normalized(t)


def test_missing_values_dropped_by_coerce(families):
    t = families[0].table.copy()
    t.loc[0, "value"] = np.nan
    assert len(coerce(t)) == len(t) - 1


def test_percent_range_checked(families):
    t = families[1].table.copy()  # secondary enrollment: female in percent
    t.loc[t["unit"] == "percent", "value"] = 150.0
    with pytest.raises(SchemaError, match="percent"):
        validate_normalized(t)


def test_aggregates_filtered_by_entity_type_not_name(families):
    t = families[0].table
    assert "aggregate" in set(t["entity_type"])
    kept = countries_only(t)
    assert set(kept["entity_type"]) == {"country"}
    assert "XRG" not in set(kept["entity_id"])


def test_unit_conversions():
    assert convertible("percent", "fraction")
    assert conversion_factor("fraction", "percent") == pytest.approx(100.0)
    assert conversion_factor("month", "year") == pytest.approx(1 / 12)
    assert not convertible("usd_per_person", "usd")
    assert is_per_capita_vs_absolute("currency_per_capita", "currency")
    with pytest.raises(UnitError):
        conversion_factor("usd", "usd_per_person")
