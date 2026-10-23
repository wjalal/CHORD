"""Alignment-validator semantics on single-facet twins (question- and operation-conditional)."""

from dataclasses import replace

import pandas as pd

from chord.programs.oracle import validate_alignment
from chord.provenance import ProvenanceStore
from tests.helpers import make_question, store_from_family


def _setup(families, idx):
    fam = families[idx]
    store, orig, twins = store_from_family(fam)
    ents = [e for e, _ in fam.entities]
    argmax = make_question(fam, store, orig, {"op": "argmax_entity", "inner_op": "difference",
                                              "year": 2020, "entities": ents},
                           "difference_ratio", "entity")
    trend = make_question(fam, store, orig, {"op": "relative_change_compare", "entity": ents[0],
                                             "start": 2016, "end": 2020, "min_observations": 3},
                          "trend_alignment", "measure")
    return fam, store, orig, twins, argmax, trend


def _v(q, store, i, j):
    return validate_alignment(q, store.chart(i), store.chart(j), store)


def test_valid_gold_pair(families):
    _, store, orig, _, q, _ = _setup(families, 0)
    v = _v(q, store, orig["a"], orig["b"])
    assert v.status == "valid" and v.answer_matches_gold


def test_invalid_missing_requested_time(families):
    _, store, orig, twins, q, _ = _setup(families, 0)
    v = _v(q, store, orig["a"], twins[("b", "time_slice")])
    assert v.status == "invalid" and "missing_required_year" in v.reason_codes


def test_invalid_missing_overlapping_entity(families):
    _, store, orig, twins, q, _ = _setup(families, 0)
    v = _v(q, store, orig["a"], twins[("b", "entity_drop")])
    assert v.status == "invalid" and "missing_required_entity" in v.reason_codes


def test_invalid_wrong_denominator_per_capita_vs_absolute(families):
    _, store, orig, twins, q, _ = _setup(families, 2)  # health expenditure
    v = _v(q, store, orig["a"], twins[("b", "measure_swap")])
    assert v.status == "invalid"
    assert "per_capita_vs_absolute_no_denominator" in v.reason_codes


def test_invalid_incompatible_definition(families):
    _, store, orig, twins, q, _ = _setup(families, 0)  # healthy vs total life expectancy
    v = _v(q, store, orig["a"], twins[("b", "measure_swap")])
    assert v.status == "invalid" and "measure_definition_mismatch" in v.reason_codes


def test_valid_log_scale_display_variant(families):
    _, store, orig, twins, q, _ = _setup(families, 0)
    v = _v(q, store, twins[("a", "log_display")], orig["b"])
    assert v.status == "valid"


def test_valid_convertible_percent_fraction(families):
    _, store, orig, twins, q, _ = _setup(families, 1)  # female percent vs male fraction
    assert store.chart(orig["a"]).unit == "percent" and store.chart(orig["b"]).unit == "fraction"
    v = _v(q, store, orig["a"], orig["b"])
    assert v.status == "valid" and "converted_unit" in v.reason_codes
    v2 = _v(q, store, orig["a"], twins[("b", "unit_convert")])  # male re-expressed in percent
    assert v2.status == "valid"


def test_valid_convertible_months(families):
    _, store, orig, twins, q, _ = _setup(families, 0)
    assert _v(q, store, orig["a"], twins[("b", "unit_convert")]).status == "valid"


def test_index_normalization_is_operation_conditional(families):
    _, store, orig, twins, diff_q, trend_q = _setup(families, 0)
    idx = twins[("b", "index_normalize")]
    v_diff = _v(diff_q, store, orig["a"], idx)
    assert v_diff.status == "invalid" and "normalized_vs_absolute_no_base" in v_diff.reason_codes
    assert _v(trend_q, store, orig["a"], idx).status == "valid"


def test_duplicate_measure_role_invalid(families):
    _, store, orig, twins, q, _ = _setup(families, 0)
    v = _v(q, store, orig["a"], twins[("a", "log_display")])
    assert v.status == "invalid" and "duplicate_measure_role" in v.reason_codes


def test_ambiguous_monthly_unspecified_aggregation(families):
    fam, store, orig, _, q, _ = _setup(families, 0)
    monthly = store.table(orig["b"]).copy()
    monthly["time_granularity"] = "month"
    monthly["aggregation"] = "unspecified"
    c = store.chart(orig["b"])
    m = replace(c, chart_id="c_monthly", time_granularity="month")
    s2 = ProvenanceStore(list(store.charts.values()) + [m],
                         tables={**{k: store.table(k) for k in store.charts}, "c_monthly": monthly})
    v = validate_alignment(q, s2.chart(orig["a"]), s2.chart("c_monthly"), s2)
    assert v.status == "ambiguous"
    assert "granularity_mismatch_unspecified_aggregation" in v.reason_codes


def test_labels_come_from_rows_not_provenance_strings(families):
    """Corrupting the provenance *string* fields must not change the verdict."""
    _, store, orig, twins, q, _ = _setup(families, 0)
    ts = twins[("b", "time_slice")]
    lying = replace(store.chart(ts), time_end=2020, entity_keys=["XAV", "XBD", "XCS"])
    v = validate_alignment(q, store.chart(orig["a"]), lying, store)
    assert v.status == "invalid" and "missing_required_year" in v.reason_codes
    assert isinstance(store.table(ts), pd.DataFrame)
