"""test_group_bootstrap: resample source groups, not independent twins."""

import pytest

from chord.evaluation.uncertainty import group_bootstrap, paired_group_bootstrap


def test_group_bootstrap_resamples_groups():
    # 100 near-duplicate items in one group all succeed; one other group fails.
    values = [1.0] * 100 + [0.0]
    groups = ["A"] * 100 + ["B"]
    out = group_bootstrap(values, groups, n_boot=4000, seed=0)
    assert out["mean"] == pytest.approx(100 / 101)
    assert out["n_groups"] == 2
    # Item-level resampling would give lo ~0.97; with 2 groups, an all-B resample has p=1/4.
    assert out["lo"] == 0.0
    assert out["note"] and "not statistically reliable" in out["note"]


def test_single_group_has_no_interval():
    out = group_bootstrap([1, 0, 1], ["g", "g", "g"])
    assert out["lo"] is None and out["mean"] == pytest.approx(2 / 3)


def test_none_values_ignored():
    out = group_bootstrap([1, None, 0], ["a", "b", "c"], n_boot=100)
    assert out["n"] == 2 and out["n_groups"] == 2


def test_paired_difference():
    a = {"q1": 1, "q2": 1, "q3": 0}
    b = {"q1": 0, "q2": 1, "q3": 0}
    groups = {"q1": "g1", "q2": "g2", "q3": "g3"}
    out = paired_group_bootstrap(a, b, groups, n_boot=500, seed=1)
    assert out["mean"] == pytest.approx(1 / 3)
    assert out["lo"] <= out["mean"] <= out["hi"]
