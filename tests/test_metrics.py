"""test_metric_numerical: hand-computed tiny cases."""

import pytest

from chord.evaluation.metrics import (any_valid_set_within, exact_set, gold_chart_recall,
                                      mean_ignore_none, perfect_set_recall, set_prf, twin_confusion)

RANKED = ["c1", "t1", "c3", "g1", "c5", "g2"]
GOLD = ["g1", "g2"]


def test_recall_at_k():
    assert gold_chart_recall(RANKED, GOLD, 3) == 0.0
    assert gold_chart_recall(RANKED, GOLD, 4) == 0.5
    assert gold_chart_recall(RANKED, GOLD, 6) == 1.0
    assert not perfect_set_recall(RANKED, GOLD, 5)
    assert perfect_set_recall(RANKED, GOLD, 6)


def test_set_prf_and_exact():
    assert set_prf(["g1", "t1"], GOLD) == pytest.approx((0.5, 0.5, 0.5))
    assert set_prf(["g1", "g2", "c1"], GOLD) == pytest.approx((2 / 3, 1.0, 0.8))
    assert set_prf([], GOLD) == (0.0, 0.0, 0.0)
    assert exact_set(["g2", "g1"], GOLD) and not exact_set(["g1"], GOLD)


def test_twin_confusion():
    assert twin_confusion(["g1", "t1"], ["t1", "t2"]) is True
    assert twin_confusion(["g1", "g2"], ["t1"]) is False
    assert twin_confusion(["g1", "g2"], []) is None
    rate, n = mean_ignore_none([True, False, None, True])
    assert rate == pytest.approx(2 / 3) and n == 3


def test_ceiling_counts_alternate_sets():
    assert any_valid_set_within([["g1", "g2"], ["g1", "a2"]], ["g1", "a2", "x"])
    assert not any_valid_set_within([["g1", "g2"]], ["g1", "x"])
