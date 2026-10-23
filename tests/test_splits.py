from dataclasses import replace

import pytest

from chord.data.fixture import make_fixture_families
from chord.data.split import LeakageError, assign_family_holdout, assign_splits, check_leakage
from chord.programs.questions import generate_family_questions
from chord.provenance import ProvenanceStore
from chord.schemas import PairLabel
from tests.helpers import store_from_family


def _two_replicates(split_b: str):
    """Families 0 and 3 share the life-expectancy template (same concepts, disjoint entities)."""
    fams = make_fixture_families(n_families=4, seed=42)
    a, b = fams[0], fams[3]
    sa, orig_a, _ = store_from_family(a, "train")
    sb, _, _ = store_from_family(b, split_b)
    tables = {**{k: sa.table(k) for k in sa.charts}, **{k: sb.table(k) for k in sb.charts}}
    store = ProvenanceStore(list(sa.charts.values()) + list(sb.charts.values()), tables=tables)
    return a, orig_a, store


def test_pair_labels_stay_in_question_split():
    a, orig_a, store = _two_replicates("test")
    questions, _, labels = generate_family_questions(a, "train", orig_a, store, seed=42)
    assert questions and labels
    assert all(store.chart(c).split == "train" for lab in labels for c in (lab.chart_i, lab.chart_j))
    assert check_leakage(store, questions, labels)["status"] == "pass"


def test_cross_lineage_topical_negatives_within_split():
    a, orig_a, store = _two_replicates("train")
    questions, _, labels = generate_family_questions(a, "train", orig_a, store, seed=42)
    cross = [lab for lab in labels if lab.pair_kind == "cross_lineage_topical"]
    assert cross and all(lab.label == "invalid" for lab in cross)
    assert {"missing_required_entity"} <= {r for lab in cross for r in lab.reason_codes}
    assert len(cross) <= 6 * len(questions)  # sampled, not enumerated (was quadratic)
    for q in questions:  # alternates never come from a lineage with other entities
        assert all(store.chart(c).lineage_group == a.family_id
                   for s in q.alternate_evidence_sets for c in s)


def test_cross_split_pair_label_detected():
    a, orig_a, store = _two_replicates("test")
    other = next(c for c in store.charts.values() if c.split == "test")
    bad = PairLabel("q", orig_a["a"], other.chart_id, "difference_ratio", "invalid", [], [],
                    "cross_lineage_topical", a.family_id, "train")
    with pytest.raises(LeakageError, match="pair label"):
        check_leakage(store, [], [bad])


def test_assign_splits_deterministic_and_order_free():
    groups = [f"g{i:02d}" for i in range(20)]
    a = assign_splits(groups, seed=7)
    b = assign_splits(list(reversed(groups)), seed=7)
    assert a == b
    counts = {s: sum(1 for v in a.values() if v == s) for s in ("train", "dev", "test")}
    assert counts == {"train": 14, "dev": 3, "test": 3}
    assert assign_splits(groups, seed=8) != a


def test_family_holdout_puts_whole_family_in_test():
    groups = [f"wdi_{fam}_g{k:03d}" for fam in ("a", "b", "c") for k in range(10)]
    out = assign_family_holdout(groups, "wdi_c", seed=3)
    assert {g for g, s in out.items() if s == "test"} == {g for g in groups if g.startswith("wdi_c_")}
    assert {out[g] for g in groups if not g.startswith("wdi_c_")} == {"train", "dev"}
    assert out == assign_family_holdout(list(reversed(groups)), "wdi_c", seed=3)
    with pytest.raises(ValueError):
        assign_family_holdout(groups, "wdi_missing", seed=3)


def test_too_few_groups_warns():
    with pytest.warns(UserWarning):
        assert set(assign_splits(["only", "two"], seed=0).values()) == {"train"}


def test_group_splits_keep_lineage_parents_and_twins_together(built_fixture):
    _, summary, ds = built_fixture
    store = ds.store
    by_lineage = {}
    for c in store.charts.values():
        by_lineage.setdefault(c.lineage_group, set()).add(c.split)
        if c.counterfactual_of:
            assert store.chart(c.counterfactual_of).split == c.split
    assert all(len(s) == 1 for s in by_lineage.values())
    assert check_leakage(store, ds.questions)["status"] == "pass"
    assert set(summary["charts_by_split"]) == {"train", "dev", "test"}


def test_leak_detected_when_twin_moves_split(built_fixture):
    _, _, ds = built_fixture
    store = ds.store
    twin = next(c for c in store.charts.values() if c.counterfactual_of)
    other = next(s for s in ("train", "dev", "test") if s != twin.split)
    charts = [replace(c, split=other) if c.chart_id == twin.chart_id else c
              for c in store.charts.values()]
    leaky = ProvenanceStore(charts, data_root=store.data_root)
    with pytest.raises(LeakageError):
        check_leakage(leaky, [])


def test_duplicate_image_across_splits_detected(built_fixture):
    _, _, ds = built_fixture
    store = ds.store
    test_c = next(c for c in store.charts.values() if c.split == "test")
    train_c = next(c for c in store.charts.values() if c.split == "train")
    charts = [replace(c, image_sha256=train_c.image_sha256) if c.chart_id == test_c.chart_id else c
              for c in store.charts.values()]
    with pytest.raises(LeakageError, match="image"):
        check_leakage(ProvenanceStore(charts, data_root=store.data_root), [])
