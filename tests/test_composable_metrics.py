"""Composable Recall@k and Alignment-F1 (chord.evaluation.composable)."""

from chord.evaluation.composable import Acceptor, alignment_f1, composable_at_k, reference_cells, twin_corruptions
from chord.programs.questions import generate_family_questions
from tests.helpers import store_from_family


def _question_with_twin(families):
    for fam in families:
        store, orig, _ = store_from_family(fam)
        qs, _, _ = generate_family_questions(fam, "train", orig, store, seed=42)
        for q in qs:
            twins = [t for t in q.adversarial_chart_ids if store.chart(t).in_corpus]
            if twins and twin_corruptions(q, list(q.gold_chart_ids), set(twins), store):
                return q, store, twins
    raise AssertionError("no fixture question with a planted invalid twin")


def test_accept_all_is_not_composable_when_a_twin_is_retrieved(families):
    q, store, twins = _question_with_twin(families)
    gold = list(q.gold_chart_ids)
    pq, op = q.to_public(), q.operation
    with_twin = gold + twins
    r = composable_at_k(q, pq, op, with_twin, Acceptor("all"), len(with_twin), store)
    assert r["perfect_recall"] and r["accept_only"] and not r["composable"]
    r = composable_at_k(q, pq, op, with_twin, Acceptor("oracle", store=store), len(with_twin), store)
    assert r["composable"]
    # the twin outside the first k does not count against the relevance-only selector
    assert composable_at_k(q, pq, op, with_twin, Acceptor("all"), len(gold), store)["composable"]
    r = composable_at_k(q, pq, op, twins + gold, Acceptor("oracle", store=store), 1, store)
    assert not r["perfect_recall"] and not r["composable"] and r["recall"] < 1


def test_alignment_f1_rewards_gold_suppliers_and_penalises_twins(families):
    q, store, twins = _question_with_twin(families)
    ref = reference_cells(q, store)
    labels = {}
    for cid in store.charts:
        t = store.table(cid)
        labels.update(dict(zip(t["entity_id"], t["entity_label"])))
    gold_cells = []
    for g in q.gold_chart_ids:
        t = store.table(g)
        for e, y, m in zip(t["entity_id"], t["year"].astype(int), t["measure_id"]):
            for r, rm in zip(("a", "b"), q.requested_measures):
                if (r, e, y) in ref and m == rm:
                    gold_cells.append([r, labels[e], y, g])
    perfect = alignment_f1(q, {"cells": gold_cells}, store, labels)
    assert perfect["planned"] and perfect["f1"] == 1.0
    assert alignment_f1(q, None, store, labels) == {"planned": False, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    swapped = [[r, lab, y, twins[0]] for r, lab, y, _ in gold_cells]  # every cell read from a planted twin
    assert alignment_f1(q, {"cells": swapped}, store, labels)["f1"] < 1.0


def test_alignment_f1_matches_a_differently_spelled_entity_name(families):
    q, store, _ = _question_with_twin(families)
    ref = reference_cells(q, store)
    labels = {}
    for cid in store.charts:
        t = store.table(cid)
        labels.update(dict(zip(t["entity_id"], t["entity_label"])))
    cells = []
    for g in q.gold_chart_ids:
        t = store.table(g)
        for e, y, m in zip(t["entity_id"], t["year"].astype(int), t["measure_id"]):
            for r, rm in zip(("a", "b"), q.requested_measures):
                if (r, e, y) in ref and m == rm:
                    cells.append([r, labels[e] + "s", y, g])  # one extra letter
    assert alignment_f1(q, {"cells": cells}, store, labels)["f1"] == 1.0
    garbled = [[r, "zzzz", y, g] for r, _, y, g in cells]
    assert alignment_f1(q, {"cells": garbled}, store, labels)["f1"] == 0.0
