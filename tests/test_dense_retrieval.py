"""Retrieval training targets and reciprocal-rank fusion (CPU; no model download)."""

import torch

from chord.retrieval.base import Retriever
from chord.retrieval.fusion import RRFRetriever
from chord.retrieval.train_dense import evidence_targets, valid_set_recall


class _Fixed(Retriever):
    def __init__(self, name, order):
        super().__init__()
        self.name, self.order = name, order

    def retrieve(self, question_text, k):
        return [(c, 1.0 - i / 100) for i, c in enumerate(self.order)][:k]


def test_rrf_rewards_agreement_and_breaks_ties_by_id():
    r = RRFRetriever([_Fixed("a", ["x", "y", "z"]), _Fixed("b", ["y", "x", "w"])], k0=60)
    r.corpus = object()  # parts are pre-fit; retrieval never touches the corpus here
    top = [c for c, _ in r.retrieve("q", 4)]
    assert top[:2] == ["x", "y"]  # equal fused scores -> chart id order
    assert set(top[2:]) == {"z", "w"}


def test_evidence_targets_positives_are_union_of_valid_minimal_sets():
    rows = [{"question_id": "q", "charts": ["f", "m1", "m2"], "label": 1},
            {"question_id": "q", "charts": ["f", "m1"], "label": 0},
            {"question_id": "q", "charts": ["f", "twin"], "label": 0},
            {"question_id": "q", "charts": ["f", "full"], "label": 1}]
    pos, sets, hard = evidence_targets(rows)
    assert pos["q"] == ["f", "full", "m1", "m2"]
    assert hard["q"] == ["twin"]
    assert frozenset(["f", "m1", "m2"]) in sets["q"]


def test_valid_set_recall_needs_a_whole_set_in_topk():
    ids = ["f", "m1", "m2", "x"]
    charts = torch.eye(4)
    q = torch.tensor([[0.9, 0.8, 0.1, 0.7]])  # top-3: f, m1, x  (m2 missing)
    sets = {"q": [frozenset(["f", "m1", "m2"])]}
    m = valid_set_recall(charts, q, ids, ["q"], sets, 3)
    assert m["valid_set_in_topk"] == 0.0 and abs(m["positive_chart_recall"] - 2 / 3) < 1e-9
    assert valid_set_recall(charts, q, ids, ["q"], sets, 4)["valid_set_in_topk"] == 1.0


def test_entity_decomposition_adds_one_subquery_per_mention():
    from chord.compatibility.set_model import EntityCoverage
    from chord.retrieval.fusion import EntityDecomposedRetriever

    cov = EntityCoverage({"a": "Female rate\nGuinea\nEquatorial Guinea\nChad"})
    r = EntityDecomposedRetriever(_Fixed("b", []), cov)
    subs = r.subqueries("Which of Guinea, Equatorial Guinea and Chad was highest?")
    assert len(subs) == 4
    assert "Chad" in subs[3] and "Guinea" not in subs[3]
    assert "Equatorial Guinea" in subs[2] and "Chad" not in subs[2]
    assert r.subqueries("How large was the gap for Chad?") == ["How large was the gap for Chad?"]
