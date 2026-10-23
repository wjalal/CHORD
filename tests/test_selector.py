from chord.evaluation.evaluate import evaluate_question
from chord.programs.oracle import judge_evidence_set, validate_alignment
from chord.selection.oracle_selector import OracleCompatibilityScorer
from chord.selection.pair_search import select_evidence


class ConstantScorer:
    """A 'learned' scorer that blindly trusts one pair."""

    name = "constant"

    def __init__(self, favourite):
        self.favourite = set(favourite)

    def score_pairs(self, question, operation, pairs):
        return [1.0 if set(p) == self.favourite else 0.0 for p in pairs]


def _first_trap_question(ds, mutation):
    for q in ds.questions:
        for t in q.adversarial_chart_ids:
            if ds.store.chart(t).mutation == mutation:
                return q, t
    raise AssertionError(f"no question with a {mutation} trap")


def test_gold_candidate_ceiling(built_fixture):
    """With gold absent from top-K, even the oracle selector cannot return it."""
    _, _, ds = built_fixture
    q = ds.questions[0]
    oracle = OracleCompatibilityScorer(ds.store, ds.questions_by_id(),
                                       i_understand_this_is_an_upper_bound=True)
    pool = [c for c in ds.store.charts if c not in q.gold_chart_ids][:10]
    cands = [(c, 1.0 - k * 0.01) for k, c in enumerate(pool)]
    sel = select_evidence(q.to_public(), cands, oracle)
    assert set(sel.selected_chart_ids) <= set(pool)
    assert not set(q.gold_chart_ids) & set(sel.selected_chart_ids)
    row = evaluate_question(q, cands, sel, ds.store)
    if not row["any_valid_set_in_pool"]:
        assert row["failure_category"] == "candidate_retrieval_failure"
        assert not row["strict_composable_success"]


def test_strict_composability_wrong_year_fails_despite_high_edge_score(built_fixture):
    _, _, ds = built_fixture
    q, trap = _first_trap_question(ds, "time_slice")
    parent = ds.store.chart(trap).counterfactual_of
    other = next(g for g in q.gold_chart_ids if g != parent)
    cands = [(trap, 1.0), (other, 0.9), (parent, 0.1)]
    sel = select_evidence(q.to_public(), cands, ConstantScorer([trap, other]))
    assert set(sel.selected_chart_ids) == {trap, other}
    assert sel.pair_compatibility == 1.0
    judgment = judge_evidence_set(q, sel.selected_chart_ids, ds.store)
    assert not judgment["strict_success"]
    assert "missing_required_year" in judgment["reason_codes"]
    row = evaluate_question(q, cands, sel, ds.store)
    assert row["twin_confusion"] is True
    assert row["failure_category"] == "invalid_twin_preferred"


def test_oracle_selector_avoids_twin_in_same_pool(built_fixture):
    _, _, ds = built_fixture
    q, trap = _first_trap_question(ds, "time_slice")
    parent = ds.store.chart(trap).counterfactual_of
    other = next(g for g in q.gold_chart_ids if g != parent)
    # A low-relevance distractor keeps min-max normalization from pinning the parent at 0.
    filler = next(c for c, p in ds.store.charts.items() if p.lineage_group != q.lineage_group)
    cands = [(trap, 1.0), (other, 0.9), (parent, 0.8), (filler, 0.0)]
    oracle = OracleCompatibilityScorer(ds.store, ds.questions_by_id(),
                                       i_understand_this_is_an_upper_bound=True)
    sel = select_evidence(q.to_public(), cands, oracle)
    assert set(sel.selected_chart_ids) == {parent, other}
    independent = select_evidence(q.to_public(), cands, None)
    assert set(independent.selected_chart_ids) == {trap, other}


def test_pair_symmetry(built_fixture):
    _, _, ds = built_fixture
    store = ds.store
    for q in ds.questions[:10]:
        a, b = q.gold_chart_ids
        v1 = validate_alignment(q, store.chart(a), store.chart(b), store)
        v2 = validate_alignment(q, store.chart(b), store.chart(a), store)
        assert v1.status == v2.status == "valid"
        # Directional plans keep measure roles, independent of argument order.
        assert v1.role_assignment == v2.role_assignment == {"a": a, "b": b}
        assert v1.computed_answer == v2.computed_answer


def test_abstention_when_no_pair_passes(built_fixture):
    from chord.selection.pair_search import SelectionWeights

    _, _, ds = built_fixture
    q = ds.questions[0]
    cands = [(c, 0.5) for c in list(ds.store.charts)[:4]]
    sel = select_evidence(q.to_public(), cands, ConstantScorer(["none", "none2"]),
                          weights=SelectionWeights(abstain_below=0.5))
    assert sel.abstained and sel.selected_chart_ids == []
