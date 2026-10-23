import pytest

from chord.programs.execute import ExecutionError, execute
from chord.programs.questions import TEMPLATES, FactoryConfig, generate_family_questions
from chord.programs.taxonomy import parse_operation
from chord.schemas import QuestionRecord, from_dict, to_dict
from tests.helpers import store_from_family


def _gold_tables(store, orig):
    return {"a": store.table(orig["a"]), "b": store.table(orig["b"])}


def _value(t, entity, year):
    return float(t[(t["entity_id"] == entity) & (t["year"] == year)]["value"].iloc[0])


def test_executable_question_answer_computed_from_rows(families):
    fam = families[0]
    store, orig, _ = store_from_family(fam)
    tables = _gold_tables(store, orig)
    ents = [e for e, _ in fam.entities]
    measures = [fam.template.measure_a, fam.template.measure_b]
    res = execute({"op": "argmax_entity", "inner_op": "difference", "year": 2020, "entities": ents},
                  measures, tables, "difference_ratio")
    gaps = {e: _value(tables["a"], e, 2020) - _value(tables["b"], e, 2020) for e in ents}
    assert res.answer == max(gaps, key=gaps.get)
    # Change the data, and the answer follows the data (it is not copied from a template).
    loser = min(gaps, key=gaps.get)
    t = tables["a"].copy()
    t.loc[(t["entity_id"] == loser) & (t["year"] == 2020), "value"] += 100
    res2 = execute({"op": "argmax_entity", "inner_op": "difference", "year": 2020, "entities": ents},
                   measures, {"a": t, "b": tables["b"]}, "difference_ratio")
    assert res2.answer == loser


def test_scalar_and_unit_conversion(families):
    fam = families[1]  # female percent, male fraction -> difference in percentage points
    store, orig, _ = store_from_family(fam)
    tables = _gold_tables(store, orig)
    e = fam.entities[0][0]
    measures = [fam.template.measure_a, fam.template.measure_b]
    res = execute({"op": "scalar", "inner_op": "difference", "year": 2020, "entity": e,
                   "decimals": 2}, measures, tables, "difference_ratio")
    expected = _value(tables["a"], e, 2020) - 100 * _value(tables["b"], e, 2020)
    assert res.answer == pytest.approx(round(expected, 2))


def test_ratio_direction_is_preserved(families):
    fam = families[0]
    store, orig, _ = store_from_family(fam)
    t = _gold_tables(store, orig)
    e = fam.entities[0][0]
    measures = [fam.template.measure_a, fam.template.measure_b]
    prog = {"op": "scalar", "inner_op": "ratio", "year": 2020, "entity": e, "decimals": 4}
    forward = execute(prog, measures, t, "difference_ratio").answer
    backward = execute(prog, measures[::-1], {"a": t["b"], "b": t["a"]}, "difference_ratio").answer
    assert forward > 1 > backward
    assert forward == pytest.approx(1 / backward, rel=1e-3)


def test_trend_requires_complete_window(families):
    fam = families[0]
    store, orig, twins = store_from_family(fam)
    e = fam.entities[0][0]
    measures = [fam.template.measure_a, fam.template.measure_b]
    prog = {"op": "relative_change_compare", "entity": e, "start": 2016, "end": 2020}
    with pytest.raises(ExecutionError):
        execute(prog, measures, {"a": store.table(orig["a"]),
                                 "b": store.table(twins[("b", "time_slice")])}, "trend_alignment")


def test_level_operation_rejects_index_normalized(families):
    fam = families[0]
    store, orig, twins = store_from_family(fam)
    e = fam.entities[0][0]
    measures = [fam.template.measure_a, fam.template.measure_b]
    with pytest.raises(ExecutionError, match="normalization"):
        execute({"op": "compare_greater", "year": 2020, "entity": e}, measures,
                {"a": store.table(orig["a"]), "b": store.table(twins[("b", "index_normalize")])},
                "aligned_comparison")


@pytest.mark.parametrize("template_id", sorted(TEMPLATES))
def test_parser_recognizes_every_template(families, template_id):
    expected = {"argmax_difference": "difference_ratio", "argmin_difference": "difference_ratio",
                "argmax_ratio": "difference_ratio", "scalar_difference": "difference_ratio",
                "compare_greater": "aligned_comparison",
                "relative_change_compare": "trend_alignment"}[template_id]
    fields = {"a": "female", "b": "male", "topic": "life expectancy at birth", "unit": "years",
              "ents": "A, B and C", "ent": "A", "year": 2020, "start": 2016, "end": 2020}
    for text in TEMPLATES[template_id]:
        assert parse_operation(text.format(**fields)) == expected, text


def test_factory_accepts_round_trippable_questions(families):
    fam = families[0]
    store, orig, _ = store_from_family(fam)
    acc, rej, labels = generate_family_questions(fam, "train", orig, store, seed=42)
    assert len(acc) >= 6
    for q in acc:
        again = from_dict(QuestionRecord, to_dict(q))
        assert again == q
        assert q.adversarial_chart_ids, "time-slice twin must be an invalid trap for every question"
        assert parse_operation(q.question) == q.operation
    assert {lab.label for lab in labels} >= {"valid", "invalid"}


def test_ties_and_rounding_sensitive_answers_rejected(families):
    fam = families[0]
    store, orig, _ = store_from_family(fam)
    strict = FactoryConfig(min_level_margin={"duration": 1e9, "ratio": 1e9,
                                             "currency_per_capita": 1e9},
                           min_ratio_margin=1e9, min_trend_margin=1e9, min_rounding_margin=1.0)
    acc, rej, _ = generate_family_questions(fam, "train", orig, store, seed=42, cfg=strict)
    assert acc == []
    assert {r["reason"] for r in rej} == {"tie_or_rounding_sensitive"}


def test_alternate_evidence_recorded(families):
    """The log-axis/bar variants of the female chart plus the male chart are also sufficient."""
    fam = families[0]
    store, orig, twins = store_from_family(fam)
    acc, _, _ = generate_family_questions(fam, "train", orig, store, seed=42)
    log_twin = twins[("a", "log_display")]
    for q in acc:
        assert sorted([log_twin, orig["b"]]) in [sorted(s) for s in q.alternate_evidence_sets]
        assert log_twin in q.valid_lookalike_chart_ids
