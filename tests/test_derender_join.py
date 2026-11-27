import pytest

from chord.schemas import PublicQuestion
from chord.selection.derender_join import DerenderJoinScorer, chart_schema
from chord.selection.set_search import select_set


def _table(title, rows, years=(2016, 2020)):
    head = "Year | " + " | ".join(lab for lab, _ in rows)
    body = [f"{y} | " + " | ".join(f"{vals[i]:g}" for _, vals in rows) for i, y in enumerate(years)]
    return "\n".join([f"TITLE | {title}", head] + body)


ENTS = [("Spain", (85.0, 86.0)), ("Isle of Man", (83.0, 84.0)), ("Chad", (55.0, 56.0))]
CHARTS = {  # chart id -> (OCR transcript, derendered table)
    "f": ("Female life expectancy at birth, 2016-2020\nYear\nSpain\nIsle of Man\nChad",
          _table("Female life expectancy at birth", ENTS)),
    "m": ("Male life expectancy at birth (years)\nIsle of Man\nSpain\nChad",
          _table("Male life expectancy at birth", [(e, (v[0] - 4, v[1] - 4)) for e, v in ENTS])),
    "m_idx": ("Male life expectancy at birth (index, 2016 = 100)\nSpain\nIsle of Man\nChad",
              _table("", [(e, (100.0, 101.0)) for e, _ in ENTS])),
    "m_part0": ("Male life expectancy at birth, 2016-2020\nSpain\nIsle of Man",
                _table("", [(e, v) for e, v in ENTS[:2]])),
    "m_part1": ("Male life expectancy at birth, 2016-2020\nChad", _table("", ENTS[2:])),
    "m_short": ("Male life expectancy at birth, 2016-2018\nSpain\nIsle of Man\nChad",
                _table("", [(e, (v[0], v[1])) for e, v in ENTS], years=(2016, 2018))),
    "total": ("Life expectancy at birth, total, 2016-2020\nYear\nSpain\nIsle of Man\nChad",
              _table("Life expectancy at birth, total", ENTS)),
    "f_unemp": ("Female unemployment rate (%)\nSpain\nIsle of Man\nChad",
                _table("", [(e, (5.0, 6.0)) for e, _ in ENTS])),
}
SCORER = DerenderJoinScorer({c: o for c, (o, _) in CHARTS.items()}, {c: d for c, (_, d) in CHARTS.items()})
GAP = PublicQuestion("q1", "In 2020, how large was the female-minus-male gap in life expectancy at birth "
                           "for Isle of Man, in years?")
ARGMAX = PublicQuestion("q2", "In 2020, which of Spain, Isle of Man and Chad showed the biggest difference "
                              "between female and male life expectancy at birth (female minus male)?")
TREND = PublicQuestion("q3", "Between 2016 and 2020, did female or male life expectancy at birth in Spain "
                             "grow by a larger percentage?")


def test_schema_reads_role_from_title_not_from_legend_entries():
    assert chart_schema(*CHARTS["f"]).role == "female"
    assert chart_schema(*CHARTS["total"]).role is None  # legend "Isle of Man" must not make it male
    assert chart_schema(*CHARTS["m_idx"]).indexed and not chart_schema(*CHARTS["m"]).indexed
    assert chart_schema(*CHARTS["f"]).concept == {"life", "expectancy", "birth"}


def test_requirements_find_entities_including_ones_containing_role_words():
    assert SCORER.requirements(GAP)["entities"] == ["isle of man"]
    assert sorted(SCORER.requirements(ARGMAX)["entities"]) == ["chad", "isle of man", "spain"]
    assert SCORER.requirements(TREND)["years"] == [2016, 2020]


def test_pairs_follow_schema_rules():
    pairs = [("f", "m"), ("f", "total"), ("f", "f_unemp"), ("f", "m_idx"), ("f", "m_short"), ("m", "m_part0")]
    assert SCORER.score_pairs(GAP, "difference_ratio", pairs) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # relative change is scale-invariant, so an indexed series joins; a sliced one still lacks 2020
    assert SCORER.score_pairs(TREND, "trend_alignment", [("f", "m_idx"), ("f", "m_short")]) == [1.0, 0.0]
    # ... but an indexed series cannot be unioned with another chart of its role
    assert SCORER.score_sets(TREND, "trend_alignment", [("f", "m_idx", "m_part0")]) == [0.0]


def test_bridge_union_and_minimality():
    sets = [("f", "m_part0"), ("f", "m_part0", "m_part1"), ("f", "m", "m_part1"), ("f", "m")]
    assert SCORER.score_sets(ARGMAX, "difference_ratio", sets) == [0.0, 1.0, 0.75, 1.0]
    # Isle of Man alone is covered by the first part, so the pair joins for the single-entity question
    assert SCORER.score_sets(GAP, "difference_ratio", [("f", "m_part0")]) == [1.0]


def test_selector_picks_a_joinable_set_and_rejects_private_questions():
    cands = [("total", 9.0), ("f", 8.0), ("m_part0", 7.0), ("m_part1", 6.0), ("f_unemp", 5.0)]
    rec = select_set(ARGMAX, cands, SCORER, k=5)
    assert rec.selected_chart_ids == ["f", "m_part0", "m_part1"]
    with pytest.raises(TypeError):
        SCORER.score_sets(object(), "difference_ratio", [("f", "m")])


def test_llm_parse_links_a_paraphrased_measure_and_reads_its_years():
    from chord.selection.question_parse import measure_names, parse_reply

    ocr = {c: o for c, (o, _) in CHARTS.items()}
    measures = [t for _, t in measure_names(ocr, min_charts=1)]
    i = next(n for n, t in enumerate(measures, 1) if t == {"life", "expectancy", "birth"})
    para = PublicQuestion("q9", "From 2016 to 2020, did the expected lifespan of newborn girls or boys in Spain "
                                "rise by more, in percent?")
    plain = DerenderJoinScorer(ocr, {c: d for c, (_, d) in CHARTS.items()})
    assert not plain.joinable(para, ["f", "m"])  # "life expectancy at birth" is not in the question
    parsed = parse_reply(f"measure: {i}\nyears: 2016, 2020\nchange: yes", len(measures))
    assert parsed == {"measure": i, "years": [2016, 2020], "change": True}
    sc = DerenderJoinScorer(ocr, {c: d for c, (_, d) in CHARTS.items()}, parses={para.question: parsed},
                            measures=measures)
    assert sc.joinable(para, ["f", "m"]) and sc.joinable(para, ["f", "m_idx"])  # relative change: index ok
    assert not sc.joinable(para, ["f", "f_unemp"])
    assert parse_reply("measure: 99\nyears: none\nchange: maybe", len(measures)) == \
        {"measure": None, "years": [], "change": None}


def test_posthoc_relative_markers_flag_owid_change_charts_only_when_enabled():
    ocr = "Change in female labor force participation rate 2016 to 2020\n+20%\n+10%\n0%\nFrance\nSpain"
    table = _table("", [("France", (0.0, 5.0)), ("Spain", (0.0, -2.0))])
    assert not chart_schema(ocr, table).indexed
    s = chart_schema(ocr, table, relative_markers=True)
    assert s.indexed and "change" not in s.concept and s.role == "female"
    plain = "Female labor force participation rate 2016 to 2020\n60%\n50%\nFrance\nSpain"
    assert not chart_schema(plain, table, relative_markers=True).indexed


def test_vlm_schema_replaces_ocr_rules_for_role_relative_and_measure():
    from chord.retrieval.derender import parse_schema

    reply = "group: women\nvalues: relative\nmeasure: labor force participation rate\nyears: 2016, 2020"
    assert parse_schema(reply)["role"] == "female"
    assert parse_schema("group: total")["role"] is None and parse_schema("group: men")["role"] == "male"
    v = parse_schema("group: female\nvalues: relative\nmeasure: Labor force participation rate.\nyears: 2016 to 2020")
    assert v == {"role": "female", "relative": True, "measure": "labor force participation rate",
                 "years": [2016, 2020]}
    ocr = "Change in female labor force participation rate 2016 to 2020\n+20%\nFrance\nSpain"
    table = _table("", [("France", (0.0, 5.0)), ("Spain", (0.0, -2.0))])
    s = chart_schema(ocr, table, vlm=v)
    assert s.indexed and s.role == "female" and s.concept == {"labor", "force", "participation", "rate"}
    absolute = chart_schema(ocr, table, vlm={**v, "relative": False, "role": "male"})
    assert not absolute.indexed and absolute.role == "male"


def test_parse_schema_reads_bare_positional_answers():
    from chord.retrieval.derender import parse_schema

    assert parse_schema("male\nrelative\nsurvival rate\n2016 to 2020") == {
        "role": "male", "relative": True, "measure": "survival rate", "years": [2016, 2020]}
    assert parse_schema("total\nabsolute\nlife expectancy\n2016-2020")["role"] is None


def test_parse_schema_reads_prompt_v2_answers():
    from chord.retrieval.derender import parse_schema

    v = parse_schema("group: male\ny-axis: levels\nmeasure: labor force participation rate\nyears: 2016 to 2018")
    assert v == {"role": "male", "relative": False, "measure": "labor force participation rate", "years": [2016, 2018]}
    assert parse_schema("group: female\ny-axis: changes\nmeasure: x\nyears: 2016")["relative"] is True


def test_parse_schema_reads_markdown_answers():
    from chord.retrieval.derender import parse_schema

    v = parse_schema("- **Group**: Male\n- **Y-axis**: Changes\n- **Measure**: Share expected to survive to age 65\n"
                     "- **Years**: 2016 to 2020")
    assert v == {"role": "male", "relative": True, "measure": "share expected to survive to age 65",
                 "years": [2016, 2020]}
    v = parse_schema("1. **Group**: female\n2. **Y-axis**: levels\n3. **Measure**: unemployment rate\n4. **Years**: 2020")
    assert v == {"role": "female", "relative": False, "measure": "unemployment rate", "years": [2020]}


def test_fallback_uses_learned_selection_only_where_the_join_found_nothing_joinable():
    from chord.evaluation.run import fallback_pairs, fallback_selections
    from chord.schemas import SelectionRecord

    def rec(qid, method, sel, compat):
        return SelectionRecord(qid, method, ["a", "b", "c"], sel, {}, compat, None, {}, "unknown", None, False, 1.0)

    join = {"q1": rec("q1", "j", ["a", "b"], 1.0), "q2": rec("q2", "j", ["a", "c"], 0.0),
            "q3": rec("q3", "j", ["b", "c"], None)}
    learned = {q: rec(q, "l", ["c", "b"], 0.4) for q in join}
    out = fallback_selections(join, learned, "fallback__j__l")
    assert out["q1"].selected_chart_ids == ["a", "b"] and not out["q1"].score_components["fallback_used"]
    assert out["q2"].selected_chart_ids == ["c", "b"] and out["q3"].selected_chart_ids == ["c", "b"]
    assert {s.method for s in out.values()} == {"fallback__j__l"}
    names = ["top2", "derender_join_x", "learned_set_s42", "hybrid_learned_set_s42", "learned_pair_best_pair",
             "fallback__derender_join_x__learned_set_s42"]
    assert fallback_pairs(names) == [("derender_join_x", "learned_set_s42")]


def test_cascade_takes_rule_then_vlm_join_then_learned_where_each_join_found_nothing_joinable():
    from chord.evaluation.run import cascade_selections, cascade_triples, hybrid_methods
    from chord.schemas import SelectionRecord

    def rec(qid, method, sel, compat):
        return SelectionRecord(qid, method, ["a", "b", "c"], sel, {}, compat, None, {}, "unknown", None, False, 1.0)

    rule = {"q1": rec("q1", "r", ["a", "b"], 1.0), "q2": rec("q2", "r", ["a", "c"], 0.0),
            "q3": rec("q3", "r", ["b", "c"], 0.0)}
    vlm = {"q1": rec("q1", "v", ["b", "c"], 1.0), "q2": rec("q2", "v", ["b", "a"], 0.5),
           "q3": rec("q3", "v", ["a", "c"], None)}
    learned = {q: rec(q, "l", ["c", "b"], 0.4) for q in rule}
    out = cascade_selections(rule, vlm, learned, "cascade__v__l")
    assert [out[q].selected_chart_ids for q in ("q1", "q2", "q3")] == [["a", "b"], ["b", "a"], ["c", "b"]]
    assert [out[q].score_components["stage"] for q in ("q1", "q2", "q3")] == [0, 1, 2]
    names = ["bm25_derender_join_x", "bm25_derender_join_x_llmparse", "bm25_derender_join_x_llmparse_vlmschema",
             "bm25_derender_join_y_llmparse_vlmschema", "bm25_learned_set_s42",
             "fallback__derender_join_x__learned_set_s42"]
    assert cascade_triples(names) == [("bm25_derender_join_x", "bm25_derender_join_x_llmparse_vlmschema",
                                       "bm25_learned_set_s42")]
    combos = hybrid_methods(names, fallback=False, cascade=True, prefix="bm25_")
    assert combos == [("cascade__derender_join_x_llmparse_vlmschema__learned_set_s42",
                       ["bm25_derender_join_x", "bm25_derender_join_x_llmparse_vlmschema", "bm25_learned_set_s42"])]
    assert len(hybrid_methods(names, fallback=True, cascade=False, prefix="bm25_")) == 4


def test_alignment_plan_assigns_each_required_cell_to_the_member_that_holds_it():
    plan = SCORER.alignment_plan(ARGMAX, ["f", "m_part0", "m_part1"])
    cells = {(r, e, y): c for r, e, y, c in plan["cells"]}
    assert cells == {("female", e, 2020): "f" for e in ("chad", "isle of man", "spain")} | {
        ("male", "spain", 2020): "m_part0", ("male", "isle of man", 2020): "m_part0", ("male", "chad", 2020): "m_part1"}
    trend = {(r, y) for r, _, y, _ in SCORER.alignment_plan(TREND, ["f", "m_short"])["cells"]}
    assert trend == {("female", 2016), ("female", 2020), ("male", 2016), ("male", 2018)}  # sliced: no 2020
    with pytest.raises(TypeError):
        SCORER.alignment_plan(object(), ["f", "m"])


def test_selection_records_carry_the_join_alignment_plan_at_selection_time():
    from chord.selection.pair_search import select_evidence

    cands = [("total", 9.0), ("f", 8.0), ("m_part0", 7.0), ("m_part1", 6.0), ("f_unemp", 5.0)]
    rec = select_set(ARGMAX, cands, SCORER, k=5)
    assert rec.predicted_alignment == SCORER.alignment_plan(ARGMAX, rec.selected_chart_ids)
    pair = select_evidence(GAP, [("total", 9.0), ("f", 8.0), ("m", 7.0)], SCORER, budget=2)
    assert pair.predicted_alignment == SCORER.alignment_plan(GAP, pair.selected_chart_ids)
    assert pair.predicted_alignment["cells"]
    assert select_evidence(GAP, [("f", 8.0), ("m", 7.0)], None, budget=2).predicted_alignment is None
