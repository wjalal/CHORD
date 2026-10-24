from chord.evaluation.table_reader import answer, chart_role, parse_question, unit_factor
from chord.retrieval.derender import parse_deplot

FEMALE = ("TITLE | Female life expectancy at birth, 2016–2020<0x0A>Year | Spain | Gambia, The"
          "<0x0A>2016 | 85.0 | 63.0<0x0A>'20 | 86.0 | 64.0")
MALE_T = "TITLE | <0x0A>Male life expectancy | 2016 | 2020<0x0A>Spain | 80.0 | 80.5<0x0A>Gambia, The | 60.0 | 60.2"


def test_parse_deplot_both_orientations_and_year_formats():
    f = parse_deplot(FEMALE)
    assert f["title"].startswith("Female") and f["series"]["Gambia, The"] == {2016: 63.0, 2020: 64.0}
    m = parse_deplot(MALE_T)  # transposed: years in the header row
    assert m["series"]["Spain"] == {2016: 80.0, 2020: 80.5}


def test_parse_deplot_skips_lone_axis_label_and_outer_pipes():
    lone = "TITLE |  <0x0A> Year<0x0A>Year | Namibia | Morocco <0x0A> 2016 | 24.50 | 11.41 <0x0A> '20 | 19.1 | 12.1"
    assert parse_deplot(lone)["series"] == {"Namibia": {2016: 24.5, 2020: 19.1}, "Morocco": {2016: 11.41, 2020: 12.1}}
    vlm = "| TITLE | Male rate |\n| Year | Namibia |\n| 2016 | 21.8 |\n| 2020 | 22.5 |"
    t = parse_deplot(vlm)
    assert t["title"] == "Male rate" and t["series"] == {"Namibia": {2016: 21.8, 2020: 22.5}}


def test_roles_and_units_from_visible_text():
    assert chart_role("Female unemployment rate (%)") == "female"
    assert chart_role("Average years of schooling among women") == "female"
    assert chart_role("Male life expectancy (months)") == "male"
    assert chart_role("Life expectancy at birth, total") is None
    assert unit_factor("Male life expectancy at birth (months)") == 1 / 12
    assert unit_factor("Female rate (fraction)") == 100.0


def test_question_parsing():
    p = parse_question("Which country among Spain and Gambia, The had the largest female-minus-male "
                       "gap in life expectancy at birth in 2020?")
    assert p == {"op": "argmax_entity", "inner_op": "difference", "year": 2020, "a": "female", "b": "male"}
    p = parse_question("Between 2016 and 2020, did female or male life expectancy at birth in Spain "
                       "grow by a larger percentage?")
    assert p["op"] == "relative_change_compare" and (p["start"], p["end"]) == (2016, 2020)


def test_answer_end_to_end_and_unanswerable_evidence():
    q = ("Which country among Spain and Gambia, The had the largest female-minus-male gap in "
         "life expectancy at birth in 2020?")
    ok = answer(q, [FEMALE, MALE_T], ["Female life expectancy (years)", "Male life expectancy (years)"])
    assert ok["answer"] == "spain" and ok["roles"] == ["female", "male"]  # 5.5 vs 3.8
    same = answer(q, [FEMALE, FEMALE], ["Female life expectancy", "Female life expectancy"])
    assert same["answer"] == ""  # two charts of one measure cannot answer
