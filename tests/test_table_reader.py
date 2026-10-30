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


def test_merge_tables_averages_shared_cells_and_keeps_the_rest():
    from chord.retrieval.derender import merge_tables

    vlm = "| TITLE | Female rate |\n| Year | Namibia | Chad |\n| 2016 | 20.0 | 5.0 |\n| 2020 | 22.0 | 6.0 |"
    dep = "TITLE | <0x0A>Year | namibia | Niger<0x0A>2016 | 21.0 | 1.0<0x0A>2018 | 23.0 | 2.0"
    t = parse_deplot(merge_tables(vlm, dep))
    assert t["title"] == "Female rate"
    assert t["series"]["Namibia"] == {2016: 20.5, 2018: 23.0, 2020: 22.0}
    assert t["series"]["Chad"] == {2016: 5.0, 2020: 6.0} and t["series"]["Niger"] == {2016: 1.0, 2018: 2.0}


def test_vlm_table_variants_get_their_own_cache_key_and_base_keeps_its_own():
    from chord.retrieval.derender import TABLE_PROMPTS, VLMTableTranscriber
    from chord.retrieval.ocr_optional import cache_key

    def make(variant, scale):  # no model load: only the fields info() reads
        t = VLMTableTranscriber.__new__(VLMTableTranscriber)
        t.model_id, t.revision, t.max_new_tokens, t.device = "Qwen/Qwen2.5-VL-7B-Instruct", "abc", 384, "cpu"
        t.prompt, t.image_scale = TABLE_PROMPTS[variant], scale
        return t.info()

    base = make("base", 1.0)
    legacy = {k: base[k] for k in ("model_id", "revision", "prompt_hash", "max_new_tokens")}
    assert cache_key(base) == cache_key(legacy)  # existing vlm_table caches stay valid
    keys = {cache_key(make(v, s)) for v in ("base", "precise") for s in (1.0, 2.0)}
    assert len(keys) == 4


def test_change_charts_are_read_as_an_index_only_when_asked():
    q = "Did the female or the male rate in Spain grow by a larger percentage between 2016 and 2020?"
    fem_change = "| TITLE | Change in female rate |\n| Year | Spain |\n| 2016 | 0.0 |\n| 2020 | 10.0 |"  # +10%
    male_level = "| TITLE | Male rate |\n| Year | Spain |\n| 2016 | 50.0 |\n| 2020 | 52.5 |"  # +5%
    ocr = ["Change in female rate", "Male rate"]
    assert answer(q, [fem_change, male_level], ocr)["answer"] == ""  # frozen reader: division by the 0 at the start
    assert answer(q, [fem_change, male_level], ocr, change_charts=True)["answer"] == "female"
    male_more = male_level.replace("52.5", "60.0")  # +20%
    assert answer(q, [fem_change, male_more], ocr, change_charts=True)["answer"] == "male"


def test_parse_deplot_reads_a_single_year_table_under_an_empty_year_header():
    t = parse_deplot("TITLE | Share of female workers in informal employment 2020\nYear | \nPalestine | 35\nSlovakia | 2.5")
    assert t["series"] == {"Palestine": {2020: 35.0}, "Slovakia": {2020: 2.5}}
    two_years = parse_deplot("TITLE | Female rate 2016 to 2020\nYear | \nPeru | 7\nChad | 3")  # year ambiguous
    assert 2016 not in two_years["series"].get("Peru", {}) and 2020 not in two_years["series"].get("Peru", {})
