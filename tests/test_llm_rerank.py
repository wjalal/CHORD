import pytest

from chord.schemas import PublicQuestion
from chord.selection.llm_rerank import build_prompt, describe, parse_reply, selection_record

IDS = ["c_a", "c_b", "c_c", "c_d"]
OCR = {"c_a": "Female life expectancy at birth\nYear\nSpain", "c_b": "Male life expectancy (index, 2016 = 100)",
       "c_c": "Life expectancy at birth, total", "c_d": "Male life expectancy at birth (years)\nSpain"}
Q = PublicQuestion("q1", "In 2020, how large was the female-minus-male gap in life expectancy for Spain?")


def test_prompt_numbers_candidates_in_rank_order_and_states_the_size_rule():
    p = build_prompt(Q, IDS, OCR, max_size=2)
    assert Q.question in p and "exactly 2" in p
    assert p.index("[1] Female life expectancy at birth / Year / Spain") < p.index("[4] Male life expectancy at birth")
    assert "2 or 3" in build_prompt(Q, IDS, OCR, max_size=3)
    assert describe("x" * 500, max_chars=10) == "x" * 10 + " ..."


def test_prompt_rejects_private_question_records():
    class Private:
        question_id, question, gold_chart_ids = "q1", "text", ["c_a"]

    with pytest.raises(TypeError):
        build_prompt(Private(), IDS, OCR, max_size=2)


def test_parse_reply_maps_indices_dedupes_truncates_and_pads():
    assert parse_reply("1, 4", IDS, max_size=2) == (["c_a", "c_d"], False)
    assert parse_reply("Charts 4 and 4 and 1.", IDS, max_size=2) == (["c_d", "c_a"], False)
    assert parse_reply("1, 2, 4", IDS, max_size=2) == (["c_a", "c_b"], False)   # extra dropped
    assert parse_reply("1, 2, 4", IDS, max_size=3) == (["c_a", "c_b", "c_d"], False)
    assert parse_reply("9", IDS, max_size=2) == (["c_a", "c_b"], True)            # out of range -> pad
    assert parse_reply("3", IDS, max_size=2) == (["c_c", "c_a"], True)            # one valid -> pad


def test_selection_record_orders_by_rank_and_keeps_the_raw_reply():
    rec = selection_record(Q, "llm", IDS, "4, 1", max_size=2, latency_ms=5.0)
    assert rec.selected_chart_ids == ["c_a", "c_d"] and rec.candidate_ids == IDS
    assert rec.score_components == {"reply": "4, 1", "fallback": False, "set_size": 2}


def test_v2_prompt_and_answer_line_parsing():
    p1, p2 = build_prompt(Q, IDS, OCR, 2, version="v1"), build_prompt(Q, IDS, OCR, 2, version="v2")
    assert p1.endswith("separated by commas, for example: 3, 7") and "'Answer: 3, 7'" in p2
    reasoning = "1. One chart shows female values (chart 1).\n2. Chart 3 is a total.\nAnswer: 1, 4"
    assert parse_reply(reasoning, IDS, max_size=2, version="v2") == (["c_a", "c_d"], False)
    # only the last Answer line counts; no Answer line at all is a fallback
    assert parse_reply("Answer: 2\nanswer: 4, 1", IDS, max_size=2, version="v2") == (["c_d", "c_a"], False)
    assert parse_reply("Charts 1 and 4 work.", IDS, max_size=2, version="v2") == (["c_a", "c_b"], True)


def test_v3_is_v2_with_a_size_neutral_three_chart_rule():
    v2, v3 = build_prompt(Q, IDS, OCR, 3, version="v2"), build_prompt(Q, IDS, OCR, 3, version="v3")
    assert "use 3 only when no 2 charts are enough" in v2 and "use 3 only when" not in v3
    assert "some questions need three charts" in v3 and "'Answer: 3, 7'" in v3
    assert build_prompt(Q, IDS, OCR, 2, version="v3") == build_prompt(Q, IDS, OCR, 2, version="v2")
    assert parse_reply("Chart 1 and 2.\nAnswer: 4, 1, 2", IDS, max_size=3, version="v3") == (["c_d", "c_a", "c_b"], False)


def test_v4_states_entity_coverage_and_drops_smallest_set():
    v4 = build_prompt(Q, IDS, OCR, 3, version="v4")
    assert "smallest set" not in v4 and "covers only the countries named in its text" in v4
    assert "some questions need three charts" in v4 and "'Answer: 3, 7'" in v4
    assert "smallest set" in build_prompt(Q, IDS, OCR, 3, version="v3")
    assert parse_reply("Answer: 2, 4, 1", IDS, max_size=3, version="v4") == (["c_b", "c_d", "c_a"], False)
