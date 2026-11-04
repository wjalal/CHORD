import pytest

from chord.evaluation.answer_parse import build_prompt, parse_reply
from chord.evaluation.table_reader import answer


def test_parse_reply_maps_every_letter_to_a_reader_program():
    q = "Between 2016 and 2020, did women or men see the bigger proportional rise?"
    assert parse_reply("C", q) == {"op": "relative_change_compare", "start": 2016, "end": 2020, "a": "female", "b": "male"}
    q = "In 2020, how far apart were men and women?"
    assert parse_reply("B.", q) == {"op": "scalar", "inner_op": "difference", "year": 2020, "a": "male", "b": "female"}
    assert parse_reply("A", q)["op"] == "compare_greater"
    assert parse_reply("D", q) == {"op": "argmax_entity", "inner_op": "difference", "year": 2020, "a": "male", "b": "female"}
    assert parse_reply("E", q)["op"] == "argmin_entity"
    assert parse_reply("F", q)["inner_op"] == "ratio" and parse_reply("G", q)["op"] == "argmin_entity"


def test_parse_reply_rejects_unusable_replies():
    assert parse_reply("I think it is a comparison.", "In 2020, who was higher?") is None
    assert parse_reply("A", "Who was higher?") is None  # no year in the question


def test_first_group_handles_female_containing_male():
    assert parse_reply("A", "In 2020, was the female rate above the male rate?")["a"] == "female"
    assert parse_reply("A", "In 2020, were men above women?")["a"] == "male"


def test_build_prompt_accepts_only_public_questions():
    with pytest.raises(TypeError):
        build_prompt("a string")


def test_answer_uses_the_given_program_instead_of_the_wording_patterns():
    fem = "| TITLE | Female rate |\n| Year | Spain |\n| 2016 | 50.0 |\n| 2020 | 55.0 |"  # +10%
    male = "| TITLE | Male rate |\n| Year | Spain |\n| 2016 | 60.0 |\n| 2020 | 60.0 |"  # 0%, but higher level
    q = "In Spain from 2016 to 2020, which group's figure climbed more steeply in relative terms?"
    ocr = ["Female rate", "Male rate"]
    assert answer(q, [fem, male], ocr)["answer"] == "male"  # the patterns read a level comparison in 2020
    prog = {"op": "relative_change_compare", "start": 2016, "end": 2020, "a": "female", "b": "male"}
    assert answer(q, [fem, male], ocr, program=prog)["answer"] == "female"
