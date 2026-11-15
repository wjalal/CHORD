"""Question-conditioned chart reading (chord.evaluation.targeted_read)."""

import pytest

from chord.evaluation.targeted_read import build_prompt, named_series, needed_years, to_table
from chord.retrieval.derender import parse_deplot
from chord.schemas import PublicQuestion

Q = PublicQuestion("q1", "Between 2011 and 2020, did female or male labor force participation rate in Guinea grow by "
                         "a larger percentage?")
FULL = "TITLE | Female rate\nYear | Guinea | Guinea-Bissau | Equatorial Guinea\n2011 | 52 | 60 | 70\n2020 | 42 | 61 | 71"


def test_needed_years_follow_the_program_then_the_text():
    assert needed_years(Q.question, {"op": "relative_change_compare", "start": 2011, "end": 2020}) == [2011, 2020]
    assert needed_years(Q.question, {"op": "scalar", "year": 2020}) == [2020]
    assert needed_years(Q.question, None) == [2011, 2020]
    assert needed_years("In 2019, which country had the largest gap?", None) == [2019]


def test_named_series_are_the_chart_labels_the_question_mentions():
    assert named_series(Q.question, FULL, "Female rate\nGuinea\nGuinea-Bissau") == ["Guinea"]
    q = "In 2020, which of Equatorial Guinea and Guinea-Bissau had the larger gap?"
    assert named_series(q, FULL, "") == ["Equatorial Guinea", "Guinea-Bissau"]  # not the "Guinea" inside them


def test_prompt_names_the_series_and_years_or_falls_back_to_the_question():
    p = build_prompt(Q, ["Guinea"], [2011, 2020])
    assert "Countries: Guinea" in p and "2011, 2020" in p and Q.question not in p
    assert Q.question in build_prompt(Q, [], [2020])
    with pytest.raises(TypeError):
        build_prompt(object(), ["Guinea"], [2020])


def test_line_replies_become_a_table_the_reader_parses():
    reply = "Guinea | 2011 | 52.1\n**guinea** | 2020 | 41,9\nnoise line\nGhana | 2020 | 80"
    assert parse_deplot(to_table(reply, ["Guinea"]))["series"] == {"Guinea": {2011: 52.1, 2020: 41.9}}  # not Ghana
    two = to_table("Spain | 2020 | 1\nChad | 2020 | 2\nPeru | 2020 | 3", ["Spain", "Chad"])
    assert parse_deplot(two)["series"] == {"Spain": {2020: 1.0}, "Chad": {2020: 2.0}}
    near = to_table("Saint Vincent & the Grenadines | 2020 | 45", ["Saint Vincent and the Grenadines"])
    assert parse_deplot(near)["series"] == {"Saint Vincent and the Grenadines": {2020: 45.0}}
    assert parse_deplot(to_table("Peru | 2020 | 1,234", ["Peru"]))["series"] == {"Peru": {2020: 1234.0}}
