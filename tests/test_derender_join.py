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
