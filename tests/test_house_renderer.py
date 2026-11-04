from types import SimpleNamespace

import pandas as pd

from chord.data.house_renderer import HouseRenderer, draw, house_title


def _rows(norm="none", ents=(("ESP", "Spain"), ("PER", "Peru"))):
    return pd.DataFrame([{"measure_id": "female_labor_force_participation", "entity_id": e, "entity_label": lab, "year": y,
                          "value": 100.0 + i + y - 2016, "unit": "percent", "normalization": norm,
                          "normalization_base": 2016.0 if norm != "none" else float("nan")}
                         for i, (e, lab) in enumerate(ents) for y in range(2016, 2021)])


def test_titles_reword_the_measure_and_group():
    assert house_title("female_labor_force_participation") == "Labour force participation: women"
    assert house_title("total_unemployment") == "Jobless rate: all adults"
    assert house_title("male_life_expectancy") == "Life expectancy at birth: men"


def test_draw_returns_a_png_and_the_displayed_rows():
    png, f, shown = draw(_rows(), "line", "linear", "k1")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and f["relative_style"] is None and len(shown) == 10
    png, f, shown = draw(_rows(), "grouped_bar", "linear", "k1")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and set(shown["year"]) == {2020}  # the bar chart shows the last year only
    assert draw(_rows(), "line", "log", "k1")[0][:4] == b"\x89PNG"


def test_relative_style_is_stable_per_chart_and_both_styles_occur():
    styles = {draw(_rows("index_base_year"), "line", "linear", f"k{i}")[1]["relative_style"] for i in range(12)}
    assert styles == {"change", "ratio"}
    a = draw(_rows("index_base_year"), "line", "linear", "same")[1]["relative_style"]
    assert a == draw(_rows("index_base_year"), "line", "linear", "same")[1]["relative_style"]


def test_renderer_ignores_other_lineages():
    r = HouseRenderer("wdi_labor_force_")
    assert r(SimpleNamespace(lineage_group="wdi_unemployment_g000")) is None
    plan = SimpleNamespace(lineage_group="wdi_labor_force_g001", rows=_rows(), chart_type="line", y_scale="linear", key="k")
    png, spec, shown = r(plan)
    assert spec.title is None
    assert spec.to_dict()["renderer"] == "house" and len(shown) == 10
