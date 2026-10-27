from dataclasses import replace

import pandas as pd
import pytest

from chord.data.build import BuildConfig, build_dataset, load_dataset
from chord.data.fixture import make_fixture_families
from chord.data.owid_grapher import TEMPLATES, GrapherRenderer, GrapherSpec
from chord.data.split import assign_family_holdout
from chord.data.twins import apply_mutation, family_plans
from chord.storage import DataRoot


def _rows(measure="female_labor_force_participation", ents=("DEU", "ESP", "FRA"), years=range(2016, 2021)):
    return pd.DataFrame([{"measure_id": measure, "entity_id": e, "year": y, "value": 50.0 + i + y - 2016,
                          "normalization": "none"} for i, e in enumerate(ents) for y in years])


def test_grapher_url_encodes_countries_years_and_display_twins(tmp_path):
    r = GrapherRenderer(tmp_path, "snap", offline=True)
    url, rows, p = r.url(_rows(), "line", "linear")
    assert url.startswith("https://ourworldindata.org/grapher/female-labor-force-participation-rates.png?")
    assert p["country"] == "DEU~ESP~FRA" and p["time"] == "2016..2020" and p["tab"] == "chart"
    assert "yScale" not in p and "stackMode" not in p and len(rows) == 15
    assert r.url(_rows(), "line", "log")[2]["yScale"] == "log"
    idx = _rows().assign(normalization="index_base_year")
    assert r.url(idx, "line", "linear")[2]["stackMode"] == "relative"
    _, bar_rows, bp = r.url(_rows(), "grouped_bar", "linear")
    assert bp["tab"] == "discrete-bar" and set(bar_rows["year"]) == {2020}  # the bar chart shows the last year
    with pytest.raises(ValueError):
        r.url(pd.concat([_rows(), _rows("male_labor_force_participation")]), "line", "linear")


def test_grapher_twin_plan_uses_only_url_expressible_mutations():
    for t in TEMPLATES.values():
        muts = {s["mutation"] for specs in t.twin_plan.values() for s in specs}
        assert muts <= {"time_slice", "entity_drop", "index_normalize", "measure_swap", "log_display",
                        "chart_type_variant"}
    assert any(s["mutation"] == "measure_swap" for s in TEMPLATES["labor_force"].twin_plan["b"])


def test_holdout_train_ratio_moves_a_seeded_share_of_holdout_lineages_to_train():
    groups = [f"wdi_x_g{k:03d}" for k in range(10)] + [f"owidg_y_g{k:03d}" for k in range(10)]
    split = assign_family_holdout(groups, "owidg_", 42, holdout_train_ratio=0.2)
    held = {g: s for g, s in split.items() if g.startswith("owidg_")}
    assert sorted(held.values()).count("train") == 2 and "dev" not in held.values()
    assert split == assign_family_holdout(list(reversed(groups)), "owidg_", 42, holdout_train_ratio=0.2)
    default = assign_family_holdout(groups, "owidg_", 42)  # unchanged: no held-out lineage in train
    assert {s for g, s in default.items() if g.startswith("owidg_")} == {"test"}


def test_external_renderer_supplies_image_and_displayed_rows(tmp_path):
    """A renderer that 'shows' only the last year: provenance tables must record what is displayed."""
    dr = DataRoot(tmp_path / "root")
    dr.ensure_layout()
    fams = make_fixture_families(n_families=3, seed=42)
    first = fams[0].family_id
    png = None

    def renderer(plan):
        nonlocal png
        if plan.lineage_group != first:
            return None
        if png is None:
            from chord.data.renderer import render_with_rejection
            png = render_with_rejection(plan.rows, 1, "line", "linear", ["plain"], 4)[0]
        shown = plan.rows[plan.rows["year"] == plan.rows["year"].max()].reset_index(drop=True)
        return png + plan.key.encode(), GrapherSpec(f"https://example/{plan.key}"), shown

    build_dataset(dr, "data/datasets/ext", BuildConfig(n_families=3, seed=42), families=fams, renderer=renderer)
    ds = load_dataset(dr, "data/datasets/ext")
    mine = [c for c in ds.store.charts.values() if c.lineage_group == first]
    assert mine and all(c.time_start == c.time_end for c in mine)
    assert all(ds.store.table(c.chart_id)["year"].nunique() == 1 for c in mine)
    assert all(c.visible_title is None for c in mine)
    others = [c for c in ds.store.charts.values() if c.lineage_group != first]
    assert any(c.time_start < c.time_end for c in others)


def test_apply_mutation_plans_for_a_grapher_template_are_valid():
    fam = make_fixture_families(n_families=1, seed=7)[0]
    tpl = replace(TEMPLATES["informal_employment"], measure_a=fam.template.measure_a,
                  measure_b=fam.template.measure_b, unit_a=fam.template.unit_a, unit_b=fam.template.unit_b)
    plans = family_plans(replace(fam, template=tpl), "test", 7)
    assert {p.mutation for p in plans} == {None, "time_slice", "entity_drop", "index_normalize", "log_display",
                                           "chart_type_variant"}
    assert apply_mutation(plans[0], {"mutation": "log_display"}, fam, 7).y_scale == "log"


def test_only_iso3_codes_count_as_countries():
    from chord.data.owid_grapher import _ISO3

    assert _ISO3.fullmatch("FRA") and not _ISO3.fullmatch("WB_LAC") and not _ISO3.fullmatch("OWID_WRL")
    assert not _ISO3.fullmatch("UN_AFR") and not _ISO3.fullmatch("")


def test_dropped_train_lineages_keeps_a_fixed_subset():
    from types import SimpleNamespace

    from chord.compatibility.labels import dropped_train_lineages

    qs = [SimpleNamespace(split=s, lineage_group=g) for g, s in
          [(f"owidg_x_g{k:03d}", "train") for k in range(6)] + [("owidg_x_g099", "test"), ("wdi_y_g000", "train")]]
    ds = SimpleNamespace(questions=qs)
    assert dropped_train_lineages(ds, None) == set()
    all_six = dropped_train_lineages(ds, "owidg_")
    assert len(all_six) == 6 and "owidg_x_g099" not in all_six and "wdi_y_g000" not in all_six
    two, four = dropped_train_lineages(ds, "owidg_", 2), dropped_train_lineages(ds, "owidg_", 4)
    assert len(two) == 4 and len(four) == 2 and four <= two  # nested: more kept lineages = a superset
