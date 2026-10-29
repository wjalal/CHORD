from dataclasses import replace

import pandas as pd
import pytest

from chord.data.fixture import make_fixture_families
from chord.data.fred_graph import COUNTRIES, FAMILIES, TEMPLATES, FredRenderer, load_fred_snapshot, series_id
from chord.data.twins import family_plans


def _rows(measure="female_activity_rate_1564", ents=("DEU", "JPN", "USA"), years=range(2016, 2021)):
    return pd.DataFrame([{"measure_id": measure, "entity_id": e, "year": y, "value": 50.0 + i + y - 2016,
                          "normalization": "none"} for i, e in enumerate(ents) for y in years])


def test_series_ids_use_fred_alpha2_codes():
    assert series_id("activity_rate", "a", "JPN") == "LRAC64FEJPA156S"
    assert series_id("employment_rate", "total", "DEU") == "LREM64TTDEA156S"
    assert series_id("activity_rate", "b", "USA") == "LRAC64MAUSA156S"
    assert all(len(a2) == 2 and len(a3) == 3 for a3, (a2, _) in COUNTRIES.items())


def test_fred_url_encodes_series_dates_and_index_twin(tmp_path):
    r = FredRenderer(tmp_path, "snap", offline=True)
    url, p = r.url(_rows())
    assert url.startswith("https://fred.stlouisfed.org/graph/fredgraph.png?id=LRAC64FEDEA156S,LRAC64FEJPA156S,")
    assert p["cosd"] == ",".join(["2016-01-01"] * 3) and p["coed"] == ",".join(["2020-01-01"] * 3)
    assert "transformation" not in p
    idx = r.url(_rows(years=range(2017, 2020)).assign(normalization="index_base_year"))[1]
    assert idx["transformation"] == "nbd,nbd,nbd" and idx["nd"] == ",".join(["2017-01-01"] * 3)
    with pytest.raises(ValueError):
        r.url(pd.concat([_rows(), _rows("male_activity_rate_1564")]))


def test_fred_twin_plan_uses_only_url_expressible_mutations():
    for t in TEMPLATES.values():
        muts = {s["mutation"] for specs in t.twin_plan.values() for s in specs}
        assert muts <= {"time_slice", "entity_drop", "index_normalize", "measure_swap"}
    fam = make_fixture_families(n_families=1, seed=7)[0]
    tpl = replace(TEMPLATES["activity_rate"], measure_a=fam.template.measure_a, measure_b=fam.template.measure_b,
                  unit_a=fam.template.unit_a, unit_b=fam.template.unit_b,
                  twin_plan={"b": TEMPLATES["activity_rate"].twin_plan["b"][:3],
                             "a": TEMPLATES["activity_rate"].twin_plan["a"]})
    plans = family_plans(replace(fam, template=tpl), "test", 7)
    assert all(p.chart_type == "line" and p.y_scale == "linear" for p in plans)


def test_renderer_ignores_other_lineages_and_rejects_bar_or_log_plans(tmp_path):
    from types import SimpleNamespace

    r = FredRenderer(tmp_path, "snap", offline=True)
    assert r(SimpleNamespace(lineage_group="wdi_x_g000")) is None
    with pytest.raises(ValueError):
        r(SimpleNamespace(lineage_group="fredg_activity_rate_g000", chart_type="grouped_bar", y_scale="linear",
                          rows=_rows()))


def test_load_snapshot_reads_annual_csvs_and_skips_missing_values(tmp_path):
    from chord.hashing import sha256_file
    from chord.io import write_json

    root = tmp_path / "snap"
    root.mkdir()
    files = {}
    for name, f in FAMILIES.items():
        for key in ("a", "b", "total"):
            sid = series_id(name, key, "JPN")
            (root / f"{sid}.csv").write_text(f"observation_date,{sid}\n2016-01-01,60.5\n2017-01-01,.\n")
            files[f"{sid}.csv"] = sha256_file(root / f"{sid}.csv")
    write_json(root / "snapshot.json", {"snapshot": "snap", "publisher": "p", "files": files, "missing": [],
                                        "completed_utc": "t", "license": {"name": "x", "verified": False}})
    table, source = load_fred_snapshot(tmp_path, "snap")
    assert len(table) == 6 and set(table["year"]) == {2016} and set(table["entity_id"]) == {"JPN"}
    assert set(table["entity_label"]) == {"Japan"} and source["source"] == "fred_graph"
