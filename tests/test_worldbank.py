"""test_worldbank_parsing: pagination, missing values, aggregate filtering via metadata,
indicator-metadata units, offline snapshots. Payloads are SYNTHETIC (WDI response format, made-up
values); no network access."""

import json
from urllib.parse import parse_qs, urlparse

import pytest

from chord.data.build import (BuildConfig, DatasetExistsError, build_dataset, build_or_reuse,
                              load_dataset)
from chord.data.normalize import countries_only
from chord.data.sources import SourceUnavailable
from chord.data.split import check_leakage
from chord.data.worldbank import (INDICATORS_V0, WDIError, fetch_snapshot, indicator_family,
                                  load_snapshot, unit_from_metadata, verify_snapshot, wdi_families)

COUNTRIES = ["ARG", "BRA", "CAN", "DNK", "EGY", "FIN", "GHA", "IND", "JPN", "KEN"]
AGGREGATES = ["WLD", "EUU"]
NAMES = {"SP.DYN.LE00.FE.IN": "Life expectancy at birth, female (years)",
         "SP.DYN.LE00.MA.IN": "Life expectancy at birth, male (years)",
         "SP.DYN.LE00.IN": "Life expectancy at birth, total (years)"}
YEARS = range(2000, 2024)


def _value(ind, k, year):
    if ind == "SP.DYN.LE00.MA.IN" and COUNTRIES[k % len(COUNTRIES)] == "KEN" and year == 2018:
        return None  # one missing value makes KEN ineligible
    female = 70.0 + 0.7 * k + 0.2 * (year - 2000)
    male = female - 4.0 - 0.3 * k
    return round({"SP.DYN.LE00.FE.IN": female, "SP.DYN.LE00.MA.IN": male,
                  "SP.DYN.LE00.IN": (female + male) / 2}[ind], 3)


def _rows(ind):
    rows = []
    for k, code in enumerate(COUNTRIES + AGGREGATES):
        for y in YEARS:
            rows.append({"indicator": {"id": ind, "value": NAMES[ind]},
                         "country": {"id": code[:2], "value": f"Name {code}"},
                         "countryiso3code": code, "date": str(y), "value": _value(ind, k, y),
                         "unit": "", "obs_status": "", "decimal": 1})
    # Aggregate rows the API returns without an ISO3 code.
    rows += [{"indicator": {"id": ind, "value": NAMES[ind]}, "country": {"id": "1A", "value": "Arab World"},
              "countryiso3code": "", "date": str(y), "value": 70.0, "unit": "", "obs_status": "",
              "decimal": 1} for y in YEARS]
    return rows


def fake_api(url: str, timeout: float) -> bytes:
    u = urlparse(url)
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    page = int(q.get("page", 1))
    if u.path.endswith("/country"):
        items = [{"id": c, "name": f"Name {c}", "region": {"id": "LCN", "value": "Some region"}}
                 for c in COUNTRIES]
        items += [{"id": c, "name": f"Name {c}", "region": {"id": "NA", "value": "Aggregates"}}
                  for c in AGGREGATES]
        return json.dumps([{"page": 1, "pages": 1, "per_page": 1000, "total": len(items)}, items]).encode()
    ind = u.path.rsplit("/", 1)[1]
    if "/country/all/indicator/" not in u.path:
        return json.dumps([{"page": 1, "pages": 1}, [{"id": ind, "name": NAMES[ind]}]]).encode()
    rows, per = _rows(ind), int(q["per_page"])
    pages = (len(rows) + per - 1) // per
    meta = {"page": page, "pages": pages, "per_page": per, "total": len(rows),
            "lastupdated": "2026-01-01", "_synthetic_fixture": True}
    return json.dumps([meta, rows[(page - 1) * per: page * per]]).encode()


def no_network(url, timeout):
    raise AssertionError(f"network access attempted: {url}")


@pytest.fixture
def snapshot(tmp_path):
    raw = tmp_path / "raw"
    fetch_snapshot(raw, "snap", offline=False, per_page=50, opener=fake_api, indicators=INDICATORS_V0)
    return raw


def test_worldbank_parsing(snapshot):
    table, source = load_snapshot(snapshot, "snap")
    assert set(table["measure_id"]) == set(INDICATORS_V0.values())
    assert set(table["unit"]) == {"year"}
    types = table.drop_duplicates("entity_id").set_index("entity_id")["entity_type"]
    assert all(types[a] == "aggregate" for a in AGGREGATES)
    assert set(countries_only(table)["entity_id"]) == set(COUNTRIES)
    assert source["dropped"]["SP.DYN.LE00.MA.IN"] == {"no_iso3": len(YEARS), "missing_value": 1}
    assert source["source_version"]["SP.DYN.LE00.FE.IN"] == "2026-01-01"
    assert not table.duplicated(["measure_id", "entity_id", "year"]).any()
    pages = list((snapshot / "snap" / "data").glob("SP.DYN.LE00.FE.IN_p*.json"))
    assert len([p for p in pages if not p.name.endswith(".meta.json")]) > 1  # paginated


def test_snapshot_is_never_refetched_and_offline_works(snapshot):
    record = fetch_snapshot(snapshot, "snap", offline=False, opener=no_network)
    assert record["snapshot"] == "snap"
    with pytest.raises(SourceUnavailable):
        fetch_snapshot(snapshot, "other", offline=True)


def test_corrupt_snapshot_detected(snapshot):
    page = snapshot / "snap" / "data" / "SP.DYN.LE00.FE.IN_p1.json"
    page.write_text(page.read_text() + " ")
    with pytest.raises(WDIError):
        verify_snapshot(snapshot / "snap")


def test_unit_comes_from_indicator_metadata():
    assert unit_from_metadata([{}, [{"name": "Life expectancy at birth, female (years)"}]]) == "year"
    with pytest.raises(WDIError):
        unit_from_metadata([{}, [{"name": "GDP per capita (current US$)"}]])


def test_families_are_disjoint_complete_country_groups(snapshot):
    table, _ = load_snapshot(snapshot, "snap")
    fams = wdi_families(table, n_entities=3, max_families=None, years=(2016, 2020), seed=1)
    ents = [e for f in fams for e, _ in f.entities]
    assert len(fams) == 3 and len(ents) == len(set(ents)) == 9
    assert "KEN" not in ents and not set(ents) & set(AGGREGATES)
    assert {indicator_family(f.family_id) for f in fams} == {"life_expectancy"}
    assert unit_from_metadata([{}, [{"name": "Unemployment, female (% of female labor force)"}]]) == "percent"
    assert [f.family_id for f in fams] == [f.family_id for f in
                                          wdi_families(table, 3, None, (2016, 2020), seed=1)]


def test_wdi_dataset_build(snapshot, data_root):
    table, source = load_snapshot(snapshot, "snap")
    fams = wdi_families(table, 3, 3, (2016, 2020), seed=42)
    cfg = BuildConfig(n_families=3, seed=42)
    summary = build_dataset(data_root, "data/datasets/wdi_test", cfg, families=fams, source=source)
    assert summary["n_questions"] > 0 and summary["leakage"]["status"] == "pass"
    assert data_root.path("data/datasets/wdi_test/sources.json").exists()
    ds =load_dataset(data_root, "data/datasets/wdi_test")
    assert {c.source_id for c in ds.store.charts.values()} == {"world_bank"}
    check_leakage(ds.store, ds.questions)
    swap = [c for q in ds.questions for c in q.adversarial_chart_ids
            if ds.store.chart(c).mutation == "measure_swap"]
    assert swap, "total life expectancy must act as a definition-mismatch trap"
    with pytest.raises(DatasetExistsError, match="snapshot"):
        build_or_reuse(data_root, "data/datasets/wdi_test", cfg)  # fixture source != world_bank
