"""Offline synthetic source families. No downloads; values are generated, never real statistics.

Entities are fictional and use ISO 3166 user-assigned codes (X..), so fixture rows can never be
confused with real country data. Each family is one lineage group containing a two-measure pair
plus auxiliary series used for definition / per-capita counterfactuals, and one regional
aggregate row set that chart building must filter out by ``entity_type``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from chord.data.normalize import NORMALIZED_COLUMNS, coerce, validate_normalized
from chord.data.units import get_measure, get_unit
from chord.seed import rng

FICTIONAL_ENTITIES = [
    ("XAV", "Avalon"), ("XBD", "Borduria"), ("XCS", "Cascadia"), ("XDR", "Drosselmeyer"),
    ("XEL", "Elbonia"), ("XFL", "Florin"), ("XGN", "Genovia"), ("XHR", "Harmonia"),
    ("XIL", "Illyria"), ("XKR", "Krakozhia"), ("XLT", "Latveria"), ("XMR", "Marovia"),
    ("XNV", "Novaria"), ("XOS", "Osterlich"), ("XPN", "Panem"), ("XQR", "Qurac"),
    ("XRB", "Ruritania"), ("XSL", "Syldavia"), ("XTR", "Tropico"), ("XUM", "Umbria"),
    ("XVL", "Valverde"), ("XWK", "Wakanda"), ("XYB", "Yerba"), ("XZN", "Zenda"),
    ("XAG", "Agrabah"), ("XBR", "Brigadoon"), ("XCL", "Costa Luna"), ("XDL", "Daltonia"),
    ("XEM", "Emerald Isle"), ("XFR", "Freedonia"), ("XGL", "Glubbdubdrib"), ("XHT", "Hy-Brasil"),
    ("XIS", "Isola"), ("XJM", "Jumanji"), ("XKN", "Kangan"), ("XLP", "Laputa"),
]
AGGREGATE_ENTITY = ("XRG", "Fixture region (aggregate)")
SOURCE_VERSION = "fixture-v1"


@dataclass(frozen=True)
class FamilyTemplate:
    name: str
    topic: str                      # noun phrase used in question text
    measure_a: str
    unit_a: str
    measure_b: str
    unit_b: str
    aux_measures: tuple[tuple[str, str], ...]  # (measure_id, unit) for counterfactual sources
    twin_plan: dict = field(default_factory=dict)  # role -> list of mutation specs
    withhold_original_b: bool = False  # bridge families: the full role-b chart is ground truth only


TEMPLATES = {
    "life_expectancy": FamilyTemplate(
        "life_expectancy", "life expectancy at birth",
        "female_life_expectancy", "year", "male_life_expectancy", "year",
        aux_measures=(("male_healthy_life_expectancy", "year"),),
        twin_plan={
            "b": [{"mutation": "time_slice", "drop_last": 2},
                  {"mutation": "entity_drop"},
                  {"mutation": "index_normalize"},
                  {"mutation": "unit_convert", "to_unit": "month"},
                  {"mutation": "measure_swap", "to_measure": "male_healthy_life_expectancy"}],
            "a": [{"mutation": "log_display"}, {"mutation": "chart_type_variant"}],
        },
    ),
    "secondary_enrollment": FamilyTemplate(
        "secondary_enrollment", "secondary school enrollment rate",
        "female_secondary_enrollment", "percent", "male_secondary_enrollment", "fraction",
        aux_measures=(),
        twin_plan={
            "b": [{"mutation": "time_slice", "drop_last": 2},
                  {"mutation": "entity_drop"},
                  {"mutation": "unit_convert", "to_unit": "percent"},
                  {"mutation": "index_normalize"}],
            "a": [{"mutation": "log_display"}, {"mutation": "chart_type_variant"}],
        },
    ),
    "health_expenditure": FamilyTemplate(
        "health_expenditure", "health expenditure per capita",
        "public_health_exp_pc", "usd_per_person", "private_health_exp_pc", "usd_per_person",
        aux_measures=(("private_health_exp_total", "usd"),),
        twin_plan={
            "b": [{"mutation": "time_slice", "drop_last": 2},
                  {"mutation": "measure_swap", "to_measure": "private_health_exp_total"},
                  {"mutation": "entity_drop"},
                  {"mutation": "index_normalize"}],
            "a": [{"mutation": "log_display"}, {"mutation": "chart_type_variant"}],
        },
    ),
}
TEMPLATE_ORDER = ("life_expectancy", "secondary_enrollment", "health_expenditure")


@dataclass
class SourceFamily:
    family_id: str                  # lineage group
    template: FamilyTemplate
    entities: list[tuple[str, str]]
    years: list[int]
    table: pd.DataFrame             # normalized rows for all measures, incl. aggregate rows


def _series(r: np.random.Generator, template: str, years: np.ndarray) -> dict[str, np.ndarray]:
    t = years - years[0]
    if template == "life_expectancy":
        f0, gap = r.uniform(74, 84), r.uniform(3.0, 7.5)
        sf, sm = r.uniform(0.05, 0.35), r.uniform(0.0, 0.4)
        female = f0 + sf * t + r.normal(0, 0.08, len(t))
        male = f0 - gap + sm * t + r.normal(0, 0.08, len(t))
        healthy = male - r.uniform(8, 11) + r.normal(0, 0.1, len(t))
        return {"female_life_expectancy": np.round(female, 2),
                "male_life_expectancy": np.round(male, 2),
                "male_healthy_life_expectancy": np.round(healthy, 2)}
    if template == "secondary_enrollment":
        fem = np.clip(r.uniform(55, 92) + r.uniform(-0.6, 1.5) * t + r.normal(0, 0.3, len(t)), 1, 99.5)
        mal = np.clip(r.uniform(50, 92) + r.uniform(-0.6, 1.5) * t + r.normal(0, 0.3, len(t)), 1, 99.5)
        return {"female_secondary_enrollment": np.round(fem, 2),
                "male_secondary_enrollment": np.round(mal / 100.0, 4)}
    if template == "health_expenditure":
        pub = r.uniform(300, 4000) * (1 + r.uniform(0.01, 0.08)) ** t * (1 + r.normal(0, 0.01, len(t)))
        pri = r.uniform(150, 2500) * (1 + r.uniform(0.0, 0.07)) ** t * (1 + r.normal(0, 0.01, len(t)))
        pop = r.uniform(2e6, 9e7) * (1 + r.uniform(0.0, 0.02)) ** t
        pri = np.round(pri, 2)
        return {"public_health_exp_pc": np.round(pub, 2), "private_health_exp_pc": pri,
                "private_health_exp_total": np.round(pri * pop, 0)}
    raise ValueError(template)


def _rows(family_id: str, measure_id: str, unit: str, entity: tuple[str, str], entity_type: str,
          years: np.ndarray, values: np.ndarray) -> list[dict]:
    m, u = get_measure(measure_id), get_unit(unit)
    return [
        {"source_family": "fixture", "indicator_id": f"FIX.{measure_id.upper()}",
         "measure_id": measure_id, "concept_id": m.concept_id, "entity_id": entity[0],
         "entity_label": entity[1], "entity_type": entity_type, "year": int(y), "value": float(v),
         "unit": unit, "unit_dimension": u.dimension, "normalization": "none",
         "normalization_base": np.nan, "aggregation": "annual_value", "time_granularity": "year",
         "source_version": SOURCE_VERSION}
        for y, v in zip(years, values)
    ]


def make_fixture_families(n_families: int = 3, seed: int = 42, n_entities: int = 3,
                          years: tuple[int, int] = (2016, 2020)) -> list[SourceFamily]:
    """Deterministic synthetic families, cycling through the three templates."""
    if n_families * n_entities > len(FICTIONAL_ENTITIES):
        raise ValueError(f"at most {len(FICTIONAL_ENTITIES) // n_entities} families of "
                         f"{n_entities} entities (disjoint entity sets per family)")
    yrs = np.arange(years[0], years[1] + 1)
    families = []
    for k in range(n_families):
        tname = TEMPLATE_ORDER[k % len(TEMPLATE_ORDER)]
        template = TEMPLATES[tname]
        family_id = f"fixture_{tname}_r{k // len(TEMPLATE_ORDER):02d}"
        ents = FICTIONAL_ENTITIES[k * n_entities:(k + 1) * n_entities]
        units = {template.measure_a: template.unit_a, template.measure_b: template.unit_b,
                 **dict(template.aux_measures)}
        rows = []
        for ent in ents + [AGGREGATE_ENTITY]:
            etype = "aggregate" if ent == AGGREGATE_ENTITY else "country"
            series = _series(rng(seed, family_id, ent[0]), tname, yrs)
            for measure_id, values in series.items():
                rows += _rows(family_id, measure_id, units[measure_id], ent, etype, yrs, values)
        table = coerce(pd.DataFrame(rows, columns=NORMALIZED_COLUMNS))
        validate_normalized(table)
        families.append(SourceFamily(family_id, template, list(ents), [int(y) for y in yrs], table))
    return families
