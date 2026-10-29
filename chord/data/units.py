"""Unit and measure semantics used by the alignment validator and the program executor.

Units convert only within a dimension. ``percent`` and ``fraction`` share the ``ratio`` dimension,
so they are convertible; ``usd_per_person`` and ``usd`` have different dimensions, so a per-capita
and an absolute series cannot be differenced without a population denominator.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Unit:
    unit_id: str
    dimension: str
    to_canonical: float  # multiply a value in this unit to get the dimension's canonical unit
    label: str


UNITS: dict[str, Unit] = {
    u.unit_id: u
    for u in [
        Unit("year", "duration", 1.0, "years"),
        Unit("month", "duration", 1.0 / 12.0, "months"),
        Unit("percent", "ratio", 1.0, "%"),
        Unit("fraction", "ratio", 100.0, "fraction"),
        Unit("percentage_point", "ratio_difference", 1.0, "percentage points"),
        Unit("usd_per_person", "currency_per_capita", 1.0, "US$ per person"),
        Unit("usd", "currency", 1.0, "US$"),
        Unit("person", "count", 1.0, "people"),
        Unit("per_100k", "mortality_rate", 1.0, "deaths per 100,000 people"),
        Unit("per_1000", "mortality_rate", 100.0, "deaths per 1,000 people"),
    ]
}

CANONICAL_UNIT = {"duration": "year", "ratio": "percent", "currency_per_capita": "usd_per_person",
                  "currency": "usd", "count": "person", "ratio_difference": "percentage_point",
                  "mortality_rate": "per_100k"}

PER_CAPITA_DIMENSIONS = {"currency_per_capita"}
ABSOLUTE_OF = {"currency_per_capita": "currency"}

NORMALIZATIONS = {"none", "index_base_year"}
AGGREGATIONS = {"annual_value", "annual_mean", "annual_sum", "monthly_value", "unspecified"}
GRANULARITIES = {"year", "month"}


class UnitError(ValueError):
    pass


def get_unit(unit_id: str) -> Unit:
    try:
        return UNITS[unit_id]
    except KeyError as exc:
        raise UnitError(f"unknown unit {unit_id!r}") from exc


def convertible(unit_a: str, unit_b: str) -> bool:
    return get_unit(unit_a).dimension == get_unit(unit_b).dimension


def conversion_factor(src: str, dst: str) -> float:
    a, b = get_unit(src), get_unit(dst)
    if a.dimension != b.dimension:
        raise UnitError(f"cannot convert {src} ({a.dimension}) to {dst} ({b.dimension})")
    return a.to_canonical / b.to_canonical


def is_per_capita_vs_absolute(dim_a: str, dim_b: str) -> bool:
    return ABSOLUTE_OF.get(dim_a) == dim_b or ABSOLUTE_OF.get(dim_b) == dim_a


@dataclass(frozen=True)
class Measure:
    """A measure is a concept measured on a basis (dimension). Definitions differ by concept."""

    measure_id: str
    concept_id: str
    dimension: str
    label: str  # human-readable, used for visible chart text and question templates
    short: str  # short noun used in question text, e.g. "female"


MEASURES: dict[str, Measure] = {}


def register_measure(m: Measure) -> Measure:
    existing = MEASURES.get(m.measure_id)
    if existing is not None and existing != m:
        raise ValueError(f"conflicting registration for measure {m.measure_id}")
    MEASURES[m.measure_id] = m
    return m


def get_measure(measure_id: str) -> Measure:
    try:
        return MEASURES[measure_id]
    except KeyError as exc:
        raise KeyError(f"unknown measure {measure_id!r}; register it in chord.data.units") from exc


for _m in [
    Measure("female_life_expectancy", "female_life_expectancy", "duration",
            "Female life expectancy at birth", "female"),
    Measure("male_life_expectancy", "male_life_expectancy", "duration",
            "Male life expectancy at birth", "male"),
    Measure("male_healthy_life_expectancy", "male_healthy_life_expectancy", "duration",
            "Male healthy life expectancy at birth", "male healthy"),
    Measure("total_life_expectancy", "total_life_expectancy", "duration",
            "Life expectancy at birth, total", "total"),
    Measure("female_labor_force_participation", "female_labor_force_participation", "ratio",
            "Female labor force participation rate", "female"),
    Measure("male_labor_force_participation", "male_labor_force_participation", "ratio",
            "Male labor force participation rate", "male"),
    Measure("total_labor_force_participation", "total_labor_force_participation", "ratio",
            "Labor force participation rate, total", "total"),
    Measure("female_unemployment", "female_unemployment", "ratio",
            "Female unemployment rate", "female"),
    Measure("male_unemployment", "male_unemployment", "ratio",
            "Male unemployment rate", "male"),
    Measure("total_unemployment", "total_unemployment", "ratio",
            "Unemployment rate, total", "total"),
    Measure("female_mean_schooling", "female_mean_schooling", "duration",
            "Average years of schooling, women", "female"),
    Measure("male_mean_schooling", "male_mean_schooling", "duration",
            "Average years of schooling, men", "male"),
    Measure("female_cvd_death_rate", "female_cvd_death_rate", "mortality_rate",
            "Cardiovascular death rate, women (age-standardized)", "female"),
    Measure("male_cvd_death_rate", "male_cvd_death_rate", "mortality_rate",
            "Cardiovascular death rate, men (age-standardized)", "male"),
    Measure("female_secondary_enrollment", "female_secondary_enrollment", "ratio",
            "Female secondary school enrollment rate", "female"),
    Measure("male_secondary_enrollment", "male_secondary_enrollment", "ratio",
            "Male secondary school enrollment rate", "male"),
    Measure("public_health_exp_pc", "public_health_expenditure", "currency_per_capita",
            "Public health expenditure per capita", "public"),
    Measure("private_health_exp_pc", "private_health_expenditure", "currency_per_capita",
            "Private health expenditure per capita", "private"),
    Measure("private_health_exp_total", "private_health_expenditure", "currency",
            "Total private health expenditure", "private total"),
    # Track T4a (OWID grapher charts; chord/data/owid_grapher.py)
    Measure("female_informal_employment", "female_informal_employment", "ratio",
            "Share of female workers in informal employment", "female"),
    Measure("male_informal_employment", "male_informal_employment", "ratio",
            "Share of male workers in informal employment", "male"),
    Measure("female_smoking", "female_smoking", "ratio",
            "Share of women who smoke or use tobacco", "female"),
    Measure("male_smoking", "male_smoking", "ratio",
            "Share of men who smoke or use tobacco", "male"),
    Measure("female_survival_65", "female_survival_65", "ratio",
            "Share of women surviving to age 65", "female"),
    Measure("male_survival_65", "male_survival_65", "ratio",
            "Share of men surviving to age 65", "male"),
    Measure("female_retirement_age", "female_retirement_age", "duration",
            "Average effective age of retirement, women", "female"),
    Measure("male_retirement_age", "male_retirement_age", "duration",
            "Average effective age of retirement, men", "male"),
    # Track T4c (FRED charts of OECD series; chord/data/fred_graph.py)
    Measure("female_activity_rate_1564", "female_activity_rate_1564", "ratio",
            "Activity rate, women aged 15 to 64", "female"),
    Measure("male_activity_rate_1564", "male_activity_rate_1564", "ratio",
            "Activity rate, men aged 15 to 64", "male"),
    Measure("total_activity_rate_1564", "total_activity_rate_1564", "ratio",
            "Activity rate, people aged 15 to 64", "total"),
    Measure("female_employment_rate_1564", "female_employment_rate_1564", "ratio",
            "Employment rate, women aged 15 to 64", "female"),
    Measure("male_employment_rate_1564", "male_employment_rate_1564", "ratio",
            "Employment rate, men aged 15 to 64", "male"),
    Measure("total_employment_rate_1564", "total_employment_rate_1564", "ratio",
            "Employment rate, people aged 15 to 64", "total"),
]:
    register_measure(_m)
