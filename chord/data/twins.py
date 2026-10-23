"""Chart plans: original two-measure charts plus single-facet counterfactual twins.

A mutation only changes what a chart displays. It never asserts validity: whether a twin is a
hard negative or a hard positive is decided per question by ``chord.programs.oracle``. Twins are
generated after splits are assigned and inherit the parent's lineage group and split.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from chord.data.fixture import FamilyTemplate, SourceFamily
from chord.data.normalize import coerce, countries_only, validate_normalized
from chord.data.units import conversion_factor, get_unit
from chord.hashing import dataframe_hash, stable_hash
from chord.seed import rng

MUTATIONS = ("time_slice", "entity_drop", "index_normalize", "unit_convert", "measure_swap",
             "log_display", "chart_type_variant", "entity_split")


def bridge_template(t: FamilyTemplate) -> FamilyTemplate:
    """Stage B variant: role b exists in the corpus only as two complementary entity parts, so
    all-entity questions need three charts. Twins that would give full-coverage valid role-b
    evidence (unit conversions, entity drops) are left out, leaving no 2-chart shortcut."""
    b = [{"mutation": "entity_split", "part": 0}, {"mutation": "entity_split", "part": 1},
         {"mutation": "time_slice", "drop_last": 2}, {"mutation": "index_normalize"}]
    b += [s for s in t.twin_plan.get("b", []) if s["mutation"] == "measure_swap"]
    return replace(t, name=f"{t.name}_bridge", withhold_original_b=True,
                   twin_plan={"a": list(t.twin_plan.get("a", [])), "b": b})


@dataclass
class ChartPlan:
    lineage_group: str
    split: str
    role: str                     # "a" | "b" — which requested measure the original displays
    rows: pd.DataFrame            # exactly the displayed data
    chart_type: str = "line"
    y_scale: str = "linear"
    mutation: Optional[str] = None
    mutation_params: dict = field(default_factory=dict)
    parent_key: Optional[str] = None
    withheld: bool = False        # rendered for provenance, but not part of the retrieval corpus

    @property
    def key(self) -> str:
        """Content key: displayed rows + display transform + mutation + lineage."""
        return stable_hash({
            "rows": dataframe_hash(self.rows, ["measure_id", "entity_id", "year"]),
            "chart_type": self.chart_type, "y_scale": self.y_scale,
            "mutation": self.mutation, "params": self.mutation_params,
            "lineage": self.lineage_group, "parent": self.parent_key,
        }, length=24)


def _measure_rows(family: SourceFamily, measure_id: str) -> pd.DataFrame:
    t = countries_only(family.table)
    keep = {e for e, _ in family.entities}
    rows = t[(t["measure_id"] == measure_id) & t["entity_id"].isin(keep)]
    if rows.empty:
        raise ValueError(f"{family.family_id}: no rows for {measure_id}")
    return rows.reset_index(drop=True)


def apply_mutation(parent: ChartPlan, spec: dict, family: SourceFamily, seed: int) -> ChartPlan:
    name = spec["mutation"]
    rows = parent.rows.copy()
    params: dict = {}
    chart_type, y_scale = parent.chart_type, parent.y_scale

    if name == "time_slice":
        last = int(rows["year"].max()) - int(spec.get("drop_last", 2))
        rows = rows[rows["year"] <= last]
        params = {"years": sorted(int(y) for y in rows["year"].unique())}
    elif name == "entity_drop":
        ents = sorted(rows["entity_id"].unique())
        dropped = ents[int(rng(seed, parent.key, "entity_drop").integers(len(ents)))]
        rows = rows[rows["entity_id"] != dropped]
        params = {"dropped_entity": dropped}
    elif name == "index_normalize":
        base_year = int(spec.get("base_year", rows["year"].min()))
        base = rows[rows["year"] == base_year].set_index("entity_id")["value"]
        rows["value"] = rows["value"] / rows["entity_id"].map(base) * 100.0
        rows["normalization"] = "index_base_year"
        rows["normalization_base"] = float(base_year)
        params = {"base_year": base_year}
    elif name == "unit_convert":
        to_unit = spec["to_unit"]
        from_unit = rows["unit"].iloc[0]
        rows["value"] = np.round(rows["value"] * conversion_factor(from_unit, to_unit), 6)
        rows["unit"] = to_unit
        rows["unit_dimension"] = get_unit(to_unit).dimension
        params = {"from_unit": from_unit, "to_unit": to_unit}
    elif name == "measure_swap":
        to_measure = spec["to_measure"]
        swapped = _measure_rows(family, to_measure)
        rows = swapped[swapped["entity_id"].isin(rows["entity_id"]) & swapped["year"].isin(rows["year"])]
        params = {"from_measure": parent.rows["measure_id"].iloc[0], "to_measure": to_measure}
    elif name == "entity_split":
        ents = sorted(rows["entity_id"].unique())
        n_parts, part = int(spec.get("n_parts", 2)), int(spec["part"])
        size = -(-len(ents) // n_parts)
        keep = ents[part * size:(part + 1) * size]
        rows = rows[rows["entity_id"].isin(keep)]
        params = {"entities": keep, "part": part, "n_parts": n_parts}
    elif name == "log_display":
        y_scale = "log"
    elif name == "chart_type_variant":
        chart_type = "grouped_bar" if parent.chart_type == "line" else "line"
        params = {"chart_type": chart_type}
    else:
        raise ValueError(f"unknown mutation {name}")

    rows = coerce(rows)
    validate_normalized(rows)
    if rows.empty:
        raise ValueError(f"mutation {name} produced an empty chart")
    return ChartPlan(parent.lineage_group, parent.split, parent.role, rows, chart_type, y_scale,
                     name, params, parent.key)


def family_plans(family: SourceFamily, split: str, seed: int,
                 max_twins_per_chart: int | None = None) -> list[ChartPlan]:
    """Originals for both requested measures, then their twins (parents before children)."""
    tpl = family.template
    plans = []
    for role, measure_id in (("a", tpl.measure_a), ("b", tpl.measure_b)):
        original = ChartPlan(family.family_id, split, role, _measure_rows(family, measure_id),
                             withheld=(role == "b" and tpl.withhold_original_b))
        plans.append(original)
        specs = list(tpl.twin_plan.get(role, []))
        if max_twins_per_chart is not None and len(specs) > max_twins_per_chart:
            pick = rng(seed, original.key, "twin_pick").permutation(len(specs))[:max_twins_per_chart]
            specs = [specs[i] for i in sorted(pick)]
        plans += [apply_mutation(original, s, family, seed) for s in specs]
    keys = [p.key for p in plans]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{family.family_id}: duplicate chart content keys")
    return plans
