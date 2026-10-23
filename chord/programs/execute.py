"""Numeric program executor. Gold answers are always computed here from table rows.

``role_tables`` maps the role ``"a"``/``"b"`` (the order of ``requested_measures``) to the
displayed-data table of the chart filling that role.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from chord.data.units import CANONICAL_UNIT, conversion_factor, get_measure
from chord.programs.taxonomy import SCALE_INVARIANT


class ExecutionError(ValueError):
    pass


@dataclass
class ExecResult:
    answer: Any
    margin: float                       # distance to the nearest competing answer
    values: dict = field(default_factory=dict)  # intermediate values, for QC reports


def _role_frame(table: pd.DataFrame, measure_id: str, operation: str) -> pd.DataFrame:
    rows = table[table["measure_id"] == measure_id]
    if rows.empty:
        raise ExecutionError(f"table has no rows for requested measure {measure_id}")
    if (rows["time_granularity"] != "year").any():
        raise ExecutionError("only annual series are executable in this version")
    norms = set(rows["normalization"])
    if norms != {"none"} and operation not in SCALE_INVARIANT:
        raise ExecutionError(f"normalization {sorted(norms)} cannot support {operation}")
    target = CANONICAL_UNIT[get_measure(measure_id).dimension]
    units = set(rows["unit"])
    if len(units) != 1:
        raise ExecutionError(f"mixed units {sorted(units)} for {measure_id}")
    factor = conversion_factor(units.pop(), target)
    out = rows[["entity_id", "year", "value"]].copy()
    out["value"] = out["value"] * factor
    if out.duplicated(["entity_id", "year"]).any():
        raise ExecutionError(f"duplicate entity/year rows for {measure_id}")
    return out.set_index(["entity_id", "year"])["value"].sort_index()


def _lookup(series: pd.Series, entity: str, year: int) -> float:
    try:
        v = float(series.loc[(entity, int(year))])
    except KeyError as exc:
        raise ExecutionError(f"no value for entity={entity} year={year}") from exc
    if not math.isfinite(v):
        raise ExecutionError(f"non-finite value for entity={entity} year={year}")
    return v


def _inner(op: str, a: float, b: float) -> float:
    if op == "difference":
        return a - b
    if op == "ratio":
        if b == 0:
            raise ExecutionError("ratio with zero denominator")
        return a / b
    raise ExecutionError(f"unknown inner op {op}")


def execute(program: dict, requested_measures: list[str], role_tables: dict[str, pd.DataFrame],
            operation: str) -> ExecResult:
    if set(role_tables) != {"a", "b"}:
        raise ExecutionError(f"need tables for roles a and b, got {sorted(role_tables)}")
    sa = _role_frame(role_tables["a"], requested_measures[0], operation)
    sb = _role_frame(role_tables["b"], requested_measures[1], operation)
    op = program["op"]

    if op in ("argmax_entity", "argmin_entity"):
        year = int(program["year"])
        scores = {e: _inner(program["inner_op"], _lookup(sa, e, year), _lookup(sb, e, year))
                  for e in program["entities"]}
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=(op == "argmax_entity"))
        margin = abs(ordered[0][1] - ordered[1][1]) if len(ordered) > 1 else math.inf
        return ExecResult(ordered[0][0], margin, {"scores": scores})

    if op == "scalar":
        year, entity = int(program["year"]), program["entity"]
        raw = _inner(program["inner_op"], _lookup(sa, entity, year), _lookup(sb, entity, year))
        decimals = int(program.get("decimals", 2))
        rounded = round(raw, decimals)
        # Distance from the nearest rounding boundary, in units of the last decimal.
        scaled = raw * 10**decimals
        margin = abs(abs(scaled - math.floor(scaled)) - 0.5) / 10**decimals
        return ExecResult(rounded, margin, {"raw": raw})

    if op == "compare_greater":
        year, entity = int(program["year"]), program["entity"]
        va, vb = _lookup(sa, entity, year), _lookup(sb, entity, year)
        answer = requested_measures[0] if va > vb else requested_measures[1]
        return ExecResult(answer, abs(va - vb), {"a": va, "b": vb})

    if op == "relative_change_compare":
        entity, start, end = program["entity"], int(program["start"]), int(program["end"])
        years = list(range(start, end + 1))
        min_obs = int(program.get("min_observations", 3))
        if len(years) < min_obs:
            raise ExecutionError(f"window {start}-{end} shorter than min_observations={min_obs}")
        changes = {}
        for role, s in (("a", sa), ("b", sb)):
            for y in years:  # whole-period question: require complete coverage
                _lookup(s, entity, y)
            v0, v1 = _lookup(s, entity, start), _lookup(s, entity, end)
            if v0 <= 0:
                raise ExecutionError("relative change needs a positive start value")
            changes[role] = (v1 - v0) / v0
        answer = requested_measures[0] if changes["a"] > changes["b"] else requested_measures[1]
        return ExecResult(answer, abs(changes["a"] - changes["b"]), {"relative_change": changes})

    raise ExecutionError(f"unknown program op {op}")


def answers_match(answer: Any, gold: Any, answer_type: str, tolerance: float) -> bool:
    if answer is None or gold is None:
        return False
    if answer_type == "number":
        return abs(float(answer) - float(gold)) <= tolerance + 1e-9 * max(1.0, abs(float(gold)))
    return str(answer) == str(gold)
