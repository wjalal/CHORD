"""Cluster (group) bootstrap: resample source lineage groups, not individual questions/twins."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

MIN_GROUPS_FOR_CI = 10


def group_bootstrap(values: list[float], groups: list[str], n_boot: int = 2000, seed: int = 0,
                    alpha: float = 0.05) -> dict:
    if len(values) != len(groups):
        raise ValueError("values and groups differ in length")
    pairs = [(g, float(v)) for v, g in zip(values, groups) if v is not None]
    if not pairs:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "n_groups": 0, "note": "no data"}
    sums, counts = defaultdict(float), defaultdict(int)
    for g, v in pairs:
        sums[g] += v
        counts[g] += 1
    keys = sorted(sums)
    s = np.array([sums[k] for k in keys])
    c = np.array([counts[k] for k in keys])
    mean = float(s.sum() / c.sum())
    out = {"mean": mean, "n": int(c.sum()), "n_groups": len(keys), "lo": None, "hi": None,
           "note": None}
    if len(keys) < 2:
        out["note"] = "single group: no interval"
        return out
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(n_boot, len(keys)))
    boot = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    out["lo"], out["hi"] = float(lo), float(hi)
    if len(keys) < MIN_GROUPS_FOR_CI:
        out["note"] = f"only {len(keys)} groups: interval is not statistically reliable"
    return out


def paired_group_bootstrap(a: dict[str, float], b: dict[str, float], groups: dict[str, str],
                           **kwargs) -> dict:
    """CI on mean(a - b) over questions present in both, resampling lineage groups."""
    common = sorted(set(a) & set(b))
    diffs = [None if a[q] is None or b[q] is None else float(a[q]) - float(b[q]) for q in common]
    return group_bootstrap(diffs, [groups[q] for q in common], **kwargs)
