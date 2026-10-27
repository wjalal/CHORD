"""Lineage-group splits, assigned *before* twins are generated, plus structural leakage checks."""

from __future__ import annotations

import warnings
from collections import defaultdict
from typing import Iterable

from chord.hashing import stable_hash
from chord.provenance import ProvenanceStore
from chord.schemas import PairLabel, QuestionRecord


class LeakageError(AssertionError):
    pass


def assign_splits(groups: Iterable[str], seed: int,
                  ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)) -> dict[str, str]:
    """Deterministic group -> split map. Order of ``groups`` does not matter."""
    groups = sorted(set(groups))
    n = len(groups)
    if n < 3:
        warnings.warn(f"only {n} lineage group(s): no held-out split possible; all train",
                      stacklevel=2)
        return {g: "train" for g in groups}
    order = sorted(groups, key=lambda g: stable_hash([seed, "split", g]))
    n_test = max(1, round(n * ratios[2]))
    n_dev = max(1, round(n * ratios[1]))
    n_train = n - n_test - n_dev
    if n_train < 1:
        raise ValueError("ratios leave no training group")
    out = {}
    for k, g in enumerate(order):
        out[g] = "train" if k < n_train else ("dev" if k < n_train + n_dev else "test")
    return out


def source_family(lineage_group: str) -> str:
    """``wdi_unemployment_g003`` -> ``wdi_unemployment``; ``fixture_x_r01`` -> ``fixture_x``."""
    return lineage_group.rsplit("_", 1)[0]


def assign_family_holdout(groups: Iterable[str], holdout_family: str, seed: int,
                          dev_ratio: float = 0.15, holdout_train_ratio: float = 0.0) -> dict[str, str]:
    """Every lineage of ``holdout_family`` -> test; the other families' lineages -> train/dev.

    This tests transfer to an unseen indicator family (source holdout), unlike the default
    lineage split where all families appear in every split. ``holdout_train_ratio`` moves that share
    of the held-out lineages (seeded, at least one if > 0) to train instead: a small in-domain train
    split, as in track T4a. Dev stays out-of-domain, so selector tuning never sees the held-out source.
    """
    groups = sorted(set(groups))

    def held(g: str) -> bool:  # a trailing "_" holds out a whole publisher prefix, e.g. "owid_"
        return g.startswith(holdout_family) if holdout_family.endswith("_") else \
            source_family(g) == holdout_family

    test = [g for g in groups if held(g)]
    rest = sorted((g for g in groups if not held(g)), key=lambda g: stable_hash([seed, "split", g]))
    if not test:
        raise ValueError(f"no lineage belongs to holdout family {holdout_family!r}")
    if len(rest) < 2:
        raise ValueError("family holdout needs at least two non-holdout lineages for train/dev")
    n_dev = max(1, round(len(rest) * dev_ratio))
    test = sorted(test, key=lambda g: stable_hash([seed, "holdout_train", g]))
    n_in = max(1, round(len(test) * holdout_train_ratio)) if holdout_train_ratio > 0 else 0
    if n_in >= len(test):
        raise ValueError("holdout_train_ratio leaves no held-out lineage for test")
    out = {g: ("train" if k < n_in else "test") for k, g in enumerate(test)}
    out.update({g: ("dev" if k < n_dev else "train") for k, g in enumerate(rest)})
    return out


def split_weakness(group_to_split: dict[str, str]) -> list[str]:
    """Human-readable caveats to put in the dataset card."""
    counts = defaultdict(int)
    for s in group_to_split.values():
        counts[s] += 1
    notes = []
    for s in ("dev", "test"):
        if counts[s] < 5:
            notes.append(f"{s} has only {counts[s]} lineage group(s); intervals clustered by "
                         "lineage are not statistically meaningful")
    return notes


def check_leakage(store: ProvenanceStore, questions: Iterable[QuestionRecord],
                  pair_labels: Iterable[PairLabel] = ()) -> dict:
    """Raise LeakageError on any cross-split leak; return a summary of what was checked."""
    problems = []
    lineage_split: dict[str, set] = defaultdict(set)
    image_split: dict[str, set] = defaultdict(set)
    series_split: dict[tuple, set] = defaultdict(set)
    for c in store.charts.values():
        lineage_split[c.lineage_group].add(c.split)
        image_split[c.image_sha256].add(c.split)
        for parent in c.parents + ([c.counterfactual_of] if c.counterfactual_of else []):
            if parent in store and store.chart(parent).split != c.split:
                problems.append(f"{c.chart_id} split {c.split} != parent {parent}")
        t = store.table(c.chart_id)
        for concept, entity in set(zip(t["concept_id"], t["entity_id"])):
            series_split[(concept, entity)].add(c.split)
    problems += [f"lineage {g} spans splits {sorted(s)}" for g, s in lineage_split.items() if len(s) > 1]
    problems += [f"image {h[:12]} appears in splits {sorted(s)}" for h, s in image_split.items() if len(s) > 1]
    problems += [f"source series {k} appears in splits {sorted(s)}"
                 for k, s in series_split.items() if len(s) > 1]
    n_q = 0
    for q in questions:
        n_q += 1
        refs = (set(q.gold_chart_ids) | set(q.adversarial_chart_ids) | set(q.valid_lookalike_chart_ids)
                | {c for s in q.alternate_evidence_sets for c in s})
        for cid in refs:
            if store.chart(cid).split != q.split:
                problems.append(f"question {q.question_id} ({q.split}) references {cid} "
                                f"({store.chart(cid).split})")
    n_labels = 0
    for lab in pair_labels:
        n_labels += 1
        for cid in (lab.chart_i, lab.chart_j):
            if store.chart(cid).split != lab.split:
                problems.append(f"pair label for {lab.question_id} ({lab.split}) uses {cid} "
                                f"({store.chart(cid).split})")
    if problems:
        raise LeakageError("; ".join(problems[:20]) + (" ..." if len(problems) > 20 else ""))
    return {"n_charts": len(store.charts), "n_questions": n_q, "n_pair_labels": n_labels,
            "n_lineages": len(lineage_split), "n_series": len(series_split), "status": "pass"}
