"""Pure metric functions (hand-checkable on tiny fixtures)."""

from __future__ import annotations

from typing import Iterable, Optional


def gold_chart_recall(ranked_ids: list[str], gold: Iterable[str], k: int) -> float:
    gold = set(gold)
    return len(gold & set(ranked_ids[:k])) / len(gold)


def perfect_set_recall(ranked_ids: list[str], gold: Iterable[str], k: int) -> bool:
    return set(gold) <= set(ranked_ids[:k])


def set_prf(selected: Iterable[str], gold: Iterable[str]) -> tuple[float, float, float]:
    sel, gold = set(selected), set(gold)
    if not sel:
        return 0.0, 0.0, 0.0
    tp = len(sel & gold)
    p, r = tp / len(sel), tp / len(gold)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def exact_set(selected: Iterable[str], gold: Iterable[str]) -> bool:
    return set(selected) == set(gold)


def twin_confusion(selected: Iterable[str], adversarial: Iterable[str]) -> Optional[bool]:
    """None for questions without planted invalid twins (not counted in the rate)."""
    adversarial = set(adversarial)
    if not adversarial:
        return None
    return bool(set(selected) & adversarial)


def any_valid_set_within(valid_sets: Iterable[Iterable[str]], pool: Iterable[str]) -> bool:
    pool = set(pool)
    return any(set(s) <= pool for s in valid_sets)


def mean_ignore_none(values: Iterable) -> tuple[Optional[float], int]:
    vals = [float(v) for v in values if v is not None]
    return (sum(vals) / len(vals) if vals else None), len(vals)
