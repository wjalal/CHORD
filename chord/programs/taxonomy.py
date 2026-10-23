"""Machine-executable operation taxonomy and the text-only operation parser.

Pair *validity* is invariant to chart order for all three operations: validity is decided after
assigning each chart to the requested-measure role it actually provides. Directional operations
(difference, ratio) carry the order in the execution plan (``role_assignment``), never in the label.
"""

from __future__ import annotations

import re

OPERATIONS = ("aligned_comparison", "difference_ratio", "trend_alignment")
DIRECTIONAL = {"aligned_comparison": False, "difference_ratio": True, "trend_alignment": False}

# Program ops by operation. ``inner`` applies to difference_ratio programs only.
PROGRAM_OPS = {
    "aligned_comparison": ("compare_greater",),
    "difference_ratio": ("argmax_entity", "argmin_entity", "scalar"),
    "trend_alignment": ("relative_change_compare",),
}
INNER_OPS = ("difference", "ratio")

# Operations whose answer is invariant to a positive rescaling of either series (unit conversion,
# index normalization). Level comparisons and differences are not.
SCALE_INVARIANT = {"trend_alignment"}

LABELS = ("valid", "invalid", "ambiguous")
SPLITS = ("train", "dev", "test")

_TREND = re.compile(r"\b(percentage change|per ?cent change|grow(n)? by a larger|grew by a larger|"
                    r"grew faster|relative (increase|change)|trend)\b")
_DIFF = re.compile(r"\b(minus|difference|gap|ratio|divided by|times as)\b")
_COMPARE = re.compile(r"\b(higher|lower|greater|exceed(ed|s)?)\b")


def parse_operation(question_text: str) -> str:
    """Predict the operation from question text alone. Returns ``"unknown"`` if no rule fires."""
    t = question_text.lower()
    if _TREND.search(t):
        return "trend_alignment"
    if _DIFF.search(t):
        return "difference_ratio"
    if _COMPARE.search(t):
        return "aligned_comparison"
    return "unknown"
