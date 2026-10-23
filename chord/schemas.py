"""Versioned record schemas.

Private records (``ChartProvenance``, ``QuestionRecord``, ``PairLabel``) are ground truth for data
generation, training labels and the evaluation oracle. Public records (``RetrievalChart``,
``PublicQuestion``) are the only things retrievers, pair models and selectors may receive. Public
records refuse access to private field names with ``HiddenProvenanceError`` so an accidental
``chart.unit`` in model code fails loudly instead of silently leaking labels.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Optional, TypeVar

from chord import SCHEMA_VERSION
from chord.programs.taxonomy import LABELS, OPERATIONS, SPLITS


class HiddenProvenanceError(PermissionError):
    """Raised when inference-side code touches a private provenance/gold field."""


class RecordError(ValueError):
    pass


T = TypeVar("T")


def to_dict(record: Any) -> dict:
    return dataclasses.asdict(record)


def from_dict(cls: type[T], data: dict) -> T:
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise RecordError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
    obj = cls(**data)
    validate = getattr(obj, "validate", None)
    if validate:
        validate()
    return obj


# --------------------------------------------------------------------------- charts


@dataclass
class ChartProvenance:
    """Private: everything known about how a chart was produced. Never a model input."""

    chart_id: str
    image_path: str            # data-root-relative
    image_sha256: str
    visible_title: Optional[str]
    caption: Optional[str]
    split: str
    lineage_group: str
    source_id: str
    source_table_id: str
    measure_id: str
    concept_id: str
    entity_keys: list[str]
    time_start: int
    time_end: int
    time_granularity: str
    unit: str
    unit_dimension: str
    normalization: str
    transform: str             # display transform: "none" | "log_display"
    chart_type: str            # "line" | "grouped_bar"
    style_theme: str
    render_seed: int
    render_version: str
    render_spec_path: str
    table_ref: str             # data-root-relative parquet of exactly the displayed rows
    parents: list[str] = field(default_factory=list)
    counterfactual_of: Optional[str] = None
    mutation: Optional[str] = None
    schema_version: str = SCHEMA_VERSION
    in_corpus: bool = True     # False: ground-truth-only chart withheld from the retrieval corpus

    def validate(self) -> None:
        if self.split not in SPLITS:
            raise RecordError(f"{self.chart_id}: bad split {self.split}")
        if self.chart_type not in ("line", "grouped_bar"):
            raise RecordError(f"{self.chart_id}: bad chart_type {self.chart_type}")
        if self.transform not in ("none", "log_display"):
            raise RecordError(f"{self.chart_id}: bad transform {self.transform}")
        if self.time_start > self.time_end:
            raise RecordError(f"{self.chart_id}: time_start > time_end")
        if not self.entity_keys:
            raise RecordError(f"{self.chart_id}: no entities")
        if (self.counterfactual_of is None) != (self.mutation is None):
            raise RecordError(f"{self.chart_id}: counterfactual_of and mutation must co-occur")

    def to_public(self) -> "RetrievalChart":
        return RetrievalChart(
            chart_id=self.chart_id,
            image_path=self.image_path,
            image_sha256=self.image_sha256,
            visible_title=self.visible_title,
            caption=self.caption,
        )


@dataclass(frozen=True)
class RetrievalChart:
    """Public: pixels plus text that is visibly present on/with the chart."""

    chart_id: str
    image_path: str
    image_sha256: str
    visible_title: Optional[str]   # only when the title is rendered in the image
    caption: Optional[str]         # only when a caption accompanies the image

    def __getattr__(self, name: str) -> Any:
        if name in PRIVATE_CHART_FIELDS:
            raise HiddenProvenanceError(
                f"RetrievalChart.{name} is private provenance and unavailable at inference"
            )
        raise AttributeError(name)


PUBLIC_CHART_FIELDS = frozenset(f.name for f in dataclasses.fields(RetrievalChart))
PRIVATE_CHART_FIELDS = frozenset(
    f.name for f in dataclasses.fields(ChartProvenance)
) - PUBLIC_CHART_FIELDS


@dataclass
class MutationSpec:
    """Private: how a counterfactual twin differs from its parent."""

    chart_id: str
    counterfactual_of: str
    mutation: str
    params: dict


# --------------------------------------------------------------------------- questions


@dataclass
class QuestionRecord:
    """Private: the executable program, gold evidence and gold answer for one question."""

    question_id: str
    question: str
    operation: str
    requested_measures: list[str]          # ordered roles: [a, b]
    gold_chart_ids: list[str]              # ordered by role
    alignment: dict
    program: dict
    gold_answer: Any
    answer_type: str                       # "entity" | "measure" | "number"
    answer_tolerance: float
    adversarial_chart_ids: list[str]       # planted twins that are INVALID for this question
    valid_lookalike_chart_ids: list[str]   # visual variants that remain VALID for this question
    alternate_evidence_sets: list[list[str]]  # other minimal sufficient sets (oracle-verified)
    ambiguous_chart_ids: list[str]
    lineage_group: str
    split: str
    template_id: str
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if self.operation not in OPERATIONS:
            raise RecordError(f"{self.question_id}: bad operation {self.operation}")
        if self.split not in SPLITS:
            raise RecordError(f"{self.question_id}: bad split {self.split}")
        n = len(self.gold_chart_ids)
        if n not in (2, 3) or len(set(self.gold_chart_ids)) != n:
            raise RecordError(f"{self.question_id}: need 2 or 3 distinct gold charts")
        if len(self.requested_measures) != 2:
            raise RecordError(f"{self.question_id}: need exactly 2 requested measures")
        if self.answer_type not in ("entity", "measure", "number"):
            raise RecordError(f"{self.question_id}: bad answer_type {self.answer_type}")
        overlap = set(self.adversarial_chart_ids) & set(self.gold_chart_ids)
        if overlap:
            raise RecordError(f"{self.question_id}: gold charts listed as adversarial: {overlap}")

    def to_public(self) -> "PublicQuestion":
        return PublicQuestion(question_id=self.question_id, question=self.question)


@dataclass(frozen=True)
class PublicQuestion:
    question_id: str
    question: str

    def __getattr__(self, name: str) -> Any:
        if name in PRIVATE_QUESTION_FIELDS:
            raise HiddenProvenanceError(
                f"PublicQuestion.{name} is gold/program information unavailable at inference"
            )
        raise AttributeError(name)


PRIVATE_QUESTION_FIELDS = frozenset(f.name for f in dataclasses.fields(QuestionRecord)) - {
    "question_id", "question"
}


# --------------------------------------------------------------------------- labels/verdicts


@dataclass
class AlignmentVerdict:
    status: str                         # valid | invalid | ambiguous
    operation: str
    reason_codes: list[str]
    role_assignment: dict               # role ("a"/"b") -> chart_id, when determinable
    entity_key: Optional[str] = None
    time_key: Optional[str] = None
    aligned_entities: list[str] = field(default_factory=list)
    aligned_years: list[int] = field(default_factory=list)
    conversions: list[dict] = field(default_factory=list)
    program_executable: bool = False
    computed_answer: Any = None
    answer_matches_gold: Optional[bool] = None

    def validate(self) -> None:
        if self.status not in LABELS:
            raise RecordError(f"bad verdict status {self.status}")


@dataclass
class PairLabel:
    question_id: str
    chart_i: str
    chart_j: str
    operation: str
    label: str
    alignment_axes: list[str]
    reason_codes: list[str]
    pair_kind: str          # gold | twin | lookalike | topical | easy
    source_group: str
    split: str

    def validate(self) -> None:
        if self.label not in LABELS:
            raise RecordError(f"bad pair label {self.label}")


@dataclass
class SelectionRecord:
    question_id: str
    method: str
    candidate_ids: list[str]
    selected_chart_ids: list[str]
    relevances: dict
    pair_compatibility: Optional[float]
    score: Optional[float]
    score_components: dict
    operation_estimate: str
    predicted_alignment: Optional[dict]   # None = edge-only model; Alignment-F1 unavailable
    abstained: bool
    latency_ms: float
