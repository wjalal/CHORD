"""Private provenance store and the public corpus view handed to inference code."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from chord.io import read_jsonl, read_parquet
from chord.schemas import ChartProvenance, QuestionRecord, RetrievalChart, from_dict
from chord.storage import DataRoot


class ForeignKeyError(ValueError):
    pass


class PublicCorpus:
    """Immutable collection of public chart records. Rejects private records at construction."""

    def __init__(self, charts: Iterable[RetrievalChart]):
        charts = tuple(charts)
        for c in charts:
            if type(c) is not RetrievalChart:
                raise TypeError(
                    f"PublicCorpus accepts only RetrievalChart, got {type(c).__name__}; "
                    "call ChartProvenance.to_public() first"
                )
        ids = [c.chart_id for c in charts]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chart_id in corpus")
        # Order by chart_id so manifest order cannot change downstream results.
        self._charts = tuple(sorted(charts, key=lambda c: c.chart_id))
        self._by_id = {c.chart_id: c for c in self._charts}

    def __iter__(self) -> Iterator[RetrievalChart]:
        return iter(self._charts)

    def __len__(self) -> int:
        return len(self._charts)

    def __contains__(self, chart_id: str) -> bool:
        return chart_id in self._by_id

    def __getitem__(self, chart_id: str) -> RetrievalChart:
        return self._by_id[chart_id]

    def ids(self) -> list[str]:
        return [c.chart_id for c in self._charts]

    def subset(self, chart_ids: Iterable[str]) -> "PublicCorpus":
        return PublicCorpus(self._by_id[i] for i in chart_ids)


class ProvenanceStore:
    """Private ground truth: provenance records and their displayed-data tables.

    Only data generation, label building and the evaluation oracle may hold one of these.
    """

    def __init__(self, charts: Iterable[ChartProvenance], data_root: DataRoot | None = None,
                 tables: dict[str, pd.DataFrame] | None = None):
        self.charts: dict[str, ChartProvenance] = {}
        for c in charts:
            if c.chart_id in self.charts:
                raise ValueError(f"duplicate chart_id {c.chart_id}")
            self.charts[c.chart_id] = c
        self.data_root = data_root
        self._tables: dict[str, pd.DataFrame] = dict(tables or {})
        self._points: dict[str, frozenset] = {}

    def __contains__(self, chart_id: str) -> bool:
        return chart_id in self.charts

    def chart(self, chart_id: str) -> ChartProvenance:
        return self.charts[chart_id]

    def table(self, chart_id: str) -> pd.DataFrame:
        if chart_id not in self._tables:
            if self.data_root is None:
                raise ForeignKeyError(f"no in-memory table for {chart_id} and no data root")
            self._tables[chart_id] = read_parquet(self.data_root.path(self.charts[chart_id].table_ref))
        return self._tables[chart_id]

    def points(self, chart_id: str) -> frozenset:
        """Cached {(measure_id, entity_id, year)} actually present in the chart's rows."""
        if chart_id not in self._points:
            t = self.table(chart_id)
            self._points[chart_id] = frozenset(
                zip(t["measure_id"], t["entity_id"], t["year"].astype(int)))
        return self._points[chart_id]

    def public_corpus(self, chart_ids: Iterable[str] | None = None) -> PublicCorpus:
        ids = [i for i, c in self.charts.items() if c.in_corpus] if chart_ids is None else chart_ids
        return PublicCorpus(self.charts[i].to_public() for i in ids)

    def ids_in_split(self, split: str) -> list[str]:
        return sorted(i for i, c in self.charts.items() if c.split == split)

    @classmethod
    def load(cls, data_root: DataRoot, provenance_jsonl: str | Path) -> "ProvenanceStore":
        rows = read_jsonl(data_root.path(provenance_jsonl))
        return cls([from_dict(ChartProvenance, r) for r in rows], data_root=data_root)


def check_foreign_keys(store: ProvenanceStore, questions: Iterable[QuestionRecord],
                       check_files: bool = True) -> None:
    """Every referenced chart exists, splits agree, and referenced files exist on disk."""
    for c in store.charts.values():
        for parent in c.parents + ([c.counterfactual_of] if c.counterfactual_of else []):
            if parent not in store:
                raise ForeignKeyError(f"{c.chart_id}: unknown parent {parent}")
            if store.chart(parent).split != c.split:
                raise ForeignKeyError(f"{c.chart_id}: split differs from parent {parent}")
        if check_files and store.data_root is not None:
            for rel in (c.image_path, c.table_ref, c.render_spec_path):
                if not store.data_root.path(rel).exists():
                    raise ForeignKeyError(f"{c.chart_id}: missing file {rel}")
    seen = set()
    for q in questions:
        if q.question_id in seen:
            raise ForeignKeyError(f"duplicate question_id {q.question_id}")
        seen.add(q.question_id)
        refs = list(q.gold_chart_ids) + list(q.adversarial_chart_ids) + list(
            q.valid_lookalike_chart_ids) + [c for s in q.alternate_evidence_sets for c in s]
        for cid in refs:
            if cid not in store:
                raise ForeignKeyError(f"{q.question_id}: unknown chart {cid}")
        for cid in q.gold_chart_ids:
            if store.chart(cid).split != q.split:
                raise ForeignKeyError(f"{q.question_id}: gold chart {cid} in another split")
