"""Pair-training examples from question-conditional labels plus cached frozen embeddings.

Model inputs per example: the question-text embedding, both charts' pixel embeddings and the
operation *parsed from question text*. Labels, pair kinds, reason codes and mutations are kept in
``meta`` for analysis only and never become features. Ambiguous labels are excluded from the loss
and counted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from chord.hashing import stable_hash
from chord.io import read_jsonl
from chord.programs.taxonomy import parse_operation
from chord.retrieval.embed import CachedEmbeddingRetriever, text_key

OPS = {"aligned_comparison": 0, "difference_ratio": 1, "trend_alignment": 2, "unknown": 3}


@dataclass
class PairData:
    q: np.ndarray        # (N, d) question-text embedding
    a: np.ndarray        # (N, d) chart_i pixel embedding
    b: np.ndarray        # (N, d) chart_j pixel embedding
    op: np.ndarray       # (N,) parsed-operation index
    y: np.ndarray        # (N,) 1 = valid, 0 = invalid
    w: np.ndarray        # (N,) loss weight balancing (operation, label)
    meta: list           # analysis only
    counts: dict
    ta: np.ndarray | None = None  # (N, dt) visible-text embedding of chart_i (OCR from pixels)
    tb: np.ndarray | None = None

    def __post_init__(self):
        if self.ta is None:
            self.ta = np.zeros((len(self.y), 0), dtype=np.float32)
            self.tb = np.zeros((len(self.y), 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.y)


def load_index(data_root, ds, index_rel: str) -> CachedEmbeddingRetriever:
    return CachedEmbeddingRetriever(data_root, index_rel).fit_or_load(ds.store.public_corpus())


def dropped_train_lineages(ds, prefix: str | None, keep: int = 0) -> set[str]:
    """Train lineages starting with ``prefix``, minus the first ``keep`` of them in a fixed hash order (the same
    for every model seed, so a few-shot curve varies only the number of in-domain lineages)."""
    if not prefix:
        return set()
    groups = sorted({q.lineage_group for q in ds.questions if q.split == "train" and q.lineage_group.startswith(prefix)},
                    key=lambda g: stable_hash(["keep_lineages", g]))
    return set(groups[keep:])


def build_pair_data(data_root, ds, index: CachedEmbeddingRetriever, split: str,
                    exclude_invalid_twins: bool = False,
                    exclude_twin_negatives: bool = False,
                    text_vecs: np.ndarray | None = None,
                    drop_lineages: set[str] | None = None) -> PairData:
    """Ablations (training split only):

    * ``exclude_invalid_twins``: drop invalid pairs of kind ``twin`` (twin + other gold chart).
      Narrow: twins still appear as negatives in ``within_lineage`` pairs.
    * ``exclude_twin_negatives``: drop every invalid pair containing any counterfactual chart.
      This is ablation D proper: negatives come only from untouched charts (wrong entities).
    """
    emb = dict(zip(index.ids, index.emb))
    questions = {q.question_id: q for q in ds.questions}
    rows = [r for r in read_jsonl(data_root.path(f"{ds.dataset_rel}/labels/pair_labels.jsonl"))
            if r["split"] == split and r["source_group"] not in (drop_lineages or set())]
    counts = Counter(f"{r['pair_kind']}|{r['label']}" for r in rows)

    def has_twin(r):
        return any(ds.store.chart(c).mutation for c in (r["chart_i"], r["chart_j"]))

    keep = [r for r in rows if r["label"] != "ambiguous"
            and not (exclude_invalid_twins and r["pair_kind"] == "twin" and r["label"] == "invalid")
            and not (exclude_twin_negatives and r["label"] == "invalid" and has_twin(r))]
    q, a, b, op, y, meta = [], [], [], [], [], []
    for r in sorted(keep, key=lambda r: (r["question_id"], r["chart_i"], r["chart_j"])):
        text = questions[r["question_id"]].question
        parsed = parse_operation(text)
        q.append(index.queries[text_key(text)])
        a.append(emb[r["chart_i"]])
        b.append(emb[r["chart_j"]])
        op.append(OPS[parsed])
        y.append(1.0 if r["label"] == "valid" else 0.0)
        twin = next((c for c in (r["chart_i"], r["chart_j"])
                     if ds.store.chart(c).mutation), None)
        meta.append({"question_id": r["question_id"], "chart_i": r["chart_i"], "chart_j": r["chart_j"],
                     "pair_kind": r["pair_kind"], "reasons": r["reason_codes"],
                     "operation": r["operation"], "parsed_operation": parsed,
                     "mutation": ds.store.chart(twin).mutation if twin else None,
                     "lineage_group": r["source_group"]})
    ta = tb = None
    if text_vecs is not None:
        tv = dict(zip(index.ids, text_vecs))
        ta = np.stack([tv[m["chart_i"]] for m in meta]).astype(np.float32)
        tb = np.stack([tv[m["chart_j"]] for m in meta]).astype(np.float32)
    y_arr, op_arr = np.array(y, dtype=np.float32), np.array(op, dtype=np.int64)
    cells = Counter(zip(op_arr.tolist(), y_arr.tolist()))
    w = np.array([len(y_arr) / (len(cells) * cells[(o, t)]) for o, t in zip(op_arr, y_arr)],
                 dtype=np.float32)
    return PairData(np.stack(q).astype(np.float32), np.stack(a).astype(np.float32),
                    np.stack(b).astype(np.float32), op_arr, y_arr, w, meta,
                    {"by_kind_label": dict(counts), "kept": len(keep),
                     "excluded_ambiguous": sum(1 for r in rows if r["label"] == "ambiguous"),
                     "excluded_by_ablation": len(rows) - len(keep)
                                             - sum(1 for r in rows if r["label"] == "ambiguous"),
                     "positives": int(y_arr.sum())}, ta, tb)
