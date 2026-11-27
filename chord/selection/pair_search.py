"""Question-conditioned two-chart selection by exact enumeration over the top-K candidate pool.

    score(q,i,j) = alpha * (r(q,i) + r(q,j)) + beta * compat(q, op(q), i, j) - gamma * redundancy(i,j)

Relevance is min-max normalized within the pool. The selector can only ever return charts from
``candidates``; it never sees gold labels. A pair scorer receives the public question, the
operation *parsed from text*, and candidate pairs.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Protocol

from chord.programs.taxonomy import parse_operation
from chord.provenance import PublicCorpus
from chord.schemas import PublicQuestion, SelectionRecord


class PairScorer(Protocol):
    name: str

    def score_pairs(self, question: PublicQuestion, operation: str,
                    pairs: list[tuple[str, str]]) -> list[float]:
        """Compatibility in [0, 1] for each unordered pair, same order as ``pairs``."""


@dataclass(frozen=True)
class SelectionWeights:
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    abstain_below: float | None = None   # abstain if best compatibility < this


class SelectionError(RuntimeError):
    pass


def _normalize(cands: list[tuple[str, float]]) -> dict[str, float]:
    vals = [s for _, s in cands]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {c: 1.0 for c, _ in cands}
    return {c: (s - lo) / (hi - lo) for c, s in cands}


def _redundancy(i: str, j: str, corpus: PublicCorpus | None) -> float:
    if corpus is None:
        return 0.0
    return 1.0 if corpus[i].image_sha256 == corpus[j].image_sha256 else 0.0


def select_evidence(question: PublicQuestion, candidates: list[tuple[str, float]],
                    pair_scorer: PairScorer | None = None, budget: int = 2,
                    weights: SelectionWeights = SelectionWeights(), method: str | None = None,
                    corpus: PublicCorpus | None = None) -> SelectionRecord:
    if type(question) is not PublicQuestion:
        raise TypeError("select_evidence accepts only PublicQuestion (no gold program)")
    if budget != 2 and pair_scorer is not None:
        raise NotImplementedError("pair selection is implemented for budget=2 only")
    t0 = time.perf_counter()
    op = parse_operation(question.question)
    cand_ids = [c for c, _ in candidates]
    if len(set(cand_ids)) != len(cand_ids):
        raise SelectionError("duplicate candidate ids")
    rel = _normalize(candidates) if candidates else {}
    method = method or ("independent_top%d" % budget if pair_scorer is None else
                        f"pair_{pair_scorer.name}")

    if pair_scorer is None or len(cand_ids) < 2:
        selected = cand_ids[:budget]
        rec = SelectionRecord(question.question_id, method, cand_ids, selected,
                              {c: rel[c] for c in selected}, None, None,
                              {"rank": list(range(len(selected)))}, op, None, False,
                              (time.perf_counter() - t0) * 1000)
        return rec

    pairs = list(itertools.combinations(cand_ids, 2))
    compat = pair_scorer.score_pairs(question, op, pairs)
    if len(compat) != len(pairs):
        raise SelectionError("pair scorer returned wrong number of scores")
    rank_of = {c: k for k, c in enumerate(cand_ids)}
    best = None
    for (i, j), p in zip(pairs, compat):
        s = (weights.alpha * (rel[i] + rel[j]) + weights.beta * p
             - weights.gamma * _redundancy(i, j, corpus))
        key = (-s, rank_of[i] + rank_of[j], i, j)  # deterministic tie-break
        if best is None or key < best[0]:
            best = (key, i, j, s, p)
    _, i, j, s, p = best
    abstain = weights.abstain_below is not None and p < weights.abstain_below
    selected = [] if abstain else sorted([i, j], key=lambda c: rank_of[c])
    if not set(selected) <= set(cand_ids):
        raise SelectionError("selector returned a chart outside the candidate pool")
    comps = {"alpha_relevance": weights.alpha * (rel[i] + rel[j]), "beta_compat": weights.beta * p,
             "gamma_redundancy": weights.gamma * _redundancy(i, j, corpus), "best_pair": [i, j]}
    return SelectionRecord(question.question_id, method, cand_ids, selected,
                           {c: rel[c] for c in (i, j)}, float(p), float(s), comps, op,
                           predicted_alignment(pair_scorer, question, selected),
                           abstain, (time.perf_counter() - t0) * 1000)


def predicted_alignment(scorer, question: PublicQuestion, selected: list[str]) -> dict | None:
    """The scorer's alignment output for the chosen set, when it has one (the derender-then-join scorer's
    ``alignment_plan``: required cells with the member chart supplying each); None for edge-only scorers."""
    plan = getattr(scorer, "alignment_plan", None)
    return plan(question, selected) if plan is not None and selected else None
