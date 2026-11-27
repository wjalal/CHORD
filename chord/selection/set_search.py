"""Stage B: question-conditioned evidence-SET selection with an adaptive size (2 or 3).

Exact enumeration of all subsets of size 2..max_size among the top-k candidates
(k=12 -> 66 pairs + 220 triples), scored as

    score(S) = alpha * mean_{i in S} r(q, i) + beta * P(S is valid | q, op)

Mean (not summed) relevance keeps larger sets from winning by size. The scorer sees only the
public question, the operation parsed from text, and candidate IDs.
"""

from __future__ import annotations

import itertools
import time
from typing import Protocol

from chord.programs.oracle import validate_evidence_set
from chord.programs.taxonomy import parse_operation
from chord.schemas import PublicQuestion, SelectionRecord
from chord.selection.pair_search import SelectionError, SelectionWeights, _normalize, predicted_alignment


class SetScorer(Protocol):
    name: str

    def score_sets(self, question: PublicQuestion, operation: str,
                   sets: list[tuple[str, ...]]) -> list[float]:
        """P(valid) in [0, 1] for each candidate set."""


def select_set(question: PublicQuestion, candidates: list[tuple[str, float]], scorer: SetScorer,
               max_size: int = 3, k: int = 12, weights: SelectionWeights = SelectionWeights(),
               method: str | None = None) -> SelectionRecord:
    if type(question) is not PublicQuestion:
        raise TypeError("select_set accepts only PublicQuestion")
    t0 = time.perf_counter()
    op = parse_operation(question.question)
    cands = candidates[:k]
    ids = [c for c, _ in cands]
    rel = _normalize(cands) if cands else {}
    rank = {c: n for n, c in enumerate(ids)}
    sets = [s for size in range(2, max_size + 1) for s in itertools.combinations(ids, size)]
    method = method or f"set_{scorer.name}"
    if not sets:
        return SelectionRecord(question.question_id, method, ids, [], {}, None, None, {}, op, None,
                               True, (time.perf_counter() - t0) * 1000)
    probs = scorer.score_sets(question, op, sets)
    if len(probs) != len(sets):
        raise SelectionError("set scorer returned wrong number of scores")
    best = min(((-(weights.alpha * sum(rel[c] for c in s) / len(s) + weights.beta * p),
                 len(s), sum(rank[c] for c in s), s, p) for s, p in zip(sets, probs)))
    neg_score, _, _, s, p = best
    abstain = weights.abstain_below is not None and p < weights.abstain_below
    selected = [] if abstain else sorted(s, key=lambda c: rank[c])
    if not set(selected) <= set(ids):
        raise SelectionError("selector returned a chart outside the candidate pool")
    return SelectionRecord(question.question_id, method, ids, selected, {c: rel[c] for c in s},
                           float(p), float(-neg_score),
                           {"set_size": len(s), "mean_relevance": sum(rel[c] for c in s) / len(s)},
                           op, predicted_alignment(scorer, question, selected), abstain,
                           (time.perf_counter() - t0) * 1000)


_FORK_STATE: dict = {}


def _select_one(qid: str) -> tuple[str, SelectionRecord]:
    st = _FORK_STATE
    return qid, select_set(st["questions"][qid], st["pools"][qid], st["scorer"], k=st["k"], method=st["method"])


def select_sets_parallel(questions: list[PublicQuestion], pools: dict, scorer: SetScorer, k: int,
                         method: str, workers: int = 1) -> dict[str, SelectionRecord]:
    """``select_set`` for many questions with a CPU-only scorer (e.g. the oracle), fanned out over
    forked workers. Selections are identical to the serial loop; only ``latency_ms`` differs.
    Fork before any CUDA model is loaded: workers inherit the scorer and pools copy-on-write."""
    if workers <= 1 or len(questions) < 2:
        return {q.question_id: select_set(q, pools[q.question_id], scorer, k=k, method=method)
                for q in questions}
    import multiprocessing as mp

    _FORK_STATE.update(questions={q.question_id: q for q in questions}, pools=pools, scorer=scorer,
                       k=k, method=method)
    try:
        with mp.get_context("fork").Pool(workers) as p:
            out = dict(p.imap_unordered(_select_one, [q.question_id for q in questions], chunksize=1))
    finally:
        _FORK_STATE.clear()
    return {q.question_id: out[q.question_id] for q in questions}


class OracleSetScorer:
    """UPPER BOUND ONLY: reads gold programs and provenance."""

    name = "oracle_set_UPPER_BOUND"
    uses_private_provenance = True
    SCORE = {"valid": 1.0, "ambiguous": 0.5, "invalid": 0.0}

    def __init__(self, store, questions: dict, *, i_understand_this_is_an_upper_bound: bool = False):
        if not i_understand_this_is_an_upper_bound:
            raise PermissionError("OracleSetScorer reads gold provenance; upper-bound use only")
        self.store, self.questions = store, questions

    def score_sets(self, question, operation, sets):
        """1.0 minimal valid, 0.75 valid with a redundant member, 0.5 ambiguous, 0.0 invalid."""
        q = self.questions[question.question_id]
        out = []
        for s in sets:
            score = self.SCORE[validate_evidence_set(q, list(s), self.store).status]
            if score == 1.0 and len(s) > 2 and any(
                    validate_evidence_set(q, list(sub), self.store).status == "valid"
                    for sub in itertools.combinations(s, len(s) - 1)):
                score = 0.75
            out.append(score)
        return out


class HybridSetScorer:
    """2-chart sets scored by a learned pair model, 3-chart sets by a learned set model; the size
    decision falls out of comparing their calibrated probabilities."""

    def __init__(self, pair_scorer, set_scorer):
        self.pair, self.set = pair_scorer, set_scorer
        self.name = f"hybrid_{pair_scorer.name}+{set_scorer.name}"

    def score_sets(self, question, operation, sets):
        pairs = [s for s in sets if len(s) == 2]
        bigger = [s for s in sets if len(s) > 2]
        p = dict(zip(pairs, self.pair.score_pairs(question, operation, pairs))) if pairs else {}
        p.update(zip(bigger, self.set.score_sets(question, operation, bigger)) if bigger else {})
        return [p[s] for s in sets]


class PairAsSetScorer:
    """Ablation: a set's score is the mean pairwise compatibility (cannot see union coverage)."""

    def __init__(self, pair_scorer):
        self.pair_scorer = pair_scorer
        self.name = f"pairwise_mean_{pair_scorer.name}"

    def score_sets(self, question, operation, sets):
        pairs = sorted({p for s in sets for p in itertools.combinations(s, 2)})
        probs = dict(zip(pairs, self.pair_scorer.score_pairs(question, operation, pairs)))
        return [sum(probs[p] for p in itertools.combinations(s, 2)) / (len(s) * (len(s) - 1) / 2)
                for s in sets]
