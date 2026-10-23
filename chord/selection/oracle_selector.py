"""Oracle compatibility scorer: UPPER BOUND ONLY, not a deployable baseline.

It reads private provenance and the gold program, so it must never be reported as a visual
method. It still only scores pairs drawn from the candidate pool it is given, so it measures the
ceiling of selection at identical top-K, not of retrieval.
"""

from __future__ import annotations

from chord.hashing import stable_hash
from chord.programs.oracle import validate_alignment
from chord.provenance import ProvenanceStore
from chord.schemas import PublicQuestion, QuestionRecord

STATUS_SCORE = {"valid": 1.0, "ambiguous": 0.5, "invalid": 0.0}


class OracleCompatibilityScorer:
    name = "oracle_compat_UPPER_BOUND"
    uses_private_provenance = True

    def __init__(self, store: ProvenanceStore, questions: dict[str, QuestionRecord],
                 *, i_understand_this_is_an_upper_bound: bool = False):
        if not i_understand_this_is_an_upper_bound:
            raise PermissionError("OracleCompatibilityScorer reads gold provenance; construct it "
                                  "only for upper-bound evaluation")
        self.store, self.questions = store, questions

    def score_pairs(self, question: PublicQuestion, operation: str,
                    pairs: list[tuple[str, str]]) -> list[float]:
        q = self.questions[question.question_id]
        return [STATUS_SCORE[validate_alignment(q, self.store.chart(i), self.store.chart(j),
                                                self.store).status] for i, j in pairs]


class RandomPairScorer:
    """Relevance + random edges control."""

    name = "random_edges"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def score_pairs(self, question, operation, pairs):
        return [int(stable_hash([self.seed, question.question_id, sorted(p)], 8), 16) / 16**8
                for p in pairs]
