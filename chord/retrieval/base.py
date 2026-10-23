"""Common retriever interface. Retrievers see only a ``PublicCorpus`` and question text."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from chord.hashing import stable_hash
from chord.provenance import PublicCorpus
from chord.schemas import PublicQuestion


class Retriever(ABC):
    name: str = "base"
    modality: str = "none"   # recorded in results: which public inputs the method used

    def __init__(self):
        self.corpus: PublicCorpus | None = None

    def fit_or_load(self, corpus: PublicCorpus, cache_dir: str | Path | None = None) -> "Retriever":
        if not isinstance(corpus, PublicCorpus):
            raise TypeError("retrievers accept only a PublicCorpus (no private provenance)")
        self.corpus = corpus
        self._fit(corpus, cache_dir)
        return self

    def _fit(self, corpus: PublicCorpus, cache_dir) -> None:
        pass

    @abstractmethod
    def retrieve(self, question_text: str, k: int) -> list[tuple[str, float]]:
        """Top-k (chart_id, score), sorted by score desc then chart_id asc."""

    def index_hash(self) -> str:
        assert self.corpus is not None
        return stable_hash({"method": self.name,
                            "charts": [(c.chart_id, c.image_sha256) for c in self.corpus]}, 16)


def rank(scores: dict[str, float], k: int) -> list[tuple[str, float]]:
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


class RandomRetriever(Retriever):
    """Reproducible random baseline: scores depend only on (seed, question text, chart id)."""

    name = "random"

    def __init__(self, seed: int = 0):
        super().__init__()
        self.seed = seed

    def retrieve(self, question_text: str, k: int) -> list[tuple[str, float]]:
        q = stable_hash(question_text, 16)
        scores = {c.chart_id: int(stable_hash([self.seed, q, c.chart_id], 12), 16) / 16**12
                  for c in self.corpus}
        return rank(scores, k)


def retrieve_all(retriever: Retriever, questions: list[PublicQuestion], k: int) -> dict:
    for q in questions:
        if type(q) is not PublicQuestion:
            raise TypeError("retrieve_all accepts only PublicQuestion records")
    return {q.question_id: retriever.retrieve(q.question, k) for q in questions}
