"""Reciprocal-rank fusion of several retrievers (each sees only the public corpus)."""

from __future__ import annotations

from chord.retrieval.base import Retriever, rank


class RRFRetriever(Retriever):
    """score(c) = sum_r 1 / (k0 + rank_r(c)) over each part's top ``depth`` (ranks start at 1)."""

    def __init__(self, parts: list[Retriever], k0: int = 60, depth: int = 200):
        super().__init__()
        self.parts, self.k0, self.depth = parts, k0, depth
        self.name = "rrf_" + "+".join(p.name for p in parts)
        self.modality = "+".join(p.modality for p in parts)

    def _fit(self, corpus, cache_dir) -> None:
        for p in self.parts:
            if p.corpus is None:
                p.fit_or_load(corpus, cache_dir)

    def retrieve(self, question_text: str, k: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for p in self.parts:
            for r, (cid, _) in enumerate(p.retrieve(question_text, self.depth), start=1):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.k0 + r)
        return rank(scores, k)


class EntityDecomposedRetriever(Retriever):
    """Per-entity query decomposition: the full question plus one sub-query per entity mention
    (the question with the *other* mentions removed), fused by RRF. Entity mentions come from
    ``coverage.slots`` (corpus OCR gazetteer), so it uses only public text. Targets partial
    charts that cover a subset of the question's entities and rank low for the full query."""

    def __init__(self, base: Retriever, coverage, k0: int = 60, depth: int = 200):
        super().__init__()
        self.base, self.coverage, self.k0, self.depth = base, coverage, k0, depth
        self.name = f"{base.name}_decomp"
        self.modality = base.modality

    def _fit(self, corpus, cache_dir) -> None:
        if self.base.corpus is None:
            self.base.fit_or_load(corpus, cache_dir)

    def subqueries(self, question_text: str) -> list[str]:
        spans = self.coverage.slot_spans(question_text)
        if len(spans) < 2:
            return [question_text]
        out = [question_text]
        for keep in range(len(spans)):
            q = question_text
            for i, (a, b, _) in sorted(enumerate(spans), key=lambda t: -t[1][0]):  # right to left
                if i != keep:
                    q = q[:a] + " " + q[b:]
            out.append(q)
        return out

    def retrieve(self, question_text: str, k: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for q in self.subqueries(question_text):
            for r, (cid, _) in enumerate(self.base.retrieve(q, self.depth), start=1):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.k0 + r)
        return rank(scores, k)
