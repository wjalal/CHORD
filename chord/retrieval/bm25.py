"""Okapi BM25 over *visible* chart text (rendered title and accompanying caption) only.

Charts with neither title nor caption get an empty document and score 0. No OCR yet: when OCR is
added it must read the input pixels and is reported as a separate modality.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from chord.provenance import PublicCorpus
from chord.retrieval.base import Retriever, rank

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever(Retriever):
    name = "bm25_visible_text"
    modality = "visible_title+caption"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        super().__init__()
        self.k1, self.b = k1, b

    def _document(self, c) -> str:
        return " ".join(t for t in (c.visible_title, c.caption) if t)

    def _fit(self, corpus: PublicCorpus, cache_dir) -> None:
        self.docs = {}
        for c in corpus:
            self.docs[c.chart_id] = Counter(tokenize(self._document(c)))
        self.lengths = {cid: sum(tf.values()) for cid, tf in self.docs.items()}
        self.avgdl = (sum(self.lengths.values()) / len(self.lengths)) if self.lengths else 0.0
        df = Counter()
        for tf in self.docs.values():
            df.update(tf.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, question_text: str) -> dict[str, float]:
        q_terms = tokenize(question_text)
        scores = {}
        for cid, tf in self.docs.items():
            dl = self.lengths[cid]
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                    s += self.idf[t] * f * (self.k1 + 1) / norm
            scores[cid] = s
        return scores

    def retrieve(self, question_text: str, k: int) -> list[tuple[str, float]]:
        return rank(self.score(question_text), k)


class OCRBM25Retriever(BM25Retriever):
    """BM25 over visible title/caption plus text transcribed from each chart's own pixels."""

    name = "bm25_visible_text_ocr"
    modality = "visible_title+caption+ocr_from_pixels"

    def __init__(self, ocr_texts: dict[str, str], **kw):
        super().__init__(**kw)
        self.ocr_texts = ocr_texts

    def _document(self, c) -> str:
        return " ".join([super()._document(c), self.ocr_texts.get(c.chart_id, "")])
