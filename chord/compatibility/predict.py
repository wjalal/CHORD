"""Learned pair scorer for the selector: calibrated P(valid | question text, parsed op, pixels)."""

from __future__ import annotations

from pathlib import Path

import torch

from chord.compatibility.labels import OPS
from chord.compatibility.model import PairMLP
from chord.retrieval.embed import (CachedEmbeddingRetriever, IndexMismatchError, load_chart_texts,
                                   text_key)
from chord.schemas import PublicQuestion


class LearnedPairScorer:
    uses_private_provenance = False

    def __init__(self, data_root, model_rel: str, index: CachedEmbeddingRetriever,
                 device: str = "auto", name: str | None = None):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        ck = torch.load(data_root.path(f"{model_rel}/model.pt"), map_location=self.device,
                        weights_only=False)
        if ck["index_charts"] != index.manifest["charts"] or ck["revision"] != index.manifest["revision"]:
            raise IndexMismatchError(f"{model_rel} was trained on a different embedding index")
        self.model = PairMLP(**ck["model_config"]).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.temperature = float(ck["temperature"])
        self.threshold = float(ck["threshold"])
        self.emb = {c: torch.from_numpy(v) for c, v in zip(index.ids, index.emb)}
        self.queries = index.queries
        self.text = None
        if ck.get("ocr_text"):
            tv = load_chart_texts(data_root, ck["index_rel"], index.ids)
            self.text = {c: torch.from_numpy(v) for c, v in zip(index.ids, tv)}
        self.name = name or f"learned_{Path(model_rel).name}"

    @classmethod
    def from_run(cls, data_root, model_rel: str, corpus, device: str = "auto",
                 query_runs: list[str] | None = None) -> "LearnedPairScorer":
        """Load the model and the embedding index it was trained on (recorded in model.pt).
        ``query_runs`` add question vectors for texts the index never saw (``encode-queries``)."""
        ck = torch.load(data_root.path(f"{model_rel}/model.pt"), map_location="cpu", weights_only=False)
        index = CachedEmbeddingRetriever(data_root, ck["index_rel"]).fit_or_load(corpus)
        for rel in query_runs or []:
            index.add_queries(data_root, rel)
        return cls(data_root, model_rel, index, device)

    @torch.no_grad()
    def score_pairs(self, question: PublicQuestion, operation: str,
                    pairs: list[tuple[str, str]]) -> list[float]:
        if type(question) is not PublicQuestion:
            raise TypeError("LearnedPairScorer accepts only PublicQuestion")
        if not pairs:
            return []
        n = len(pairs)
        qv = torch.from_numpy(self.queries[text_key(question.question)]).to(self.device)
        a = torch.stack([self.emb[i] for i, _ in pairs]).to(self.device)
        b = torch.stack([self.emb[j] for _, j in pairs]).to(self.device)
        op = torch.full((n,), OPS.get(operation, OPS["unknown"]), dtype=torch.long, device=self.device)
        ta = tb = None
        if self.text is not None:
            ta = torch.stack([self.text[i] for i, _ in pairs]).to(self.device)
            tb = torch.stack([self.text[j] for _, j in pairs]).to(self.device)
        logits = self.model(qv.expand(n, -1), a, b, op, ta, tb)
        return torch.sigmoid(logits / self.temperature).cpu().tolist()
