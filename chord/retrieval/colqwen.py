"""Late-interaction visual retrieval with frozen ColQwen2 (the implementation plan's visual baseline; ColPali family).

Each chart image and each question become sets of token vectors, and a chart's score is MaxSim: for every question
token its best-matching image token, summed. Unlike BM25 over transcribed text, this does not need the question's words
to appear in the chart. ``colqwen-rank`` writes each question's ranking; :class:`PrecomputedRetriever` serves it to the
evaluations (alone, or fused with BM25 by ``fusion.RRFRetriever``). Inputs are public: pixels and question text only.
"""

from __future__ import annotations

import numpy as np
import torch

from chord.io import read_jsonl
from chord.provenance import PublicCorpus
from chord.retrieval.base import Retriever, rank

MODEL_ID = "vidore/colqwen2-v1.0-hf"


def maxsim(query: torch.Tensor, images: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``query`` (Q, D), ``images`` (N, T, D), ``mask`` (N, T) True on real tokens -> scores (N)."""
    sims = torch.einsum("qd,ntd->nqt", query.to(images.dtype), images)
    sims = sims.masked_fill(~mask[:, None, :], float("-inf"))
    return sims.max(dim=2).values.sum(dim=1)


class ColQwenEncoder:
    def __init__(self, model_id: str = MODEL_ID, offline: bool = False, device: str = "cuda"):
        from huggingface_hub import snapshot_download
        from transformers import ColQwen2ForRetrieval, ColQwen2Processor

        local = snapshot_download(model_id, local_files_only=offline)
        self.model_id, self.revision, self.device = model_id, local.rstrip("/").split("/")[-1], device
        self.model = ColQwen2ForRetrieval.from_pretrained(local, dtype=torch.bfloat16).to(device).eval()
        self.processor = ColQwen2Processor.from_pretrained(local)

    @torch.inference_mode()
    def images(self, images: list) -> list[torch.Tensor]:
        batch = self.processor(images=images, return_tensors="pt").to(self.device)
        emb = self.model(**batch).embeddings
        mask = batch["attention_mask"].bool()
        return [e[m].float().cpu() for e, m in zip(emb, mask)]

    @torch.inference_mode()
    def queries(self, texts: list[str]) -> list[torch.Tensor]:
        batch = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        emb = self.model(**batch).embeddings
        mask = batch["attention_mask"].bool()
        return [e[m].float().cpu() for e, m in zip(emb, mask)]


def pad_tokens(vectors: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """A list of (T_i, D) -> (N, T, D) and a (N, T) mask, for :func:`maxsim`."""
    t = max(len(v) for v in vectors)
    out = torch.zeros(len(vectors), t, vectors[0].shape[1], dtype=torch.float16)
    mask = torch.zeros(len(vectors), t, dtype=torch.bool)
    for i, v in enumerate(vectors):
        out[i, :len(v)], mask[i, :len(v)] = v.to(torch.float16), True
    return out, mask


def save_tokens(path, ids: list[str], vectors: list[torch.Tensor]) -> None:
    np.savez(path, ids=np.array(ids), lengths=np.array([len(v) for v in vectors]),
             tokens=torch.cat(vectors).numpy().astype(np.float16))


def load_tokens(path) -> tuple[list[str], list[torch.Tensor]]:
    z = np.load(path)
    tokens = torch.from_numpy(z["tokens"].astype(np.float32))
    return [str(c) for c in z["ids"]], list(tokens.split(z["lengths"].tolist()))


class PrecomputedRetriever(Retriever):
    """Rankings written by ``colqwen-rank``, looked up by question text, restricted to the fitted corpus."""

    def __init__(self, path, name: str = "colqwen2", modality: str = "pixels_late_interaction"):
        super().__init__()
        self.name, self.modality = name, modality
        self.ranks = {r["question"]: r["ranking"] for r in read_jsonl(path)}

    def _fit(self, corpus: PublicCorpus, cache_dir) -> None:
        self.keep = set(corpus.ids())

    def retrieve(self, question_text: str, k: int) -> list[tuple[str, float]]:
        scores = {c: s for c, s in self.ranks[question_text] if c in self.keep}
        return rank(scores, k)
