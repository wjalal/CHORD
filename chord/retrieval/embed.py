"""Sharded, resumable corpus encoding plus query encoding, and the cached-embedding retriever.

Run layout (data-root-relative ``run_rel``)::

    shards/shard_XXXXX.npy + progress.json   resumable partial work
    embeddings.npy, chart_ids.json           chart embeddings in chart_id order (FP16, L2-normalized)
    queries.npy, query_ids.json              question-text embeddings (public question text only)
    index_manifest.json                      encoder + revision + dataset hash + file hashes

Encoders implement ``encode_images(list[PIL.Image]) -> ndarray``,
``encode_texts(list[str]) -> ndarray`` and ``info() -> dict``.
"""

from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image

from chord.cluster.checkpoint import GracefulStop, ShardedRunner
from chord.hashing import sha256_file, stable_hash
from chord.io import atomic_write_bytes, read_json, write_json
from chord.provenance import PublicCorpus
from chord.retrieval.base import Retriever, rank
from chord.schemas import PublicQuestion
from chord.storage import DataRoot


class IndexMismatchError(RuntimeError):
    pass


def _save_npy(path, arr: np.ndarray) -> None:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    atomic_write_bytes(path, buf.getvalue())


def _rgb(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def text_key(text: str) -> str:
    return stable_hash(text, 24)


def encode_corpus(data_root: DataRoot, corpus: PublicCorpus, dataset_hash: str, run_rel: str,
                  encoder, batch_size: int = 64, shard_size: int = 512,
                  max_shards: int | None = None, sampler=None) -> dict:
    charts = list(corpus)  # chart_id order
    info = encoder.info()
    meta = {"dataset_hash": dataset_hash, "encoder": info["encoder"], "model_id": info["model_id"],
            "revision": info["revision"], "dtype": info["dtype"],
            "charts": stable_hash([(c.chart_id, c.image_sha256) for c in charts])}

    def fn(shard: int, start: int, end: int) -> np.ndarray:
        t0 = time.perf_counter()
        out = [encoder.encode_images([_rgb(data_root.path(c.image_path))
                                      for c in charts[b:min(end, b + batch_size)]])
               for b in range(start, end, batch_size)]
        dt = time.perf_counter() - t0
        if sampler:
            sampler.sample(event="shard", shard=shard, n_images=end - start, seconds=round(dt, 3),
                           images_per_s=round((end - start) / dt, 2))
        return np.concatenate(out)

    run_dir = data_root.path(run_rel)
    runner = ShardedRunner(run_dir / "shards", len(charts), shard_size, fn, meta)
    with GracefulStop() as stop:
        status = runner.run(max_shards=max_shards, stop=stop)
    status["complete"] = runner.complete()
    status["stopped_by_signal"] = stop.requested
    if status["complete"]:
        emb = runner.assemble()
        _save_npy(run_dir / "embeddings.npy", emb)
        write_json(run_dir / "chart_ids.json", [c.chart_id for c in charts])
        status.update({"n": int(emb.shape[0]), "dim": int(emb.shape[1]), "meta": meta})
    return status


def encode_queries(data_root: DataRoot, questions: list[PublicQuestion], run_rel: str, encoder,
                   batch_size: int = 256) -> dict:
    for q in questions:
        if type(q) is not PublicQuestion:
            raise TypeError("encode_queries accepts only PublicQuestion")
    texts = sorted({q.question for q in questions})
    vecs = np.concatenate([encoder.encode_texts(texts[b:b + batch_size])
                           for b in range(0, len(texts), batch_size)]) if texts else np.zeros((0, 0))
    run_dir = data_root.path(run_rel)
    _save_npy(run_dir / "queries.npy", vecs)
    write_json(run_dir / "query_ids.json", [text_key(t) for t in texts])
    return {"n_queries": len(texts)}


def encode_chart_texts(data_root: DataRoot, run_rel: str, chart_ids: list[str], texts: dict[str, str],
                       encoder, source: dict, batch_size: int = 128) -> dict:
    """Embed per-chart visible text (e.g. OCR transcripts from the chart's own pixels) with the
    same encoder's text tower. Written next to the image index as ``ocr_text.npy``."""
    ordered = [texts.get(c, "") or " " for c in chart_ids]
    vecs = np.concatenate([encoder.encode_texts(ordered[b:b + batch_size])
                           for b in range(0, len(ordered), batch_size)])
    run_dir = data_root.path(run_rel)
    _save_npy(run_dir / "ocr_text.npy", vecs)
    record = {**source, "encoder_revision": encoder.info()["revision"], "n": len(chart_ids),
              "chart_ids_hash": stable_hash(chart_ids), "sha256": sha256_file(run_dir / "ocr_text.npy")}
    write_json(run_dir / "ocr_text_manifest.json", record)
    return record


def load_chart_texts(data_root: DataRoot, run_rel: str, chart_ids: list[str]) -> np.ndarray:
    run_dir = data_root.path(run_rel)
    m = read_json(run_dir / "ocr_text_manifest.json")
    if m["sha256"] != sha256_file(run_dir / "ocr_text.npy") or m["chart_ids_hash"] != stable_hash(chart_ids):
        raise IndexMismatchError(f"{run_rel}/ocr_text.npy does not match its manifest or chart order")
    return np.load(run_dir / "ocr_text.npy").astype(np.float32)


def write_index_manifest(data_root: DataRoot, run_rel: str, meta: dict, extra: dict) -> dict:
    run_dir = data_root.path(run_rel)
    files = {n: sha256_file(run_dir / n) for n in
             ("embeddings.npy", "chart_ids.json", "queries.npy", "query_ids.json")}
    record = {**meta, **extra, "files": files}
    write_json(run_dir / "index_manifest.json", record)
    return record


class CachedEmbeddingRetriever(Retriever):
    """Exact cosine search over cached chart embeddings, with cached question embeddings."""

    modality = "image_pixels"

    def __init__(self, data_root: DataRoot, run_rel: str):
        super().__init__()
        run_dir = data_root.path(run_rel)
        self.manifest = read_json(run_dir / "index_manifest.json")
        for name, digest in self.manifest["files"].items():
            if sha256_file(run_dir / name) != digest:
                raise IndexMismatchError(f"{run_rel}/{name} does not match index_manifest.json")
        self.name = f"{self.manifest['encoder']}_frozen"
        self.ids = read_json(run_dir / "chart_ids.json")
        self.emb = np.load(run_dir / "embeddings.npy").astype(np.float32)
        qv = np.load(run_dir / "queries.npy").astype(np.float32)
        self.queries = dict(zip(read_json(run_dir / "query_ids.json"), qv))

    def _fit(self, corpus: PublicCorpus, cache_dir) -> None:
        expected = stable_hash([(c.chart_id, c.image_sha256) for c in corpus])
        if expected != self.manifest["charts"]:
            raise IndexMismatchError("corpus (chart ids / image hashes) differs from the encoded index")
        if self.ids != corpus.ids():
            raise IndexMismatchError("chart order differs from the encoded index")

    def retrieve(self, question_text: str, k: int) -> list[tuple[str, float]]:
        key = text_key(question_text)
        if key not in self.queries:
            raise IndexMismatchError("question text not in the query cache; re-run encode")
        scores = self.emb @ self.queries[key]
        return rank(dict(zip(self.ids, scores.tolist())), k)

    def add_queries(self, data_root: DataRoot, run_rel: str) -> int:
        """Add question vectors from an ``encode-queries`` run (e.g. a paraphrased test split) made with
        this index's encoder. Existing entries are kept. Returns the number added."""
        run_dir = data_root.path(run_rel)
        m = read_json(run_dir / "query_manifest.json")
        for name, digest in m["files"].items():
            if sha256_file(run_dir / name) != digest:
                raise IndexMismatchError(f"{run_rel}/{name} does not match query_manifest.json")
        mine = self.manifest["encoder_info"]
        if (m["model_id"], m["revision"]) != (mine["model_id"], mine["revision"]):
            raise IndexMismatchError(f"{run_rel} used {m['model_id']}@{m['revision']}, not this index's encoder")
        qv = np.load(run_dir / "queries.npy").astype(np.float32)
        before = len(self.queries)
        for key, v in zip(read_json(run_dir / "query_ids.json"), qv):
            self.queries.setdefault(key, v)
        return len(self.queries) - before


def write_query_run(data_root: DataRoot, questions: list[PublicQuestion], run_rel: str, encoder,
                    index_rel: str) -> dict:
    """Question vectors only (no chart images), for a dataset whose charts are already in ``index_rel``."""
    out = encode_queries(data_root, questions, run_rel, encoder)
    run_dir = data_root.path(run_rel)
    info = encoder.info()
    record = {"index_rel": index_rel, "model_id": info["model_id"], "revision": info["revision"],
              "dtype": info.get("dtype"), **out,
              "files": {n: sha256_file(run_dir / n) for n in ("queries.npy", "query_ids.json")}}
    write_json(run_dir / "query_manifest.json", record)
    return record
