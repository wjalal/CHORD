"""Encoding/caching/retrieval with a deterministic fake encoder (CPU, no download), plus an
opt-in real SigLIP2 test."""

import json
import os

import numpy as np
import pytest
from PIL import Image

from chord.hashing import stable_hash
from chord.jobs import run_evaluate
from chord.retrieval.embed import (CachedEmbeddingRetriever, IndexMismatchError, encode_corpus,
                                   encode_queries, text_key, write_index_manifest)


class FakeEncoder:
    def __init__(self):
        self.images_seen = 0

    def info(self):
        return {"encoder": "fake", "model_id": "fake/encoder", "revision": "0", "dtype": "float32",
                "device": "cpu"}

    def encode_images(self, images):
        self.images_seen += len(images)
        a = np.stack([np.asarray(im.resize((4, 4))).astype(np.float32).ravel() for im in images])
        return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float16)

    def encode_texts(self, texts):
        out = []
        for t in texts:
            v = np.random.default_rng(int(stable_hash(t, 8), 16)).standard_normal(48).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out).astype(np.float16)


def _encode(dr, ds, run_rel, **kw):
    corpus = ds.store.public_corpus()
    status = encode_corpus(dr, corpus, ds.dataset_hash, run_rel, FakeEncoder(), batch_size=4,
                           shard_size=5, **kw)
    if status["complete"]:
        encode_queries(dr, ds.public_questions(), run_rel, FakeEncoder())
        write_index_manifest(dr, run_rel, status["meta"], {"n": status["n"], "dim": status["dim"]})
    return status


@pytest.fixture(scope="module")
def encoded(built_fixture):
    dr, _, ds = built_fixture
    _encode(dr, ds, "runs/enc_full")
    return dr, ds, "runs/enc_full"


def test_encoding_resumes_without_repeating_shards(built_fixture, encoded):
    dr, _, ds = built_fixture
    corpus = ds.store.public_corpus()
    first = FakeEncoder()
    s1 = encode_corpus(dr, corpus, ds.dataset_hash, "runs/enc_resume", first, batch_size=4,
                       shard_size=5, max_shards=2)
    assert not s1["complete"] and first.images_seen == 10
    second = FakeEncoder()
    s2 = encode_corpus(dr, corpus, ds.dataset_hash, "runs/enc_resume", second, batch_size=4,
                       shard_size=5)
    assert s2["complete"] and second.images_seen == len(corpus) - 10
    np.testing.assert_array_equal(np.load(dr.path("runs/enc_resume/embeddings.npy")),
                                  np.load(dr.path("runs/enc_full/embeddings.npy")))


def test_retriever_ranks_by_cosine(encoded):
    dr, ds, run = encoded
    r = CachedEmbeddingRetriever(dr, run).fit_or_load(ds.store.public_corpus())
    q = ds.questions[0].question
    hits = r.retrieve(q, 10)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True) and len(hits) == 10
    manual = r.emb @ r.queries[text_key(q)]
    assert hits[0][0] == r.ids[int(np.argmax(manual))]
    assert hits[0][1] == pytest.approx(float(manual.max()))


def test_retriever_guards(encoded):
    dr, ds, run = encoded
    corpus = ds.store.public_corpus()
    with pytest.raises(IndexMismatchError):
        CachedEmbeddingRetriever(dr, run).fit_or_load(corpus.subset(corpus.ids()[:-1]))
    r = CachedEmbeddingRetriever(dr, run).fit_or_load(corpus)
    with pytest.raises(IndexMismatchError, match="query cache"):
        r.retrieve("a question that was never encoded", 5)
    path = dr.path(f"{run}/embeddings.npy")
    original = path.read_bytes()
    path.write_bytes(original[:-4] + bytes(b ^ 0xFF for b in original[-4:]))
    try:
        with pytest.raises(IndexMismatchError, match="index_manifest"):
            CachedEmbeddingRetriever(dr, run)
    finally:
        path.write_bytes(original)


@pytest.mark.parametrize("retriever", ["bm25", "siglip2"])
def test_evaluate_job_end_to_end(encoded, retriever):
    dr, ds, run = encoded
    out = f"runs/eval_{retriever}"
    rc = run_evaluate(dr, "data/datasets/test_fixture", out, retriever,
                      index_rel=run if retriever == "siglip2" else None, splits=["dev", "test"],
                      k=20, seed=1, owner="test")
    assert rc == 0
    report = json.loads(dr.path(f"{out}/report.json").read_text())
    for split in ("dev", "test"):
        res = report["splits"][split]
        assert len(res) == 4
        top2 = next(v for n, v in res.items() if n.endswith("_top2"))
        oracle = next(v for n, v in res.items() if n.endswith("UPPER_BOUND"))
        assert (oracle["summary"]["metrics"]["strict_composable_success"]["mean"]
                >= top2["summary"]["metrics"]["strict_composable_success"]["mean"])


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("CHORD_TEST_SIGLIP2") != "1",
                    reason="set CHORD_TEST_SIGLIP2=1 to download and test the real SigLIP2 model")
def test_real_siglip2_encodes(built_fixture):
    from chord.retrieval.siglip2 import SigLIP2Encoder

    dr, _, ds = built_fixture
    enc = SigLIP2Encoder()
    charts = list(ds.store.public_corpus())[:4]
    imgs = [Image.open(dr.path(c.image_path)).convert("RGB") for c in charts]
    v = enc.encode_images(imgs)
    t = enc.encode_texts(["a line chart of female life expectancy", "a bar chart"])
    assert v.shape[0] == 4 and v.shape[1] == t.shape[1]
    np.testing.assert_allclose(np.linalg.norm(v.astype(np.float32), axis=1), 1.0, atol=1e-2)
    assert len(enc.info()["revision"]) == 40  # resolved commit hash, not "main"
