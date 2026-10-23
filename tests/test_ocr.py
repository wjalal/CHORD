"""OCR transcript caching/resume and OCR-pool evaluation under reduced twin density (CPU)."""

import json

import pytest

from chord.jobs import run_evaluate
from chord.retrieval.ocr_optional import load_ocr, transcribe_corpus


class FakeTranscriber:
    """Deterministic stand-in: 'reads' the image size, so the text depends only on pixels."""

    def __init__(self):
        self.seen = 0

    def info(self):
        return {"transcriber": "fake", "model_id": "fake/vlm", "revision": "0", "license": "n/a",
                "prompt_hash": "p", "max_new_tokens": 8, "decoding": "greedy", "device": "cpu"}

    def transcribe(self, images):
        self.seen += len(images)
        return [f"chart {im.width} by {im.height}" for im in images]


def test_transcription_resumes_and_verifies(built_fixture):
    dr, _, ds = built_fixture
    corpus = ds.store.public_corpus()
    first = FakeTranscriber()
    s1 = transcribe_corpus(dr, corpus, "runs/ocr_fake", first, shard_size=10, max_shards=1)
    assert not s1["complete"] and first.seen == 10
    second = FakeTranscriber()
    s2 = transcribe_corpus(dr, corpus, "runs/ocr_fake", second, shard_size=10)
    assert s2["complete"] and second.seen == len(corpus) - 10
    texts = load_ocr(dr, "runs/ocr_fake", corpus)
    assert set(texts) == set(corpus.ids())
    with pytest.raises(RuntimeError, match="different corpus"):
        load_ocr(dr, "runs/ocr_fake", corpus.subset(corpus.ids()[:-1]))


def test_ocr_pool_evaluation_with_reduced_twin_density(built_fixture):
    dr, _, ds = built_fixture
    transcribe_corpus(dr, ds.store.public_corpus(), "runs/ocr_fake", FakeTranscriber(), shard_size=10)
    rc = run_evaluate(dr, "data/datasets/test_fixture", "runs/eval_ocr_half", "bm25_ocr",
                      index_rel=None, ocr_rel="runs/ocr_fake", splits=["dev", "test"], k=20, seed=1,
                      owner="test", twin_density=0.5)
    assert rc == 0
    report = json.loads(dr.path("runs/eval_ocr_half/report.json").read_text())
    n_twins = sum(1 for c in ds.store.charts.values() if c.mutation)
    assert len(ds.store.charts) - n_twins <= report["params"]["corpus_size"] < len(ds.store.charts)
