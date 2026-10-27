from dataclasses import replace

import numpy as np
import pytest

from chord.data.build import load_dataset
from chord.data.paraphrase import check, clean_reply, entity_labels, write_derived_dataset
from chord.retrieval.embed import (CachedEmbeddingRetriever, IndexMismatchError, encode_corpus, encode_queries,
                                   text_key, write_index_manifest, write_query_run)
from tests.test_embed import FakeEncoder

Q = "Between 2016 and 2020, did female or male unemployment in Isle of Man and Chad rise by more?"


def test_check_accepts_a_faithful_paraphrase():
    p = "From 2016 to 2020, did joblessness grow more among women or men in Isle of Man and Chad?"
    assert check(Q, p, ["Chad", "Isle of Man"]) == []


def test_check_rejects_changed_years_dropped_entities_and_copies():
    assert "years_changed" in check(Q, "From 2016 to 2021, did women or men in Isle of Man and Chad lose more?",
                                    ["Chad", "Isle of Man"])
    assert "entity_dropped" in check(Q, "From 2016 to 2020, did women or men in Chad lose more jobs?",
                                     ["Chad", "Isle of Man"])
    assert "unchanged" in check(Q, Q, [])
    assert "not_one_question" in check(Q, "Women or men? In 2016 and 2020?", [])
    assert check(Q, "", []) == ["empty"]


def test_clean_reply_takes_the_first_line_without_label_or_quotes():
    assert clean_reply('Rewritten question: "Did women fare worse in 2020?"\n\nNote: ...') == \
        "Did women fare worse in 2020?"


def test_derived_dataset_verifies_and_keeps_everything_but_the_text(built_fixture):
    dr, _, ds = built_fixture
    test = [q for q in ds.questions if q.split == "test"]
    assert test and all(entity_labels(ds.store, q) for q in test)
    new = [replace(q, question=f"Rephrased {q.question_id}?") if q.split == "test" else q for q in ds.questions]
    m = write_derived_dataset(dr, ds.dataset_rel, "data/datasets/test_fixture_para", new, {"track": "T1"})
    para = load_dataset(dr, "data/datasets/test_fixture_para")  # re-verifies every file hash
    assert para.dataset_hash == m["dataset_hash"] != ds.dataset_hash
    assert m["derived_from"]["dataset_hash"] == ds.dataset_hash
    by_id = para.questions_by_id()
    for q in ds.questions:
        p = by_id[q.question_id]
        assert p.gold_chart_ids == q.gold_chart_ids and p.program == q.program
        assert (p.question != q.question) == (q.split == "test")
    assert para.store.public_corpus().ids() == ds.store.public_corpus().ids()
    with pytest.raises(FileExistsError):
        write_derived_dataset(dr, ds.dataset_rel, "data/datasets/test_fixture_para", new, {})


def test_query_run_extends_an_index_only_with_the_same_encoder(built_fixture):
    dr, _, ds = built_fixture
    corpus = ds.store.public_corpus()
    st = encode_corpus(dr, corpus, ds.dataset_hash, "runs/enc_q", FakeEncoder(), batch_size=4, shard_size=50)
    encode_queries(dr, ds.public_questions(), "runs/enc_q", FakeEncoder())
    write_index_manifest(dr, "runs/enc_q", st["meta"], {"n": st["n"], "dim": st["dim"],
                                                        "encoder_info": FakeEncoder().info()})
    new = [replace(q, question=q.question + " (reworded)").to_public() for q in ds.questions[:3]]
    write_query_run(dr, new, "runs/q_para", FakeEncoder(), "runs/enc_q")
    index = CachedEmbeddingRetriever(dr, "runs/enc_q").fit_or_load(corpus)
    assert text_key(new[0].question) not in index.queries
    assert index.add_queries(dr, "runs/q_para") == 3
    assert np.allclose(index.queries[text_key(new[0].question)], FakeEncoder().encode_texts([new[0].question])[0],
                       atol=1e-3)
    other = FakeEncoder()
    other.info = lambda: {**FakeEncoder().info(), "revision": "1"}
    write_query_run(dr, new, "runs/q_other", other, "runs/enc_q")
    with pytest.raises(IndexMismatchError):
        index.add_queries(dr, "runs/q_other")


def test_pool_texts_pair_a_derived_track_with_its_source(built_fixture):
    from chord.jobs import pool_texts

    dr, _, ds = built_fixture
    para = load_dataset(dr, "data/datasets/test_fixture_para")  # written by the derived-dataset test above
    test = [q for q in para.questions if q.split == "test"]
    assert [p.question for p in pool_texts(dr, para, None)(test)] == [q.question for q in test]
    clean = {q.question_id: q.question for q in ds.questions}
    assert [p.question for p in pool_texts(dr, para, ds.dataset_rel)(test)] == [clean[q.question_id] for q in test]
