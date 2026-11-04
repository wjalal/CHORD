import json

import torch

from chord.retrieval.colqwen import PrecomputedRetriever, load_tokens, maxsim, pad_tokens, save_tokens


def test_maxsim_sums_each_query_tokens_best_image_token_and_ignores_padding():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # matches both query tokens
    b = torch.tensor([[1.0, 0.0]])  # matches one; its padding must not count
    images, mask = pad_tokens([a, b])
    scores = maxsim(q, images, mask)
    assert scores[0] == 2.0 and scores[1] == 1.0
    assert mask.tolist() == [[True, True], [True, False]]


def test_token_store_round_trips_variable_lengths(tmp_path):
    vs = [torch.ones(3, 2), torch.zeros(1, 2)]
    save_tokens(tmp_path / "t.npz", ["a", "b"], vs)
    ids, out = load_tokens(tmp_path / "t.npz")
    assert ids == ["a", "b"] and [len(v) for v in out] == [3, 1] and out[0].sum() == 6


def test_precomputed_retriever_serves_rankings_within_the_corpus(tmp_path):
    p = tmp_path / "ranks.jsonl"
    p.write_text(json.dumps({"question": "q1", "ranking": [["a", 3.0], ["b", 2.0], ["c", 1.0]]}) + "\n")
    r = PrecomputedRetriever(p)
    r.keep = {"a", "c"}  # as fitted on a corpus without b
    assert r.retrieve("q1", 2) == [("a", 3.0), ("c", 1.0)]
