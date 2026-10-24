"""Phase 3 on CPU: pair-model symmetry, exact checkpoint resume, scorer guards, train job."""

import json

import pytest
import torch

from chord.compatibility.labels import build_pair_data, load_index
from chord.compatibility.model import PairMLP
from chord.compatibility.predict import LearnedPairScorer
from chord.compatibility.train import TrainConfig, train_pair_model
from chord.jobs import run_train_pair
from chord.retrieval.embed import IndexMismatchError
from tests.test_embed import _encode

CFG = TrainConfig(hidden=32, max_epochs=4, patience=10, batch_size=32, seed=3)


@pytest.fixture(scope="module")
def pair_data(built_fixture):
    dr, _, ds = built_fixture
    _encode(dr, ds, "runs/enc_pair")
    index = load_index(dr, ds, "runs/enc_pair")
    return dr, ds, index, {s: build_pair_data(dr, ds, index, s) for s in ("train", "dev", "test")}


def test_examples_use_only_public_inputs(pair_data):
    _, _, _, data = pair_data
    tr = data["train"]
    assert tr.q.shape == tr.a.shape == tr.b.shape and len(tr) == len(tr.meta) > 0
    assert set(tr.y.tolist()) == {0.0, 1.0}
    # parsed operation (text only) is the feature; the gold operation stays in meta
    assert all(m["parsed_operation"] == m["operation"] for m in tr.meta)


def test_strict_twin_ablation_removes_every_twin_negative(pair_data):
    dr, ds, index, data = pair_data
    narrow = build_pair_data(dr, ds, index, "train", exclude_invalid_twins=True)
    strict = build_pair_data(dr, ds, index, "train", exclude_twin_negatives=True)
    twin_negatives = lambda d: [m for m, y in zip(d.meta, d.y) if y == 0 and m["mutation"]]  # noqa: E731
    assert twin_negatives(narrow), "narrow ablation still contains twins as negatives"
    assert not twin_negatives(strict)
    assert strict.y.sum() == data["train"].y.sum()  # positives untouched


def test_model_is_symmetric_in_chart_order():
    torch.manual_seed(0)
    m = PairMLP(8, hidden=16).eval()
    q, a, b = torch.randn(5, 8), torch.randn(5, 8), torch.randn(5, 8)
    op = torch.tensor([0, 1, 2, 3, 1])
    torch.testing.assert_close(m(q, a, b, op), m(q, b, a, op))
    mt = PairMLP(8, hidden=16, text_dim=4).eval()
    ta, tb = torch.randn(5, 4), torch.randn(5, 4)
    torch.testing.assert_close(mt(q, a, b, op, ta, tb), mt(q, b, a, op, tb, ta))


def test_resume_is_exact(pair_data, tmp_path):
    _, _, _, data = pair_data
    full, _, s_full = train_pair_model(data["train"], data["dev"], CFG, tmp_path / "full.pt", "cpu",
                                       log=lambda *_: None)
    _, _, s1 = train_pair_model(data["train"], data["dev"], CFG, tmp_path / "res.pt", "cpu",
                                log=lambda *_: None, max_steps=3)
    assert s1 == "interrupted"
    resumed, state, s2 = train_pair_model(data["train"], data["dev"], CFG, tmp_path / "res.pt", "cpu",
                                          log=lambda *_: None)
    assert s_full == s2 == "completed"
    for k, v in full.state_dict().items():
        assert torch.equal(v, resumed.state_dict()[k]), k
    with pytest.raises(RuntimeError, match="different TrainConfig"):
        train_pair_model(data["train"], data["dev"], TrainConfig(hidden=64), tmp_path / "res.pt",
                         "cpu", log=lambda *_: None)


def test_train_job_and_scorer(pair_data):
    dr, ds, index, _ = pair_data
    rc = run_train_pair(dr, ds.dataset_rel, "runs/enc_pair", "runs/pair_test", "tester", CFG,
                        ledger_path=str(dr.root / "ledger.jsonl"), device="cpu")
    assert rc == 0
    metrics = json.loads(dr.path("runs/pair_test/metrics.json").read_text())
    assert 0 < metrics["temperature"] and 0 < metrics["threshold"] < 1
    assert {"overall", "by_operation", "by_pair_kind", "by_mutation"} <= set(metrics["test"])
    scorer = LearnedPairScorer(dr, "runs/pair_test", index, device="cpu")
    q = ds.questions[0]
    a, b = q.gold_chart_ids
    probs = scorer.score_pairs(q.to_public(), "difference_ratio", [(a, b), (b, a)])
    assert probs[0] == pytest.approx(probs[1], abs=1e-6) and 0 <= probs[0] <= 1
    with pytest.raises(TypeError):
        scorer.score_pairs(q, "difference_ratio", [(a, b)])
    _encode(dr, ds, "runs/enc_pair_other")
    other = load_index(dr, ds, "runs/enc_pair_other")
    other.manifest = {**other.manifest, "revision": "different"}
    with pytest.raises(IndexMismatchError):
        LearnedPairScorer(dr, "runs/pair_test", other, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (map_location moves the RNG state)")
def test_resume_on_cuda(pair_data, tmp_path):
    _, _, _, data = pair_data
    _, _, s1 = train_pair_model(data["train"], data["dev"], CFG, tmp_path / "c.pt", "cuda",
                                log=lambda *_: None, max_steps=3)
    _, _, s2 = train_pair_model(data["train"], data["dev"], CFG, tmp_path / "c.pt", "cuda",
                                log=lambda *_: None)
    assert (s1, s2) == ("interrupted", "completed")
