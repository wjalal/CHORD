"""test_checkpoint_resume: interrupted sharded work resumes without repeating completed shards."""

import numpy as np
import pytest

from chord.cluster.checkpoint import (CheckpointError, CheckpointPolicy, ShardedRunner, load_state,
                                      save_state)


def _fake_encoder(calls):
    def fn(shard, start, end):
        calls.append(shard)
        rng = np.random.default_rng(1000 + start)  # deterministic per item range
        return rng.standard_normal((end - start, 8)).astype(np.float32)
    return fn


def test_resume_matches_uninterrupted(tmp_path):
    full_calls, calls = [], []
    full = ShardedRunner(tmp_path / "full", 103, 10, _fake_encoder(full_calls), {"model": "m"})
    full.run()
    reference = full.assemble()

    r = ShardedRunner(tmp_path / "resumed", 103, 10, _fake_encoder(calls), {"model": "m"})
    first = r.run(max_shards=3)          # scheduler kills the job after 3 shards
    assert first == {"done": 3, "pending": 8, "ran": [0, 1, 2]}
    assert not r.complete()
    r2 = ShardedRunner(tmp_path / "resumed", 103, 10, _fake_encoder(calls), {"model": "m"})
    second = r2.run()
    assert second["ran"] == list(range(3, 11))
    assert sorted(calls) == list(range(11))  # every shard computed exactly once
    np.testing.assert_array_equal(r2.assemble(), reference)


def test_corrupted_shard_is_recomputed(tmp_path):
    calls = []
    r = ShardedRunner(tmp_path / "o", 30, 10, _fake_encoder(calls), {"model": "m"})
    r.run()
    r.shard_path(1).write_bytes(b"garbage")
    again = ShardedRunner(tmp_path / "o", 30, 10, _fake_encoder(calls), {"model": "m"}).run()
    assert again["ran"] == [1]


def test_changed_config_refuses_to_resume(tmp_path):
    ShardedRunner(tmp_path / "o", 30, 10, _fake_encoder([]), {"model": "m"}).run(max_shards=1)
    with pytest.raises(CheckpointError):
        ShardedRunner(tmp_path / "o", 30, 10, _fake_encoder([]), {"model": "other"}).run()


def test_state_roundtrip_and_hash_check(tmp_path):
    state = {"step": 120, "rng": np.random.default_rng(3).bit_generator.state,
             "optimizer": {"lr": 1e-3}, "shard_cursor": 4}
    digest = save_state(tmp_path / "ckpt.pkl", state)
    assert load_state(tmp_path / "ckpt.pkl", digest) == state
    with pytest.raises(CheckpointError):
        load_state(tmp_path / "ckpt.pkl", "0" * 64)
    assert not list(tmp_path.glob("*.partial"))


def test_checkpoint_policy_steps_or_time():
    pol = CheckpointPolicy(every_steps=500, every_seconds=1800)
    pol.mark_saved(0, now=0.0)
    assert not pol.should_save(499, now=100.0)
    assert pol.should_save(500, now=100.0)
    assert pol.should_save(10, now=1800.0)
