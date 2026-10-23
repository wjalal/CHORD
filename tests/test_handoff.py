"""test_handoff_manifest: hash mismatch or incomplete artifacts fail validation."""

import pytest

from chord.cluster.handoff import HandoffValidationError, artifact_manifest, verify_handoff, write_handoff


def _setup(data_root):
    run = "runs/encode_test"
    (data_root.path(run) / "emb").mkdir(parents=True)
    data_root.path(f"{run}/emb/shard_00000.npy").write_bytes(b"abc")
    data_root.path(f"{run}/index_manifest.json").write_text("{}")
    write_handoff(data_root, run, "member_a", [f"{run}/emb", f"{run}/index_manifest.json"],
                  last_completed="shard 0/1",
                  resume_command=["python", "-m", "chord.cli", "smoke", "--offline"],
                  remaining_budget_h=12.5, pending=["evaluation"])
    return run


def test_roundtrip(data_root):
    run = _setup(data_root)
    rec = verify_handoff(data_root, run)
    assert rec["owner"] == "member_a" and len(rec["artifacts"]) == 2
    md = data_root.path(f"{run}/handoff.md").read_text()
    assert "python -m chord.cli smoke --offline" in md and "member_a" in md


def test_hash_mismatch_fails(data_root):
    run = _setup(data_root)
    data_root.path(f"{run}/emb/shard_00000.npy").write_bytes(b"tampered")
    with pytest.raises(HandoffValidationError, match="hash mismatch"):
        verify_handoff(data_root, run)


def test_missing_artifact_fails(data_root):
    run = _setup(data_root)
    data_root.path(f"{run}/index_manifest.json").unlink()
    with pytest.raises(HandoffValidationError, match="missing"):
        verify_handoff(data_root, run)


def test_partial_write_is_incomplete(data_root):
    run = "runs/partial"
    (data_root.path(run)).mkdir(parents=True)
    data_root.path(f"{run}/shard_00001.npy.partial").write_bytes(b"x")
    with pytest.raises(HandoffValidationError, match="incomplete"):
        artifact_manifest(data_root, [run])
