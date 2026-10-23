"""test_end_to_end_smoke: question -> images -> retrieval -> pair selection -> oracle -> report."""

import os
import socket
import subprocess
import sys

import pytest

from chord.cluster.manifest import RunExistsError
from chord.data.build import (BUILD_MARKER, BuildConfig, DatasetExistsError, IntegrityError,
                              _prepare_target, build_fixture_dataset, build_or_reuse, verify_dataset)
from chord.io import read_json, write_json
from chord.smoke import run_smoke
from chord.storage import DataRoot


def test_end_to_end_smoke(data_root):
    report = run_smoke(data_root, "runs/fixture", seed=42)
    failed = [c for c in report["checks"] if not c["passed"]]
    assert not failed, failed
    out = data_root.path("runs/fixture")
    for rel in ("report.json", "report.md", "run.json", "metrics.json",
                "retrieval/topk_bm25.jsonl", "eval/B1_bm25_top2_rows.jsonl",
                "dataset/dataset_manifest.json", "dataset/reports/contact_sheet.png"):
        assert (out / rel).exists(), rel
    assert read_json(out / "run.json")["status"] == "completed"
    with pytest.raises(RunExistsError):
        run_smoke(data_root, "runs/fixture", seed=42)


def test_dataset_build_is_deterministic(tmp_path):
    hashes = []
    for name in ("a", "b"):
        dr = DataRoot(tmp_path / name)
        dr.ensure_layout()
        hashes.append(build_fixture_dataset(dr, "data/datasets/d", BuildConfig(n_families=3, seed=7))
                      ["dataset_hash"])
    assert hashes[0] == hashes[1]


def test_style_holdout_split_uses_only_reserved_themes(tmp_path):
    from chord.data.build import load_dataset

    dr = DataRoot(tmp_path / "s")
    dr.ensure_layout()
    build_fixture_dataset(dr, "data/datasets/style", BuildConfig(n_families=3, seed=42,
                                                                 style_holdout_split="test"))
    ds = load_dataset(dr, "data/datasets/style")
    themes = {s: {c.style_theme for c in ds.store.charts.values() if c.split == s}
              for s in ("train", "dev", "test")}
    assert themes["test"] == {"soft"}
    assert "soft" not in themes["train"] | themes["dev"]


def test_dataset_is_immutable_and_verified(built_fixture):
    dr, summary, _ = built_fixture
    with pytest.raises(DatasetExistsError):
        build_fixture_dataset(dr, summary["dataset_rel"], BuildConfig(n_families=3, seed=42))
    verify_dataset(dr, summary["dataset_rel"])
    chart = next(dr.path(summary["dataset_rel"]).glob("charts/*.png"))
    original = chart.read_bytes()
    chart.write_bytes(original + b"x")
    try:
        with pytest.raises(IntegrityError):
            verify_dataset(dr, summary["dataset_rel"])
    finally:
        chart.write_bytes(original)


def test_completed_dataset_is_reused_and_marker_removed(built_fixture):
    dr, summary, _ = built_fixture
    ds = dr.path(summary["dataset_rel"])
    assert not (ds / BUILD_MARKER).exists()
    assert BUILD_MARKER not in read_json(ds / "dataset_manifest.json")["files"]
    again = build_or_reuse(dr, summary["dataset_rel"], BuildConfig(n_families=3, seed=42))
    assert again["reused"] and again["dataset_hash"] == summary["dataset_hash"]
    with pytest.raises(DatasetExistsError, match="different config"):
        build_or_reuse(dr, summary["dataset_rel"], BuildConfig(n_families=3, seed=43))


def test_reuse_refuses_dataset_from_older_builder(built_fixture):
    dr, summary, _ = built_fixture
    mpath = dr.path(summary["dataset_rel"]) / "dataset_manifest.json"
    original = mpath.read_bytes()
    manifest = read_json(mpath)
    manifest.pop("builder_version")  # what a pre-versioning manifest looks like
    write_json(mpath, manifest)
    try:
        with pytest.raises(DatasetExistsError, match="builder v1"):
            build_or_reuse(dr, summary["dataset_rel"], BuildConfig(n_families=3, seed=42))
    finally:
        mpath.write_bytes(original)


def test_crashed_builds_are_recovered(tmp_path):
    empty = tmp_path / "empty"
    (empty / "normalized").mkdir(parents=True)  # died on the first write
    _prepare_target(empty, overwrite=False)
    assert not empty.exists()

    crashed = tmp_path / "crashed"
    (crashed / "charts").mkdir(parents=True)
    (crashed / "charts" / "c.png").write_bytes(b"x")
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    write_json(crashed / BUILD_MARKER, {"host": socket.gethostname(), "pid": dead.pid})
    with pytest.warns(UserWarning, match="incomplete build"):
        _prepare_target(crashed, overwrite=False)
    assert not crashed.exists()


def test_foreign_live_or_remote_builds_are_not_deleted(tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("not ours")
    with pytest.raises(DatasetExistsError, match="not a CHORD dataset"):
        _prepare_target(foreign, overwrite=True)
    assert (foreign / "notes.txt").exists()

    live = tmp_path / "live"
    live.mkdir()
    (live / "a").write_text("x")
    write_json(live / BUILD_MARKER, {"host": socket.gethostname(), "pid": os.getppid()})
    with pytest.raises(DatasetExistsError, match="being built"):
        _prepare_target(live, overwrite=True)

    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "a").write_text("x")
    write_json(remote / BUILD_MARKER, {"host": "another-node", "pid": 1})
    with pytest.raises(DatasetExistsError, match="another-node"):
        _prepare_target(remote, overwrite=False)
    with pytest.warns(UserWarning):
        _prepare_target(remote, overwrite=True)
    assert not remote.exists()
