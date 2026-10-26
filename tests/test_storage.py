import os

import pytest

from chord.storage import ENV_VAR, DataRoot, StorageError, link_repo, open_data_root, resolve_data_root


def test_data_root_is_required(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    with pytest.raises(StorageError):
        resolve_data_root(None)


def test_env_var_and_flag_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "env"))
    assert resolve_data_root(None) == tmp_path / "env"
    assert resolve_data_root(str(tmp_path / "flag")) == tmp_path / "flag"


def test_relative_root_rejected():
    with pytest.raises(StorageError):
        resolve_data_root("relative/path")


def test_paths_cannot_escape_root(tmp_path):
    dr = DataRoot(tmp_path)
    assert dr.path("data/charts/c.png") == tmp_path / "data/charts/c.png"
    with pytest.raises(StorageError):
        dr.path("../outside")
    with pytest.raises(StorageError):
        dr.path("/abs/path")
    assert dr.rel(tmp_path / "data" / "x.png") == "data/x.png"


def test_symlinks_created_and_repointed(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    first = open_data_root(str(tmp_path / "node1"), link=True, repo_root=repo)
    for name in ("data", "runs", "cache"):
        assert (repo / name).is_symlink()
        assert os.readlink(repo / name) == str(first.root / name)
    second = DataRoot(tmp_path / "node2")
    second.ensure_layout()
    with pytest.warns(UserWarning):
        actions = link_repo(second, repo)
    assert all("relink" in a for a in actions)
    assert os.readlink(repo / "data") == str(second.root / "data")
    # The old root's contents are untouched by relinking.
    assert (first.root / "data").is_dir()


def test_refuses_to_replace_real_directory(tmp_path):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    (repo / "data" / "precious.txt").write_text("keep")
    dr = DataRoot(tmp_path / "node")
    dr.ensure_layout()
    with pytest.raises(StorageError):
        link_repo(dr, repo)
    assert (repo / "data" / "precious.txt").read_text() == "keep"


def test_layout_marker(tmp_path):
    dr = DataRoot(tmp_path / "r")
    dr.ensure_layout()
    assert (dr.root / ".chord_storage.json").exists()
    assert (dr.data / "datasets").is_dir() and (dr.cache / "huggingface").is_dir()


def test_concurrent_link_creation_is_not_an_error(tmp_path, monkeypatch):
    """Two CLI processes started together both see no link and race to create it (sg016)."""
    import pathlib

    repo = tmp_path / "repo"
    repo.mkdir()
    dr = DataRoot(tmp_path / "node")
    dr.ensure_layout()
    real = pathlib.Path.symlink_to

    def racing(self, target, target_is_directory=False):
        real(self, target, target_is_directory)  # the other process wins the race ...
        raise FileExistsError(17, "File exists", str(self))  # ... so ours fails

    monkeypatch.setattr(pathlib.Path, "symlink_to", racing)
    actions = link_repo(dr, repo)
    assert all("created concurrently" in a for a in actions)
    assert os.readlink(repo / "runs") == str(dr.root / "runs")
