"""Shared test fixtures. Every test uses a temporary data root; nothing touches the repo symlinks."""

from __future__ import annotations

import pytest

from chord.data.fixture import make_fixture_families
from chord.storage import DataRoot


@pytest.fixture
def data_root(tmp_path) -> DataRoot:
    dr = DataRoot(tmp_path / "root")
    dr.ensure_layout()
    return dr


@pytest.fixture(scope="session")
def families():
    return make_fixture_families(n_families=3, seed=42)


@pytest.fixture(scope="session")
def built_fixture(tmp_path_factory):
    """One rendered fixture dataset shared across tests (rendering is the slow part)."""
    from chord.data.build import BuildConfig, build_fixture_dataset, load_dataset

    dr = DataRoot(tmp_path_factory.mktemp("built") / "root")
    dr.ensure_layout()
    summary = build_fixture_dataset(dr, "data/datasets/test_fixture", BuildConfig(n_families=3, seed=42))
    return dr, summary, load_dataset(dr, "data/datasets/test_fixture")
