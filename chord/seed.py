"""Deterministic seeding. Child seeds are derived by hashing, never by sequential RNG draws,
so adding a new chart or question does not shift the seeds of existing ones."""

from __future__ import annotations

import os
import random

import numpy as np

from chord.hashing import stable_hash


def derive_seed(base_seed: int, *parts: object) -> int:
    return int(stable_hash([int(base_seed), [str(p) for p in parts]], length=8), 16)


def rng(base_seed: int, *parts: object) -> np.random.Generator:
    return np.random.default_rng(derive_seed(base_seed, *parts))


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
