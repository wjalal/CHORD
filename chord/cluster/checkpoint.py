"""Atomic, restartable checkpoints and deterministic shard progress.

* ``ShardedRunner`` processes items in fixed shards, writes each completed shard atomically with
  its SHA-256 in ``progress.json``, and on restart re-verifies and skips completed shards.
* ``CheckpointPolicy`` decides when to save (every N steps or T seconds, whichever first).
* ``GracefulStop`` turns SIGTERM into a flag the loop checks; periodic saving does not rely on it.
"""

from __future__ import annotations

import io
import pickle
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from chord.hashing import sha256_bytes, sha256_file, stable_hash
from chord.io import atomic_write_bytes, read_json, write_json


class CheckpointError(RuntimeError):
    pass


def save_state(path: str | Path, state: dict) -> str:
    """Pickle a state dict atomically (own files only; never load untrusted checkpoints)."""
    data = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    atomic_write_bytes(path, data)
    return sha256_bytes(data)


def load_state(path: str | Path, expected_sha256: str | None = None) -> dict:
    data = Path(path).read_bytes()
    if expected_sha256 and sha256_bytes(data) != expected_sha256:
        raise CheckpointError(f"checkpoint {path} hash mismatch")
    return pickle.loads(data)


@dataclass
class CheckpointPolicy:
    every_steps: int = 500
    every_seconds: float = 1800.0

    def __post_init__(self):
        self._last_step = 0
        self._last_time = time.monotonic()

    def should_save(self, step: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return (step - self._last_step >= self.every_steps
                or now - self._last_time >= self.every_seconds)

    def mark_saved(self, step: int, now: float | None = None) -> None:
        self._last_step = step
        self._last_time = time.monotonic() if now is None else now


class GracefulStop:
    """Context manager: SIGTERM sets ``requested`` instead of killing the process."""

    def __init__(self, signals=(signal.SIGTERM,)):
        self.requested = False
        self._signals = signals
        self._previous = {}

    def _handler(self, signum, frame):
        self.requested = True

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for s in self._signals:
                self._previous[s] = signal.signal(s, self._handler)
        return self

    def __exit__(self, *exc):
        for s, h in self._previous.items():
            signal.signal(s, h)
        return False


class ShardedRunner:
    def __init__(self, out_dir: str | Path, n_items: int, shard_size: int,
                 fn: Callable[[int, int, int], np.ndarray], meta: dict):
        if shard_size <= 0:
            raise ValueError("shard_size must be positive")
        self.out_dir = Path(out_dir)
        self.n_items, self.shard_size, self.fn = n_items, shard_size, fn
        self.meta = {**meta, "n_items": n_items, "shard_size": shard_size}
        self.meta_hash = stable_hash(self.meta)
        self.n_shards = (n_items + shard_size - 1) // shard_size
        self.progress_path = self.out_dir / "progress.json"

    def shard_path(self, i: int) -> Path:
        return self.out_dir / f"shard_{i:05d}.npy"

    def _load_progress(self) -> dict[int, str]:
        if not self.progress_path.exists():
            return {}
        prog = read_json(self.progress_path)
        if prog["meta_hash"] != self.meta_hash:
            raise CheckpointError(f"{self.progress_path} belongs to a different job configuration "
                                  "(manifest/model/shard size changed); use a new output directory")
        done = {}
        for k, digest in prog["completed"].items():
            p = self.shard_path(int(k))
            if p.exists() and sha256_file(p) == digest:
                done[int(k)] = digest
        return done

    def _save_progress(self, done: dict[int, str]) -> None:
        write_json(self.progress_path, {"meta_hash": self.meta_hash, "meta": self.meta,
                                        "n_shards": self.n_shards,
                                        "completed": {str(k): v for k, v in sorted(done.items())}})

    def run(self, max_shards: int | None = None, stop: GracefulStop | None = None) -> dict:
        """Process pending shards in order. Returns {"done": n, "pending": n, "ran": [...]}."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        done = self._load_progress()
        ran = []
        for i in range(self.n_shards):
            if i in done:
                continue
            if (max_shards is not None and len(ran) >= max_shards) or (stop and stop.requested):
                break
            start, end = i * self.shard_size, min(self.n_items, (i + 1) * self.shard_size)
            arr = np.asarray(self.fn(i, start, end))
            if len(arr) != end - start:
                raise CheckpointError(f"shard {i}: fn returned {len(arr)} rows, expected {end - start}")
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            data = buf.getvalue()
            atomic_write_bytes(self.shard_path(i), data)
            done[i] = sha256_bytes(data)
            self._save_progress(done)
            ran.append(i)
        return {"done": len(done), "pending": self.n_shards - len(done), "ran": ran}

    def complete(self) -> bool:
        return len(self._load_progress()) == self.n_shards

    def assemble(self) -> np.ndarray:
        if not self.complete():
            raise CheckpointError("cannot assemble: shards pending")
        return np.concatenate([np.load(self.shard_path(i), allow_pickle=False)
                               for i in range(self.n_shards)])
