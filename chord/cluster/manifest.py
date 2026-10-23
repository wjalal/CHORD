"""Run directories: ``runs/<run_id>/{run.json, resources.jsonl, metrics.json, logs/}``."""

from __future__ import annotations

import json
import os
import resource
import socket
import subprocess
import time
from datetime import datetime, timezone

from chord.hashing import stable_hash
from chord.io import read_json, write_json
from chord.storage import REPO_ROOT, DataRoot


class RunExistsError(FileExistsError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=10, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "no-git"


def new_run_id(prefix: str, params: dict) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{stable_hash(params, 6)}"


def create_run(data_root: DataRoot, run_rel: str, owner: str, params: dict,
               dataset_hash: str | None, planned_hours: float | None = None,
               exist_ok: bool = False) -> dict:
    run_dir = data_root.path(run_rel)
    if (run_dir / "run.json").exists() and not exist_ok:
        raise RunExistsError(f"{run_rel} already has run.json; completed runs are never overwritten")
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    record = {"run_rel": run_rel, "owner": owner, "host": socket.gethostname(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "start_utc": utc_now(),
              "end_utc": None, "git_sha": git_sha(), "dataset_hash": dataset_hash,
              "params": params, "planned_hours": planned_hours, "observed_hours": None,
              "data_root": str(data_root.root), "status": "running"}
    write_json(run_dir / "run.json", record)
    return record


def finalize_run(data_root: DataRoot, run_rel: str, status: str, metrics: dict | None = None,
                 extra: dict | None = None) -> dict:
    run_dir = data_root.path(run_rel)
    record = read_json(run_dir / "run.json")
    start = datetime.fromisoformat(record["start_utc"])
    record.update({"end_utc": utc_now(), "status": status,
                   "observed_hours": (datetime.now(timezone.utc) - start).total_seconds() / 3600})
    record.update(extra or {})
    write_json(run_dir / "run.json", record)
    if metrics is not None:
        write_json(run_dir / "metrics.json", metrics)
    return record


class ResourceSampler:
    """Appends elapsed time, peak RSS and (if torch+CUDA are present) GPU memory samples."""

    def __init__(self, data_root: DataRoot, run_rel: str):
        self.path = data_root.path(f"{run_rel}/resources.jsonl")
        self.t0 = time.monotonic()

    def sample(self, **fields) -> dict:
        rec = {"utc": utc_now(), "elapsed_s": round(time.monotonic() - self.t0, 3),
               "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, **fields}
        try:
            import torch
            if torch.cuda.is_available():
                rec["gpu_mem_alloc_mb"] = torch.cuda.memory_allocated() / 2**20
                rec["gpu_mem_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
        except ImportError:
            pass
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return rec
