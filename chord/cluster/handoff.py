"""Handoff between account slots: SHA-256 artifact manifest, progress and exact resume command."""

from __future__ import annotations

from datetime import datetime, timezone

from chord.hashing import sha256_file
from chord.io import read_json, write_json, atomic_write_text
from chord.storage import DataRoot


class HandoffValidationError(RuntimeError):
    pass


def artifact_manifest(data_root: DataRoot, artifact_rels: list[str]) -> dict:
    """{relpath: {sha256, bytes}} for files, expanding directories recursively."""
    out = {}
    for rel in artifact_rels:
        p = data_root.path(rel)
        if not p.exists():
            raise HandoffValidationError(f"artifact missing: {rel}")
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
        for f in files:
            if f.name.endswith(".partial"):
                raise HandoffValidationError(f"incomplete artifact (partial write): {data_root.rel(f)}")
            out[data_root.rel(f)] = {"sha256": sha256_file(f), "bytes": f.stat().st_size}
    return out


def write_handoff(data_root: DataRoot, run_dir_rel: str, owner: str, artifacts: list[str],
                  last_completed: str, resume_command: list[str], remaining_budget_h: float | None,
                  pending: list[str], notes: str = "") -> dict:
    manifest = artifact_manifest(data_root, artifacts)
    record = {"owner": owner, "written_utc": datetime.now(timezone.utc).isoformat(),
              "last_completed": last_completed, "resume_command": resume_command,
              "remaining_budget_h": remaining_budget_h, "pending": pending, "artifacts": manifest}
    write_json(data_root.path(f"{run_dir_rel}/handoff.json"), record)
    lines = [f"# Handoff: {run_dir_rel}", "",
             f"- Owner (account that ran this job): **{owner}**",
             f"- Written (UTC): {record['written_utc']}",
             f"- Last completed step/shard: `{last_completed}`",
             f"- Remaining authorized budget for this owner: "
             f"{'not measured' if remaining_budget_h is None else f'{remaining_budget_h:.2f} h'}",
             "", "## Resume (run as the authorized owner of the next slot)", "", "```bash",
             " ".join(resume_command), "```", "", "## Pending work", ""]
    lines += [f"- {p}" for p in pending] or ["- none"]
    lines += ["", "## Artifacts (SHA-256)", "", "| path | bytes | sha256 |", "|---|---:|---|"]
    lines += [f"| `{k}` | {v['bytes']} | `{v['sha256']}` |" for k, v in sorted(manifest.items())]
    if notes:
        lines += ["", "## Notes", "", notes]
    atomic_write_text(data_root.path(f"{run_dir_rel}/handoff.md"), "\n".join(lines) + "\n")
    return record


def verify_handoff(data_root: DataRoot, run_dir_rel: str) -> dict:
    path = data_root.path(f"{run_dir_rel}/handoff.json")
    if not path.exists():
        raise HandoffValidationError(f"no handoff.json in {run_dir_rel}")
    record = read_json(path)
    problems = []
    for rel, info in record["artifacts"].items():
        p = data_root.path(rel)
        if not p.exists():
            problems.append(f"missing {rel}")
        elif sha256_file(p) != info["sha256"]:
            problems.append(f"hash mismatch {rel}")
    if problems:
        raise HandoffValidationError("; ".join(problems))
    return record
