"""Bulk-storage layout under a per-node data root.

Every bulk artifact (raw downloads, normalized tables, rendered charts, embeddings, run outputs,
model caches) lives under a *data root* that must be given explicitly at run time, via
``--data-root`` or the ``CHORD_DATA_ROOT`` environment variable. There is deliberately no default:
each node has its own scratch location.

Persisted manifests store paths *relative to the data root* (e.g. ``data/charts/c_ab12.png``), so a
dataset built on one node is readable on another node whose data root holds the same tree.

For convenience the repository gets symlinks ``data``, ``runs`` and ``cache`` pointing into the
data root. Library code never resolves paths through these symlinks; it always joins onto the
explicit data root. Relinking to a new root therefore never disturbs a running job.
"""

from __future__ import annotations

import json
import os
import socket
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ENV_VAR = "CHORD_DATA_ROOT"
LAYOUT_VERSION = 1
MARKER_NAME = ".chord_storage.json"

# Top-level entries under the data root that are exposed as repo symlinks.
LINKED_DIRS = ("data", "runs", "cache")
DATA_SUBDIRS = ("raw", "normalized", "datasets", "embeddings")
CACHE_SUBDIRS = ("huggingface", "matplotlib")

REPO_ROOT = Path(__file__).resolve().parent.parent


class StorageError(RuntimeError):
    pass


def resolve_data_root(cli_value: str | os.PathLike | None) -> Path:
    """Return the data root from the CLI flag, else the environment; error if neither is set."""
    value = cli_value if cli_value not in (None, "") else os.environ.get(ENV_VAR)
    if not value:
        raise StorageError(
            f"No data root given. Pass --data-root /path/on/this/node or set {ENV_VAR}. "
            "Bulk data is never written inside the repository."
        )
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise StorageError(f"Data root must be an absolute path, got {value!r}")
    return root


@dataclass(frozen=True)
class DataRoot:
    root: Path

    def path(self, rel: str | os.PathLike) -> Path:
        """Resolve a data-root-relative path (as stored in manifests) to an absolute path."""
        rel = Path(rel)
        if rel.is_absolute():
            raise StorageError(f"Expected a data-root-relative path, got absolute {rel}")
        if ".." in rel.parts:
            raise StorageError(f"Relative path may not escape the data root: {rel}")
        return self.root / rel

    def rel(self, path: str | os.PathLike) -> str:
        """Convert an absolute path under the data root to its portable relative form."""
        p = Path(path)
        if not p.is_absolute():
            return p.as_posix()
        try:
            return p.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError as exc:
            raise StorageError(f"{p} is not under data root {self.root}") from exc

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    def ensure_layout(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for name in LINKED_DIRS:
            (self.root / name).mkdir(exist_ok=True)
        for sub in DATA_SUBDIRS:
            (self.data / sub).mkdir(exist_ok=True)
        for sub in CACHE_SUBDIRS:
            (self.cache / sub).mkdir(exist_ok=True)
        marker = self.root / MARKER_NAME
        if not marker.exists():
            marker.write_text(
                json.dumps(
                    {
                        "layout_version": LAYOUT_VERSION,
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                        "created_on_host": socket.gethostname(),
                    },
                    indent=2,
                )
                + "\n"
            )
        else:
            info = json.loads(marker.read_text())
            if info.get("layout_version") != LAYOUT_VERSION:
                raise StorageError(
                    f"{marker} has layout_version {info.get('layout_version')}, "
                    f"code expects {LAYOUT_VERSION}"
                )

    def configure_env(self) -> None:
        """Point model/plot caches into the data root unless the user already set them."""
        os.environ.setdefault("HF_HOME", str(self.cache / "huggingface"))
        os.environ.setdefault("MPLCONFIGDIR", str(self.cache / "matplotlib"))


def link_repo(data_root: DataRoot, repo_root: Path = REPO_ROOT) -> list[str]:
    """Create/refresh repo symlinks into the data root. Returns human-readable actions.

    Real files or directories at the link locations are never moved or deleted; that is an error
    the user must resolve by hand. A symlink to a different root is re-pointed with a warning.
    """
    actions = []
    for name in LINKED_DIRS:
        link = repo_root / name
        target = data_root.root / name
        if link.is_symlink():
            current = Path(os.readlink(link))
            if current == target:
                actions.append(f"ok      {link} -> {target}")
                continue
            warnings.warn(f"re-pointing {link}: {current} -> {target}", stacklevel=2)
            link.unlink()  # removes only the symlink, never its target
            link.symlink_to(target, target_is_directory=True)
            actions.append(f"relink  {link} -> {target} (was {current})")
        elif link.exists():
            raise StorageError(
                f"{link} is a real file/directory, not a symlink. Move its contents under "
                f"{target} yourself, remove it, then re-run."
            )
        else:
            try:
                link.symlink_to(target, target_is_directory=True)
            except FileExistsError:  # a concurrent CLI process created it first
                if not (link.is_symlink() and Path(os.readlink(link)) == target):
                    raise
                actions.append(f"ok      {link} -> {target} (created concurrently)")
                continue
            actions.append(f"link    {link} -> {target}")
    return actions


def open_data_root(
    cli_value: str | os.PathLike | None, *, link: bool = True, repo_root: Path = REPO_ROOT
) -> DataRoot:
    """Resolve, initialize and (optionally) symlink the data root. Call once per CLI invocation."""
    dr = DataRoot(resolve_data_root(cli_value))
    dr.ensure_layout()
    dr.configure_env()
    if link:
        link_repo(dr, repo_root)
    return dr
