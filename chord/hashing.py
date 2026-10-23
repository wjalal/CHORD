"""Stable content hashing for IDs, manifests and integrity checks."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

_CHUNK = 1 << 20


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _canon(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        # repr round-trips floats exactly and is stable across platforms.
        return repr(obj)
    if isinstance(obj, dict):
        return {str(k): _canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        return _canon(obj.item())
    return obj


def canonical_json(obj: Any) -> str:
    return json.dumps(_canon(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def stable_hash(obj: Any, length: int | None = None) -> str:
    """Order-independent (for dict keys) SHA-256 of a JSON-able object."""
    digest = sha256_bytes(canonical_json(obj).encode("utf-8"))
    return digest[:length] if length else digest


def dataframe_hash(df: pd.DataFrame, sort_by: list[str] | None = None) -> str:
    """Hash of a table's content, independent of row order when ``sort_by`` is given."""
    if sort_by:
        df = df.sort_values(sort_by, kind="mergesort")
    cols = sorted(df.columns)
    records = df[cols].to_dict(orient="records")
    return stable_hash({"columns": cols, "rows": records})
