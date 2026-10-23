"""Download helper for public sources: retries, timeouts, explicit offline mode, SHA-256 sidecars.

Every fetched file gets ``<file>.meta.json`` with URL, access time, size and hash. A cached file is
re-verified against its sidecar before use and never re-downloaded. Network access only happens in
explicit fetch commands; dataset builds always run offline from a pinned snapshot.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from chord.hashing import sha256_bytes
from chord.io import atomic_write_bytes, read_json, write_json

USER_AGENT = "chord-research/0.1 (academic; contact via project repository)"


class SourceUnavailable(RuntimeError):
    pass


def _default_opener(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # follows redirects
        return resp.read()


def fetch(url: str, dest: str | Path, *, offline: bool, retries: int = 3, timeout: float = 60.0,
          backoff: float = 2.0, validate: Callable[[bytes], None] | None = None,
          opener: Callable[[str, float], bytes] = _default_opener) -> bytes:
    dest = Path(dest)
    sidecar = dest.with_name(dest.name + ".meta.json")
    if dest.exists():
        data = dest.read_bytes()
        if sidecar.exists() and read_json(sidecar)["sha256"] != sha256_bytes(data):
            raise SourceUnavailable(f"cached {dest} does not match its recorded hash")
        return data
    if offline:
        raise SourceUnavailable(f"{dest} is not cached and offline mode is on (source: {url})")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            data = opener(url, timeout)
            if validate:
                validate(data)
            atomic_write_bytes(dest, data)
            write_json(sidecar, {"url": url, "accessed_utc": datetime.now(timezone.utc).isoformat(),
                                 "bytes": len(data), "sha256": sha256_bytes(data)})
            return data
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(backoff ** attempt)
    raise SourceUnavailable(f"failed to fetch {url} after {retries} attempts: {last}")


def validate_json(data: bytes) -> None:
    json.loads(data)
