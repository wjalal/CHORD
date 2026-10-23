"""YAML config loading. Configs never contain credentials or node-specific paths."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    for banned in ("data_root", "password", "token"):
        if banned in cfg:
            raise ValueError(f"{path}: '{banned}' must not be set in a config file; "
                             "pass --data-root at run time")
    return cfg
