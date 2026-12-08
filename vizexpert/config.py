"""Load YAML configs with `extends` inheritance and resolve data paths."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_raw(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"Circular 'extends' in config: {path}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        base = _load_raw(path.parent / parent, _seen + (path,))
        cfg = _deep_merge(base, cfg)
    return cfg


def load_config(path: str | Path, overrides: dict | None = None) -> dict[str, Any]:
    """Load a case config, apply `extends`, and turn data paths into absolute paths.

    Data paths (`data.root`, `data.expected`) are relative to the config file;
    file names under `data` are relative to `data.root`.
    """
    path = Path(path)
    cfg = _load_raw(path)
    if overrides:
        cfg = _deep_merge(cfg, overrides)

    data = cfg.get("data")
    if data:
        root = (path.parent / data["root"]).resolve()
        data["root"] = root
        for key in ("cad", "mask", "parts_json", "reference"):
            if data.get(key):
                data[key] = root / data[key]
        data["real_images"] = [root / p for p in data.get("real_images", [])]
        if data.get("expected"):
            data["expected"] = (path.parent / data["expected"]).resolve()
    cfg["config_path"] = path.resolve()
    return cfg
