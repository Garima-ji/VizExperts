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


# per-case rule lists (everything else is common to all cases)
CASE_KEYS = ("front_face", "scale")


CRLF, LF = bytes([13, 10]), bytes([10])


class FrozenConfigError(RuntimeError):
    pass


def frozen_sha256(path: str | Path) -> str:
    """SHA-256 of a frozen file with line endings normalised (git may check it out as CRLF)."""
    import hashlib
    return hashlib.sha256(Path(path).read_bytes().replace(CRLF, LF)).hexdigest()


def load_frozen(case_path: str | Path, frozen_path: str | Path | None = None) -> dict[str, Any]:
    """A case config whose settings all come from a frozen file (Phase 6).

    Data paths come from the case file; every threshold, weight and rule comes from the frozen
    file (common settings + `cases.<case_name>`). The frozen file must match the SHA-256 in its
    lock file, else FrozenConfigError: frozen settings are never edited in place.
    """
    import hashlib
    import json
    case_path = Path(case_path)
    frozen_path = Path(frozen_path or case_path.parent / "frozen_v1.yaml")
    lock = json.loads(frozen_path.with_suffix(".lock.json").read_text(encoding="utf-8"))
    sha = frozen_sha256(frozen_path)
    if sha != lock["sha256"]:
        raise FrozenConfigError(f"{frozen_path.name} was modified after freezing (sha256 {sha[:12]} != "
                                f"{lock['sha256'][:12]}). Freeze a new version instead.")
    with open(frozen_path, encoding="utf-8") as f:
        frozen = yaml.safe_load(f)
    case = load_config(case_path)
    name = case["case_name"]
    cases = frozen.pop("cases")
    if name not in cases:
        raise FrozenConfigError(f"{frozen_path.name} has no settings for case '{name}'")
    cfg = {**copy.deepcopy(frozen), **copy.deepcopy(cases[name])}
    cfg.update({"data": case["data"], "case_name": name, "config_path": case["config_path"],
                "frozen": {"version": lock["version"], "sha256": lock["sha256"], "file": frozen_path.name}})
    return cfg
