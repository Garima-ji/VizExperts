"""Freeze every threshold, weight and rule into configs/frozen_v<N>.yaml (Phase 6, overfitting control).

    python -m eval.freeze            # writes configs/frozen_v1.yaml + configs/frozen_v1.lock.json

The frozen file holds all settings of configs/default.yaml plus the per-case rule lists
(front-face parts, scale reference) under `cases:`. Case files keep only their data paths.
The lock file logs the file's SHA-256, the time and the git commit; evaluation
(`vizexpert.config.load_frozen`) refuses to run if the frozen file no longer matches its
lock. Any later change means a new version (frozen_v2), re-evaluated from scratch.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
from pathlib import Path

import yaml

from vizexpert.config import CASE_KEYS, frozen_sha256, load_config

ROOT = Path(__file__).resolve().parents[1]


def _plain(o):
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    return o


def build() -> dict:
    common = load_config(ROOT / "configs" / "default.yaml")
    common = {k: v for k, v in common.items() if k not in ("data", "config_path", "case_name")}
    cases = {}
    for name in ("case1", "case2"):
        c = load_config(ROOT / "configs" / f"{name}.yaml")
        cases[name] = {k: c[k] for k in CASE_KEYS if k in c}
        # case files may not override any common setting
        for k, v in c.items():
            if k in common and k not in CASE_KEYS and v != common[k]:
                raise SystemExit(f"{name}.yaml overrides common setting '{k}': move it to default.yaml first")
    return _plain({**common, "cases": cases})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--force", action="store_true", help="overwrite an existing frozen file (avoid: bump the version)")
    a = ap.parse_args()
    out = ROOT / "configs" / f"frozen_{a.version}.yaml"
    lock = out.with_suffix(".lock.json")
    if out.exists() and not a.force:
        raise SystemExit(f"{out.name} exists: frozen settings are never changed. Freeze a new version instead.")
    created = _dt.datetime.now().isoformat(timespec="seconds")
    header = (f"# FROZEN settings {a.version} ({created}). Do not edit: evaluation checks this file against\n"
              f"# {lock.name}. Any change = a new version (python -m eval.freeze --version v2), re-evaluated.\n")
    text = header + yaml.safe_dump(build(), sort_keys=False, default_flow_style=None, width=110)
    out.write_text(text, encoding="utf-8", newline="\n")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip())
    except OSError:
        commit, dirty = None, None
    log = {"version": a.version, "file": out.name, "sha256": frozen_sha256(out),
           "created": created, "git_commit": commit, "working_tree_dirty": dirty,
           "note": "thresholds chosen on the 5 provided photos (tuning set); frozen before any synthetic sample "
                   "was generated"}
    lock.write_text(json.dumps(log, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} and {lock.relative_to(ROOT)}  sha256 {log['sha256'][:16]}...")


if __name__ == "__main__":
    main()
