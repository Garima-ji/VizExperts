"""On-disk cache of registration results, keyed by a hash of (CAD render, label mask, photo,
registration config). Registration is deterministic and takes 15-55 s on CPU, so the CLI and
the Streamlit app reuse a result whenever the same CAD + photo come back.

Bump CACHE_VERSION whenever the registration code changes its output.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from vizexpert.registration.register import RegistrationResult, register

CACHE_VERSION = "reg-v2"   # v2: rotation search fields (rotation_info.G)


def cache_key(cad_bgr: np.ndarray, labels: np.ndarray, real_bgr: np.ndarray, cfg: dict) -> str:
    h = hashlib.sha256(CACHE_VERSION.encode())
    for a in (cad_bgr, labels, real_bgr):
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    h.update(json.dumps(cfg, sort_keys=True, default=str).encode())
    return h.hexdigest()[:32]


def _to_json(r: RegistrationResult) -> dict:
    return {"H": r.H.tolist(), "method": r.method, "gate": r.gate, "n_matches": r.n_matches,
            "n_inliers": r.n_inliers, "inlier_rmse": r.inlier_rmse, "edge_rmse": r.edge_rmse,
            "edge_coverage": r.edge_coverage, "edge_rmse_plain": r.edge_rmse_plain,
            "edge_rmse_all_parts": r.edge_rmse_all_parts, "sanity_ok": r.sanity_ok, "messages": r.messages,
            "anchors": r.anchors, "seconds": r.seconds, "rotation_deg": r.rotation_deg,
            "rotation_path": r.rotation_path, "rotation_info": r.rotation_info}


def _from_json(d: dict) -> RegistrationResult:
    return RegistrationResult(
        H=np.array(d["H"], np.float64), method=d["method"], gate=d["gate"], n_matches=d["n_matches"],
        n_inliers=d["n_inliers"], inlier_rmse=d["inlier_rmse"], edge_rmse=d["edge_rmse"],
        edge_coverage=d["edge_coverage"], edge_rmse_plain=d["edge_rmse_plain"],
        edge_rmse_all_parts=d["edge_rmse_all_parts"], sanity_ok=d["sanity_ok"], messages=list(d["messages"]),
        candidates=[], anchors=list(d["anchors"]), seconds=d["seconds"], rotation_deg=d.get("rotation_deg"),
        rotation_path=d.get("rotation_path", "off"), rotation_info=d.get("rotation_info"))


def _register(cad_bgr, labels, real_bgr, cfg) -> RegistrationResult:
    """The frozen registration, wrapped by the in-plane rotation search when enabled."""
    if cfg.get("rotation_search", False):
        from vizexpert.registration.rotation import register_any_rotation
        return register_any_rotation(cad_bgr, labels, real_bgr, cfg)
    return register(cad_bgr, labels, real_bgr, cfg)


def register_cached(cad_bgr: np.ndarray, labels: np.ndarray, real_bgr: np.ndarray, cfg: dict,
                    cache_dir: str | Path | None) -> tuple[RegistrationResult, bool]:
    """(result, from_cache). With cache_dir None, always registers."""
    if cache_dir is None:
        return _register(cad_bgr, labels, real_bgr, cfg), False
    cache_dir = Path(cache_dir)
    f = cache_dir / f"{cache_key(cad_bgr, labels, real_bgr, cfg)}.json"
    if f.exists():
        try:
            return _from_json(json.loads(f.read_text(encoding="utf-8"))), True
        except (ValueError, KeyError):
            pass                                   # corrupt entry: recompute
    r = _register(cad_bgr, labels, real_bgr, cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(_to_json(r)), encoding="utf-8")
    return r, False
