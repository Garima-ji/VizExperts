"""Phase 3 helper: register every sample photo once (cached) and dump per-part signals.

    python -m eval.phase3_features            # prints the table, writes outputs/phase3/features.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from vizexpert.config import load_config
from vizexpert.io.loader import load_case, read_image
from vizexpert.parts.roi import project_parts
from vizexpert.parts.spec import compute_part_specs
from vizexpert.presence.signals import build_context, part_signals
from vizexpert.registration import register

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs" / "cache"


def registered(case_name: str, cfg: dict, case, img_path: Path):
    """H for one photo, cached on disk (registration is frozen; 15-55 s per photo on CPU)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{case_name}_{img_path.stem}_H.json"
    real, _ = read_image(img_path)
    if f.exists():
        d = json.loads(f.read_text())
        return real, np.array(d["H"]), d["gate"], d["edge_rmse"]
    r = register(case.cad_bgr, case.labels, real, cfg["registration"])
    f.write_text(json.dumps({"H": r.H.tolist(), "gate": r.gate, "edge_rmse": r.edge_rmse}))
    return real, r.H, r.gate, r.edge_rmse


def iter_images(case_name: str):
    cfg = load_config(ROOT / "configs" / f"{case_name}.yaml")
    case = load_case(cfg)
    vis = compute_part_specs(case.labels, case.parts, cfg["visibility"])
    with open(cfg["data"]["expected"], encoding="utf-8") as f:
        exp = yaml.safe_load(f)
    for p in cfg["data"]["real_images"]:
        p = Path(p)
        real, H, gate, rmse = registered(case_name, cfg, case, p)
        rois = project_parts(vis.parts, H, real.shape[:2], cfg, vis.threshold_px)
        yield cfg, case, vis, exp, p, real, H, gate, rmse, rois


def main():
    rows = []
    for case_name in ("case1", "case2"):
        ref = None
        for cfg, case, vis, exp, p, real, H, gate, rmse, rois in iter_images(case_name):
            if cfg["data"].get("reference") and ref is None:
                rp = Path(cfg["data"]["reference"])
                rr, rH, _, _ = registered(case_name, cfg, case, rp)
                ref = (rr, rH)
            ctx = build_context(real, case.labels, H, cfg["registration"])
            non_ok = {int(k): v for k, v in exp["images"][p.name]["non_ok"].items()}
            for r in rois:
                if not r.visible:
                    continue
                s = part_signals(r, ctx, cfg["presence"], ref)
                row = {"case": case_name, "image": p.name, "stencil": r.stencil, "name": r.name[:22],
                       "expected": non_ok.get(r.stencil, "OK"), "s1": s.s1, "s1_0": s.s1_zero, "off": s.offset,
                       "s0": s.s0, "dE": s.delta_e, "gR": s.grad_ratio, "eR": s.edge_ratio, "ring": s.ring_px,
                       "hole": s.hole, "hole_d": s.hole_detail, "s4": s.s4}
                rows.append(row)
                f = lambda v: f"{v:5.2f}" if isinstance(v, float) and v == v else "  -  "
                print(f"{case_name} {p.stem[-10:]:10s} {r.stencil:3d} {r.name[:16]:16s} {row['expected']:8s} "
                      f"S1={f(s.s1)} ({f(s.s1_zero)}) off={s.offset}  S0={f(s.s0)} dE={f(s.delta_e)} "
                      f"gR={f(s.grad_ratio)} eR={f(s.edge_ratio)} ring={s.ring_px:6d}  hole={int(s.hole)} "
                      f"S4={f(s.s4) if s.s4 is not None else '  -  '}  {s.hole_detail}")
    out = ROOT / "outputs" / "phase3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "features.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
