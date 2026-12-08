"""Registration robustness (decision 17): perturb a real photo with a known similarity
transform and check that registration either recovers the perturbed homography or
returns REGISTRATION_FAILED, never a wrong H that passes the gate.

    python -m eval.registration_perturbation [--out outputs/phase2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vizexpert.config import load_config
from vizexpert.io.loader import load_case, read_image
from vizexpert.parts.spec import compute_part_specs
from vizexpert.registration import register
from vizexpert.registration.homography import warp_points
from vizexpert.registration.register import GATE_FAIL, GATE_PASS

ROOT = Path(__file__).resolve().parents[1]

# name, tx, ty, angle (deg, counter-clockwise), scale, in_range (within sanity limits)
PERTURBATIONS = [
    ("none", 0, 0, 0, 1.00, True),
    ("tx+200", 200, 0, 0, 1.00, True),
    ("tx-200", -200, 0, 0, 1.00, True),
    ("ty+200", 0, 200, 0, 1.00, True),
    ("ty-200", 0, -200, 0, 1.00, True),
    ("rot+5", 0, 0, 5, 1.00, True),
    ("rot-5", 0, 0, -5, 1.00, True),
    ("scale0.90", 0, 0, 0, 0.90, True),
    ("scale1.10", 0, 0, 0, 1.10, True),
    ("combo(+150,-120,+4deg,x1.08)", 150, -120, 4, 1.08, True),
    ("combo(-180,+160,-5deg,x0.92)", -180, 160, -5, 0.92, True),
    ("rot+20 (out of range)", 0, 0, 20, 1.00, False),
    ("scale1.35 (out of range)", 0, 0, 0, 1.35, False),
]
QUICK = ["tx+200", "combo(-180,+160,-5deg,x0.92)", "rot+20 (out of range)"]


def perturb(img: np.ndarray, tx: float, ty: float, angle: float, scale: float):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return out, np.vstack([M, [0, 0, 1]])


def verdict_for(gate: str, err_px: float, pass_tol: float, warn_tol: float) -> str:
    """Contract: PASS => part centres within pass_tol; WARN => within warn_tol; FAIL is always safe."""
    if gate == GATE_FAIL:
        return "failed safely (REGISTRATION_FAILED)"
    tol = pass_tol if gate == GATE_PASS else warn_tol
    if err_px <= tol:
        return "recovered" if gate == GATE_PASS else "recovered (warned)"
    return "SILENTLY WRONG"


def run_case(config: Path, names: list[str] | None = None, pass_tol_px: float = 10.0, warn_tol_px: float = 20.0,
             log=print) -> list[dict]:
    """Error = max displacement, over all verifiable part centroids, between the recovered H and
    P @ H_ref (H_ref = registration of the unperturbed photo)."""
    cfg = load_config(config)
    case = load_case(cfg)
    vis = compute_part_specs(case.labels, case.parts, cfg["visibility"])
    cents = np.array([p.centroid for p in vis.visible])
    real, _ = read_image(cfg["data"]["real_images"][0])
    rcfg = cfg["registration"]
    ref = register(case.cad_bgr, case.labels, real, rcfg)
    log(f"  {cfg['case_name']} reference: {ref.method} gate={ref.gate} edge={ref.edge_rmse:.2f} "
        f"coverage={ref.edge_coverage:.2f}")
    rows = []
    for name, tx, ty, ang, sc, in_range in PERTURBATIONS:
        if names and name not in names:
            continue
        img, P = perturb(real, tx, ty, ang, sc)
        r = register(case.cad_bgr, case.labels, img, rcfg)
        expected = P @ ref.H
        err = float(np.linalg.norm(warp_points(r.H, cents) - warp_points(expected, cents), axis=1).max())
        verdict = verdict_for(r.gate, err, pass_tol_px, warn_tol_px)
        row = {"case": cfg["case_name"], "perturbation": name, "in_range": in_range, "method": r.method,
               "gate": r.gate, "edge_rmse_px": round(r.edge_rmse, 2), "coverage": round(r.edge_coverage, 2),
               "max_part_centre_error_px": round(err, 1), "verdict": verdict, "seconds": round(r.seconds, 1)}
        rows.append(row)
        log(f"  {row['case']} {name:30s} {r.method:30s} gate={r.gate:20s} edge={r.edge_rmse:5.2f} "
            f"cov={r.edge_coverage:.2f} centre_err={err:7.1f}px -> {verdict}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "phase2"))
    ap.add_argument("--quick", action="store_true", help="only the quick subset")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in ("case1", "case2"):
        names = QUICK if (args.quick or case == "case2") else None
        print(f"{case}:", flush=True)
        rows += run_case(ROOT / "configs" / f"{case}.yaml", names, log=lambda s: print(s, flush=True))
    with open(out / "registration_perturbation.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    wrong = [r for r in rows if r["verdict"] == "SILENTLY WRONG"]
    unrecovered = [r for r in rows if r["in_range"] and not r["verdict"].startswith("recovered")]
    print(f"{len(rows)} runs; silently wrong: {len(wrong)}; in-range not recovered: {len(unrecovered)}")


if __name__ == "__main__":
    main()
