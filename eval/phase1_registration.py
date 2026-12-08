"""Phase 1 report: registration QA for every real image, overlays, H consistency,
and the TestImage2 ground-truth shift measurement.

    python -m eval.phase1_registration [--out outputs/phase1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from eval.measure_testimage2 import displacement, fit_circle_radial, rigid_fit
from vizexpert.config import load_config
from vizexpert.io.loader import load_case, read_image
from vizexpert.parts.spec import compute_part_specs
from vizexpert.registration import register
from vizexpert.registration.homography import warp_points
from vizexpert.viz.overlay import (crop, downscale, draw_outlines, put_label, registration_overlay, save_png,
                                   visible_label_image, warp_labels)

ROOT = Path(__file__).resolve().parents[1]
ZOOMS = {  # (stencil to centre on, half-size px, label)
    "case1": [(24, 260, "TR stack: large_washer_1 + hex nut .021")],
    "case2": [(28, 200, "Bolts_M8_4 (present)"), (30, 200, "Bolts_M8_2 (expected missing)")],
}


def _fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _fit_centre(gray, start, r_min, r_max):
    """Radial circle fit, restarted once from its own centre."""
    f = fit_circle_radial(gray, start, r_min, r_max)
    return fit_circle_radial(gray, (f["cx"], f["cy"]), r_min, r_max)


def testimage2_measurement(cfg, case, vis, regs, out_dir: Path) -> dict:
    """Real-to-real ground truth for the TestImage2 edit (washer_1 = 10, nut .021 = 24)."""
    st = cfg["status"]
    r_ref, ref = regs[("case1", "BG_00")]
    r_t2, t2 = regs[("case1", "BG_00_TestImage2")]
    _, t3 = regs[("case1", "BG_00_TestImage3")]
    g_ref, g_t2, g_t3 = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (ref, t2, t3))
    by = {p.stencil: p for p in vis.parts}

    def warped(stencil):
        return warp_labels(by[stencil].full_mask(case.labels.shape).astype(np.uint8), r_ref.H, ref.shape[:2]) > 0

    # part centres in BG_00, fitted on the real photo (start: CAD-projected bbox centre)
    starts = {}
    for s in (10, 24):
        ys, xs = np.nonzero(warped(s))
        starts[s] = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
    washer = _fit_centre(g_ref, starts[10], 110, 165)
    nut = _fit_centre(g_ref, (washer["cx"], washer["cy"]), 50, 100)
    centres = {10: (washer["cx"], washer["cy"]), 24: (nut["cx"], nut["cy"])}

    disc_r = int(washer["r"] - 2)
    fit = rigid_fit(g_ref, g_t2, centres[10], radius=disc_r)
    ctrl = rigid_fit(g_ref, g_t3, centres[10], radius=disc_r)      # unchanged region in TestImage3

    rows = []
    for s, circ in ((10, washer), (24, nut)):
        d_eq = float(np.sqrt(4 * warped(s).sum() / np.pi))
        dx, dy = displacement(fit["M"], centres[s])
        cdx, cdy = displacement(ctrl["M"], centres[s])
        thr_reg, thr_size = st["shift_k_reg"] * r_t2.edge_rmse, st["shift_k_size"] * d_eq
        thr = max(thr_reg, thr_size)
        rows.append({"stencil": s, "name": by[s].name, "centre_BG_00": [round(c, 1) for c in centres[s]],
                     "centre_fit_radius_px": circ["r"], "centre_fit_rms_px": circ["rms_residual"],
                     "dx": dx, "dy": dy, "shift": float(np.hypot(dx, dy)),
                     "control_TestImage3_shift": float(np.hypot(cdx, cdy)),
                     "d_eq_px": d_eq, "thr_3xRMSE_px": thr_reg, "thr_0.25d_px": thr_size, "threshold_px": thr,
                     "shifted": bool(np.hypot(dx, dy) > thr)})
    # sensitivity: displacement of points within 5 px of the fitted washer centre
    fp = np.array(fit["fixed_point"]) if fit["fixed_point"] else None
    rot = np.radians(fit["angle_cw_deg"])
    per_px = float(2 * abs(np.sin(rot / 2)))                       # |R - I|: px of shift per px of centre error
    result = {"rigid_fit": fit, "control_rigid_fit_TestImage3": ctrl, "parts": rows,
              "fixed_point_to_washer_centre_px": None if fp is None else float(np.hypot(*(fp - centres[10]))),
              "shift_per_px_of_centre_error": per_px}
    print("TestImage2 rigid fit:", json.dumps({k: fit[k] for k in ("score", "angle_cw_deg", "fixed_point",
                                                                  "disc_centre_translation")}))
    print("TestImage2 control (TestImage3):", json.dumps({k: ctrl[k] for k in ("score", "angle_cw_deg",
                                                                              "disc_centre_translation")}))
    for r in rows:
        print(f"  {r['stencil']:3d} {r['name'][:28]:28s} dx={r['dx']:+.1f} dy={r['dy']:+.1f} |shift|={r['shift']:.1f}px"
              f"  threshold=max({r['thr_3xRMSE_px']:.1f}, {r['thr_0.25d_px']:.1f})={r['threshold_px']:.1f}"
              f"  SHIFTED={r['shifted']}  control={r['control_TestImage3_shift']:.2f}px")

    # visual: BG_00 with fitted circles (green) | TestImage2 with the circles mapped by the fit (magenta)
    cx, cy = (int(round(c)) for c in centres[10])
    half = int(washer["r"] + 90)
    M = np.asarray(fit["M"])
    panels = []
    for img, title in ((ref, "BG_00: fitted washer + nut centres"),
                       (t2, f"TestImage2: stack rotated {fit['angle_cw_deg']:.1f} deg cw")):
        im = img.copy()
        for s, circ in ((10, washer), (24, nut)):
            c = np.array(centres[s])
            cv2.circle(im, tuple(np.round(c).astype(int)), int(circ["r"]), (0, 220, 0), 2, cv2.LINE_AA)
            cv2.drawMarker(im, tuple(np.round(c).astype(int)), (0, 220, 0), cv2.MARKER_CROSS, 18, 2)
            if img is t2:
                q = M @ np.array([c[0], c[1], 1.0])
                cv2.circle(im, tuple(np.round(q).astype(int)), int(circ["r"]), (255, 0, 255), 2, cv2.LINE_AA)
                cv2.drawMarker(im, tuple(np.round(q).astype(int)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
        # a radial tick on the nut to show the rotation
        a = np.array(centres[24]); tip = a + np.array([0, -nut["r"]])
        cv2.line(im, tuple(np.round(a).astype(int)), tuple(np.round(tip).astype(int)), (0, 220, 0), 2, cv2.LINE_AA)
        if img is t2:
            qa, qt = M @ np.append(a, 1), M @ np.append(tip, 1)
            cv2.line(im, tuple(np.round(qa).astype(int)), tuple(np.round(qt).astype(int)), (255, 0, 255), 2, cv2.LINE_AA)
        tile = im[cy - half:cy + half, cx - half:cx + half].copy()
        put_label(tile, title, (8, 24), 0.6)
        panels.append(tile)
    save_png(out_dir / "testimage2_shift.png", np.hstack(panels))
    return result


def run(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, Hs, regs = [], {}, {}
    cases = {}
    for case_name in ("case1", "case2"):
        cfg = load_config(ROOT / "configs" / f"{case_name}.yaml")
        case = load_case(cfg)
        vis = compute_part_specs(case.labels, case.parts, cfg["visibility"])
        cases[case_name] = (cfg, case, vis)
        for img_path in cfg["data"]["real_images"]:
            real, _ = read_image(img_path)
            r = register(case.cad_bgr, case.labels, real, cfg["registration"])
            stem = Path(img_path).stem
            regs[(case_name, stem)] = (r, real)
            Hs[(case_name, stem)] = r.H
            (out_dir / case_name).mkdir(exist_ok=True)
            with open(out_dir / case_name / f"{stem}_registration.json", "w", encoding="utf-8") as f:
                json.dump(r.to_dict(), f, indent=2)
            ov = registration_overlay(real, case.labels.shape, vis.parts, r.H, thickness=6)
            small = downscale(ov, 1600)
            put_label(small, f"{case_name}/{stem}  {r.method}  edge RMSE {r.edge_rmse:.2f}px  {r.gate}", (15, 35))
            save_png(out_dir / case_name / f"{stem}_overlay.png", small)
            rows.append({
                "case": case_name, "image": Path(img_path).name, "method": r.method,
                "sift_matches": r.n_matches, "inliers_final_H": r.n_inliers, "inlier_rmse_px": r.inlier_rmse,
                "edge_rmse_px": r.edge_rmse, "edge_rmse_all_parts_px": r.edge_rmse_all_parts,
                "gate": r.gate, "seconds": round(r.seconds, 1),
            })
            print(f"{case_name}/{stem}: {r.method} gate={r.gate} edge={r.edge_rmse:.2f} "
                  f"all={_fmt(r.edge_rmse_all_parts)} inliers={r.n_inliers}/{r.n_matches} "
                  f"inlierRMSE={_fmt(r.inlier_rmse)} ({r.seconds:.1f}s)", flush=True)

        # zooms on BG_00 (thin outlines at full resolution)
        r, real = regs[(case_name, "BG_00")]
        wl = warp_labels(visible_label_image(case.labels.shape, vis.parts), r.H, real.shape[:2])
        thin = draw_outlines(real, wl, thickness=2)
        tiles = []
        for stencil, half, label in ZOOMS[case_name]:
            ys, xs = np.nonzero(wl == stencil)
            tile = crop(thin, (xs.mean(), ys.mean()), half)
            put_label(tile, label, (8, 24), 0.6)
            tiles.append(tile)
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                 for t in tiles]
        save_png(out_dir / case_name / "BG_00_zoom.png", np.hstack(tiles))

    # H consistency across the 4 case-1 photos (assembly bbox corners)
    cfg1, case1, vis1 = cases["case1"]
    ys, xs = np.nonzero(case1.labels)
    quad = np.array([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]], float)
    stems = [Path(p).stem for p in cfg1["data"]["real_images"]]
    corners = {s: warp_points(Hs[("case1", s)], quad) for s in stems}
    vs_ref = {s: float(np.max(np.linalg.norm(corners[s] - corners["BG_00"], axis=1))) for s in stems}
    pairwise = max(float(np.max(np.linalg.norm(corners[a] - corners[b], axis=1))) for a in stems for b in stems)
    h_consistency = {"max_corner_diff_vs_BG_00_px": vs_ref, "max_pairwise_corner_diff_px": pairwise}
    print("H consistency:", json.dumps(h_consistency))

    t2 = testimage2_measurement(cfg1, case1, vis1, regs, out_dir)

    summary = {"registration": rows, "h_consistency_case1": h_consistency, "testimage2": t2}
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "phase1"))
    run(Path(ap.parse_args().out))
