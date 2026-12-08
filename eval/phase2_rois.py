"""Phase 2 report: per-part ROIs on both BG_00 photos and the containment check.

Containment check: for each verifiable part, find where the real part is (radial circle fit
on round parts; otherwise an orientation-aware outline search, inside the ROI first and
widened to TWICE the padding if nothing there matches), then check that the part, moved
there, lies inside its padded ROI. Parts the locator cannot place reliably are listed under
`roi_manual_review` in data/expected/<case>.yaml after a visual check. Parts the ground
truth lists as MISSING are reported as n/a.

    python -m eval.phase2_rois [--out outputs/phase2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from vizexpert.config import load_config
from eval.measure_testimage2 import fit_circle_radial
from vizexpert.geometry.search import filled_outline, oriented_translation_search
from vizexpert.io.loader import load_case, read_image
from vizexpert.parts.roi import project_parts
from vizexpert.parts.spec import compute_part_specs
from vizexpert.registration import preprocess as pp
from vizexpert.registration import register
from vizexpert.registration.oriented import OrientedEdges
from vizexpert.viz.overlay import downscale, draw_rois, part_color, put_label, save_png

ROOT = Path(__file__).resolve().parents[1]


def photo_edges(real, rc) -> OrientedEdges:
    g = pp.clahe(pp.to_gray(real), rc["clahe_clip"], rc["clahe_tile"])
    return OrientedEdges(g, rc["qa_oriented_scale"], rc["qa_orientation_bins"], rc["edge_blur_sigma"],
                         rc["edge_hi_percentile"])


def _is_compact(r) -> bool:
    """Round-ish front-view part (washer, nut, bolt head): the radial circle fit applies."""
    x, y, w, h = r.bbox
    m = r.mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros_like(m), cnts, -1, 1, -1)
    fill = filled.sum() / (np.pi * (max(w, h) / 2.0) ** 2)
    return max(w, h) / max(min(w, h), 1) < 1.35 and fill > 0.6


def locate_circle(gray: np.ndarray, r) -> dict:
    """Real centre of a round part: radial circle fit on its outer rim, started at the expected
    centre and re-started from the fit (twice). Returns offset vs the expected bbox centre."""
    x, y, w, h = r.bbox
    ex, ey = x + w / 2.0, y + h / 2.0
    r0 = max(w, h) / 2.0
    cx, cy = ex, ey
    fit = None
    for _ in range(3):
        fit = fit_circle_radial(gray, (cx, cy), 0.75 * r0, 1.3 * r0 + 15)
        cx, cy = fit["cx"], fit["cy"]
    good = fit["rms_residual"] <= 4.0 and fit["inlier_rays"] >= 0.5 * fit["rays"] and         abs(fit["r"] - r0) <= 0.35 * r0
    return {"dx": int(round(cx - ex)), "dy": int(round(cy - ey)), "ok": bool(good),
            "detail": f"circle r={fit['r']:.0f} (exp {r0:.0f}) rms={fit['rms_residual']:.1f} "
                      f"rays={fit['inlier_rays']}/{fit['rays']}"}


def containment(rois, edges, gray, expected_missing: set[int], max_radius: int = 300,
                min_support: float = 0.3) -> list[dict]:
    """Where is each verifiable part really, and is that inside its padded ROI?

    Round front-view parts (washers, nuts, bolt heads): radial circle fit on the rim.
    Everything else: orientation-aware translation search of the filled CAD outline over a
    window of twice the padding (so a part outside its ROI would be found there).
    `edges`: OrientedEdges of the photo; `gray`: CLAHE grey photo.
    """
    rows = []
    for r in rois:
        if not r.visible:
            continue
        x, y, w, h = r.bbox
        radius = min(2 * r.pad_px, max_radius)
        loc = locate_circle(gray, r) if r.area < 0.05 * gray.size and _is_compact(r) else None
        if loc is not None and loc["ok"]:
            method, dx, dy, ok, detail = "circle", loc["dx"], loc["dy"], True, loc["detail"]
            at_edge = max(abs(dx), abs(dy)) >= radius
        else:
            # Nearest good match first: search inside the ROI (+-pad); only if nothing there has
            # enough support, widen to 2x pad (so a part outside its ROI is still found).
            pts, nrm = filled_outline(r.mask, (x, y))
            method = "edge-template"
            for rad, label in ((min(r.pad_px, max_radius), "roi"), (radius, "wide")):
                s = oriented_translation_search(pts, nrm, edges, rad, step=4 if rad <= 150 else 6)
                ok = s["support"] >= min_support
                if ok and not s["at_edge"]:
                    break
            dx, dy, at_edge = s["dx"], s["dy"], s["at_edge"] and label == "wide"
            detail = f"{label} search, support {s['support_at_zero']:.2f}->{s['support']:.2f}"
            if loc is not None:
                detail += f"; circle fit rejected ({loc['detail']})"
        sx0, sy0, sx1, sy1 = x + dx, y + dy, x + w + dx, y + h + dy
        rx0, ry0, rx1, ry1 = r.roi
        margin = min(sx0 - rx0, sy0 - ry0, rx1 - sx1, ry1 - sy1)
        if r.stencil in expected_missing:
            verdict = "n/a (expected MISSING)"
        elif at_edge:
            verdict = "UNCERTAIN (optimum at search edge)"
        elif not ok:
            verdict = "UNCERTAIN (weak fit)"
        else:
            verdict = "inside" if margin >= 0 else "OUTSIDE"
        rows.append({"stencil": r.stencil, "name": r.name, "symmetry": r.symmetry, "pad_px": r.pad_px,
                     "method": method, "search_radius_px": radius, "found_dx": dx, "found_dy": dy,
                     "found_offset_px": round(float(np.hypot(dx, dy)), 1), "fit": detail,
                     "margin_px": int(margin), "roi_clipped": r.roi_clipped, "verdict": verdict})
    return rows


def contact_sheet(real, rois, rows, tile_h: int = 300, per_row: int = 5, large_frac: float = 0.05) -> np.ndarray:
    by = {r["stencil"]: r for r in rows}
    img_area = real.shape[0] * real.shape[1]
    tiles = []
    for roi in rois:
        if not roi.visible or roi.area > large_frac * img_area:
            continue
        x0, y0, x1, y1 = roi.roi
        t = real[y0:y1, x0:x1].copy()
        cnts = [c - (x0, y0) for c in roi.outline()]
        cv2.drawContours(t, cnts, -1, part_color(roi.stencil), 2, cv2.LINE_AA)
        row = by[roi.stencil]
        moved = [c + (row["found_dx"], row["found_dy"]) for c in cnts]
        cv2.drawContours(t, moved, -1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), part_color(roi.stencil), 3)
        s = tile_h / t.shape[0]
        t = cv2.resize(t, (max(1, int(t.shape[1] * s)), tile_h), interpolation=cv2.INTER_AREA)
        canvas = np.full((tile_h + 44, max(t.shape[1], 260), 3), 255, np.uint8)
        canvas[44:, :t.shape[1]] = t
        cv2.putText(canvas, f"{roi.stencil} {roi.name[:24]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                    cv2.LINE_AA)
        cv2.putText(canvas, f"pad {roi.pad_px}  found ({row['found_dx']:+d},{row['found_dy']:+d})  {row['verdict']}",
                    (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 160) if row["verdict"] == "OUTSIDE" else (0, 0, 0),
                    1, cv2.LINE_AA)
        tiles.append(canvas)
    if not tiles:
        return np.full((10, 10, 3), 255, np.uint8)
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1] + 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for t in tiles]
    rows_img = []
    for i in range(0, len(tiles), per_row):
        chunk = tiles[i:i + per_row]
        chunk += [np.full_like(tiles[0], 255)] * (per_row - len(chunk))
        rows_img.append(np.hstack(chunk))
    return np.vstack(rows_img)


def run(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for case_name in ("case1", "case2"):
        cfg = load_config(ROOT / "configs" / f"{case_name}.yaml")
        case = load_case(cfg)
        vis = compute_part_specs(case.labels, case.parts, cfg["visibility"])
        img_path = cfg["data"]["real_images"][0]
        real, _ = read_image(img_path)
        reg = register(case.cad_bgr, case.labels, real, cfg["registration"])
        rois = project_parts(vis.parts, reg.H, real.shape[:2], cfg, vis.threshold_px)
        with open(cfg["data"]["expected"], encoding="utf-8") as f:
            exp = yaml.safe_load(f)
        non_ok = exp["images"][Path(img_path).name]["non_ok"]
        missing = {int(k) for k, v in non_ok.items() if v == "MISSING"}

        rc = cfg["registration"]
        gray = pp.clahe(pp.to_gray(real), rc["clahe_clip"], rc["clahe_tile"])
        rows = containment(rois, photo_edges(real, rc), gray, missing)

        ov = draw_rois(real, rois, thickness=5, label_scale=1.8)
        small = downscale(ov, 1600)
        put_label(small, f"{case_name}/BG_00  ROIs (outline = expected region, box = padded ROI)  "
                         f"registration {reg.method} {reg.gate}", (12, 30), 0.65)
        save_png(out_dir / f"{case_name}_rois.png", small)
        save_png(out_dir / f"{case_name}_roi_tiles.png", contact_sheet(real, rois, rows))

        print(f"{case_name}: registration {reg.method} gate={reg.gate} edge={reg.edge_rmse:.2f} "
              f"coverage={reg.edge_coverage:.2f}")
        for r in rows:
            print(f"  {r['stencil']:3d} {r['name'][:34]:34s} pad={r['pad_px']:4d} found=({r['found_dx']:+4d},"
                  f"{r['found_dy']:+4d}) |{r['found_offset_px']:5.1f}| {r['method']:13s} margin={r['margin_px']:5d}  "
                  f"{r['verdict']:24s} {r['fit']}")
        nv = [{"stencil": r.stencil, "name": r.name, "reason": r.reason} for r in rois if not r.visible]
        summary[case_name] = {"registration": {k: v for k, v in reg.to_dict().items() if k != "candidates"},
                              "containment": rows, "manual_review": exp.get("roi_manual_review") or {},
                              "not_visible": nv}
    with open(out_dir / "phase2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "phase2"))
    run(Path(ap.parse_args().out))
