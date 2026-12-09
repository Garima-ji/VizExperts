"""Per-stage figures and tables, shared by the notebook (notebooks/pipeline_walkthrough.ipynb)
and the Streamlit app. Every function takes a PipelineResult (or the case it ran on) and only
reads it: nothing here changes a decision.

Images are BGR uint8 (OpenCV order); `to_rgb` converts for matplotlib / Streamlit.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vizexpert.registration import preprocess as pp
from vizexpert.viz.overlay import (STATUS_COLORS, downscale, draw_rois, part_color, place_labels, put_label,
                                   registration_overlay, status_overlay)
from vizexpert.viz.result import found_outline, legend

ROOT = Path(__file__).resolve().parents[2]


def to_rgb(img: np.ndarray) -> np.ndarray:
    return img[:, :, ::-1] if img.ndim == 3 else img


def titled(img: np.ndarray, text: str, width: int | None = None) -> np.ndarray:
    """Image (optionally resized to `width`) with a dark title bar."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    bar = np.full((40, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def short_name(name: str, n: int = 22) -> str:
    """'hex nut style 1 gradeab_iso-7_BRep_1.017' -> 'hex nut .017'; long names cut to n chars."""
    import re
    m = re.match(r"(hex nut|hex bolt|bolt|washer)\b.*?(\.\d{3})$", name, re.I)
    if m:
        return f"{m.group(1).lower()} {m.group(2)}"
    return name if len(name) <= n else name[:n - 3] + "..."


def grid(tiles: list[np.ndarray], cols: int = 2, gap: int = 8) -> np.ndarray:
    """Tiles of equal width in a grid (rows padded to the tallest tile)."""
    w = max(t.shape[1] for t in tiles)
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        h = max(t.shape[0] for t in row)
        cells = []
        for t in row + [np.full((h, w, 3), 255, np.uint8)] * (cols - len(row)):
            c = np.full((h, w, 3), 255, np.uint8)
            c[:t.shape[0], :t.shape[1]] = t
            cells.append(c)
        rows.append(np.hstack(sum(([c, np.full((h, gap, 3), 255, np.uint8)] for c in cells), [])[:-1]))
    return np.vstack(sum(([r, np.full((gap, r.shape[1], 3), 255, np.uint8)] for r in rows), [])[:-1])


# ---------------------------------------------------------------- 1. data + visibility

def visibility_figure(case, vis, max_width: int = 1400) -> np.ndarray:
    """The CAD part-label mask, colour per verifiable part (with stencil), NOT_VISIBLE in grey,
    next to the CAD render."""
    from vizexpert.parts.spec import render_preview
    mask = render_preview(case.labels, vis, max_width // 2)
    cad = downscale(case.cad_bgr, max_width // 2)
    return grid([titled(cad, "CAD render"), titled(mask, f"label mask: {len(vis.visible)} verifiable, "
                                                         f"{len(vis.parts) - len(vis.visible)} NOT_VISIBLE")])


def visibility_table(vis) -> pd.DataFrame:
    return vis.table()


# ---------------------------------------------------------------- 2. preprocessing

def preprocess_figure(case, real_bgr: np.ndarray, cfg: dict, width: int = 700) -> np.ndarray:
    """What registration compares: CLAHE grey and gradient magnitude, CAD vs photo."""
    rc = cfg["registration"]
    tiles = []
    for name, img in (("CAD", case.cad_bgr), ("photo", real_bgr)):
        g = pp.clahe(pp.to_gray(img), rc["clahe_clip"], rc["clahe_tile"])
        gm = pp.gradient_magnitude(g, rc.get("edge_blur_sigma", 1.0))
        gm = np.clip(255 * gm / max(np.percentile(gm, 99.5), 1e-6), 0, 255).astype(np.uint8)
        tiles += [titled(g, f"{name}: grey + CLAHE", width), titled(gm, f"{name}: gradient magnitude", width)]
    return grid([tiles[0], tiles[2], tiles[1], tiles[3]])


# ---------------------------------------------------------------- 3. registration

def registration_qa(res) -> pd.DataFrame:
    r = res.registration
    rows = [("gate", r.gate), ("method", r.method),
            ("edge RMSE, box/plate outlines (px)", None if r.edge_rmse is None else round(r.edge_rmse, 2)),
            ("edge coverage (share of outline with a matching edge)",
             None if r.edge_coverage is None else round(r.edge_coverage, 3)),
            ("edge RMSE, all parts (px; parallax included)",
             None if r.edge_rmse_all_parts is None else round(r.edge_rmse_all_parts, 2)),
            ("guided SIFT matches / agreeing with H", f"{r.n_matches} / {r.n_inliers}"),
            ("in-plane rotation (deg) / path", f"{r.rotation_deg} / {r.rotation_path}"),
            ("seconds", round(r.seconds, 1)), ("from cache", res.registration_cached)]
    return pd.DataFrame(rows, columns=["quantity", "value"]).astype({"value": str})


def registration_figure(res, max_width: int = 1600) -> np.ndarray:
    """CAD outlines of every verifiable part warped into the (analysed) photo by H, plus the
    guided-SIFT matches that agree with H (yellow dots)."""
    H = res.analysis_H if res.analysis_H is not None else res.registration.H
    out = registration_overlay(res.real_bgr, res.case.labels.shape, res.visibility.parts, H, thickness=4)
    pts = res.registration.inlier_pts_cad
    if pts is not None and len(pts):
        from vizexpert.registration.homography import warp_points
        for x, y in warp_points(H, np.asarray(pts, np.float64)):
            cv2.circle(out, (int(x), int(y)), 9, (0, 255, 255), -1, cv2.LINE_AA)
    out = downscale(out, max_width)
    r = res.registration
    put_label(out, f"registration {r.gate}: edge RMSE {r.edge_rmse:.1f} px, coverage {r.edge_coverage or 0:.2f}",
              (12, 34), 0.8)
    return out


# ---------------------------------------------------------------- 4. ROIs

def roi_figure(res, max_width: int = 1600) -> np.ndarray:
    """Expected region (outline) and padded search window (rectangle) of every verifiable part."""
    return downscale(draw_rois(res.real_bgr, res.rois, thickness=4, label_scale=1.6, include_large=True), max_width)


def not_visible_table(res) -> pd.DataFrame:
    rows = [{"stencil": p.stencil, "name": p.name, "largest_cc_px": p.largest_cc_px,
             "threshold_px": round(p.threshold_px, 1)} for p in res.visibility.parts if not p.visible]
    return pd.DataFrame(rows, columns=["stencil", "name", "largest_cc_px", "threshold_px"])


# ---------------------------------------------------------------- 5. presence

def presence_table(res, mode: str = "cad_only") -> pd.DataFrame:
    """Per-part presence signals and the Phase 3 decision.
    S0 emptiness (high = bare surface), S1 CAD edge match, S2 DINOv2 peer appearance,
    S4 change vs the reference photo (with-reference mode only)."""
    decs = res.presence.get(mode) or []
    rows = []
    for d in decs:
        s = d.signals

        def f(v, nd=3):
            return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), nd)
        rows.append({"stencil": d.stencil, "name": d.name, "presence": d.status,
                     "S0 emptiness": f(s.s0) if s is not None and s.s0_valid and not s.structural else None,
                     "hole": bool(s.hole) if s is not None and not s.structural else None,
                     "S1 edge match": f(s.s1) if s is not None and not s.structural else None,
                     "S2 peers": f(s.s2) if s is not None else None,
                     "S4 vs reference": f(s.s4) if s is not None else None,
                     "fused": f(d.fused), "reason": d.reason})
    return pd.DataFrame(rows)


def presence_figure(res, mode: str = "cad_only", max_width: int = 1600) -> np.ndarray:
    decs = [d for d in (res.presence.get(mode) or []) if d.status != "NOT_VISIBLE"]
    out = downscale(status_overlay(res.real_bgr, res.rois, decs), max_width)
    f = out.shape[1] / 1600
    put_label(out, f"presence (Phase 3), {mode.replace('_', '-')}", (12, int(34 * f)), 0.8 * f)
    legend(out, (12, int(80 * f)), 0.6 * f,
           items=[(k, k) for k in ("PRESENT", "MISSING", "ANOMALY", "UNCERTAIN")])
    return out


# ---------------------------------------------------------------- 6. location: heatmaps + shift arrows

def shift_arrows_figure(res, gain: float = 3.0, max_width: int = 1600) -> np.ndarray:
    """For every located part: expected outline (part colour), found outline (white) and an arrow
    from the expected to the found centre, lengthened `gain` times so small shifts are visible."""
    out = res.real_bgr.copy()
    by = {r.stencil: r for r in res.results("cad_only")}
    items = []
    for roi in res.rois:
        loc = res.locations.get(roi.stencil)
        r = by.get(roi.stencil)
        if loc is None or r is None or not roi.visible:
            continue
        col = part_color(roi.stencil)
        cv2.drawContours(out, roi.outline(), -1, col, 3, cv2.LINE_AA)
        cs = found_outline(roi, loc)
        if cs:
            cv2.drawContours(out, cs, -1, (255, 255, 255), 3, cv2.LINE_AA)
        c = np.array(roi.centroid)
        tip = c + gain * np.array([r.dx, r.dy])
        cv2.arrowedLine(out, tuple(int(v) for v in c), tuple(int(v) for v in tip), (0, 0, 0), 9, cv2.LINE_AA,
                        tipLength=0.25)
        cv2.arrowedLine(out, tuple(int(v) for v in c), tuple(int(v) for v in tip), (0, 255, 255), 5, cv2.LINE_AA,
                        tipLength=0.25)
        txt = f"{roi.stencil}: {r.shift_px:.0f}/{r.threshold_px:.0f} px" if r.shift_px is not None else \
            f"{roi.stencil}: n/a"
        items.append((roi, txt, STATUS_COLORS.get(r.status, (200, 200, 200))))
    place_labels(out, items, 1.4)
    out = downscale(out, max_width)
    f = out.shape[1] / 1600
    put_label(out, f"location (Phase 4): arrows = shift after parallax correction, x{gain:g}; "
                   f"label = shift / SHIFTED threshold", (12, int(34 * f)), 0.7 * f)
    return out


def search_heatmap(res, stencil: int, step: int = 2, size: int = 420) -> np.ndarray | None:
    """Edge-match cost of the part's outline (at the found scale and rotation) over every
    translation in its search window, on the photo crop. Dark/blue = good match. Cross =
    expected position, circle = found position. Same cost the locator minimises."""
    from vizexpert.geometry.locate import edge_mask, template
    from vizexpert.registration.oriented import OrientedEdges
    roi = next((r for r in res.rois if r.stencil == stencil), None)
    loc = res.locations.get(stencil)
    if roi is None or loc is None or res.ctx is None:
        return None
    ctx, lc, rc = res.ctx, res.cfg["locate"], res.cfg["registration"]
    x0, y0, x1, y1 = roi.roi
    crop, wl = ctx.gray[y0:y1, x0:x1], ctx.wlabels[y0:y1, x0:x1]
    from vizexpert.geometry.pipeline import rests_on_map
    kids = {c for c, p in rests_on_map(res.rois, ctx.parents).items() if p == stencil}
    side = max(roi.bbox[2], roi.bbox[3])
    margin = int(max(lc["own_margin_min_px"], lc["own_margin_frac"] * side))
    oe = OrientedEdges(crop, 1.0, rc["qa_orientation_bins"], rc["edge_blur_sigma"], rc["edge_hi_percentile"],
                       mask=edge_mask(roi, wl, ctx.parents, kids, margin))
    pts, nrm = template(roi, wl, (x0, y0), kids)
    if len(pts) < 30:
        return None
    c = np.array([roi.centroid[0] - x0, roi.centroid[1] - y0])
    t = np.deg2rad(loc.angle_deg or 0.0)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    p = c + loc.scale * (pts - c) @ R.T
    n = nrm @ R.T
    maps = oe.compatible_distance_maps()
    b = oe.bin_of(n)
    h, w = oe.shape
    bx, by, bw, bh = roi.bbox
    xs = np.arange(-(bx - x0), (x1 - (bx + bw)) + 1, step)
    ys = np.arange(-(by - y0), (y1 - (by + bh)) + 1, step)
    cost = np.empty((len(ys), len(xs)), np.float32)
    trunc = lc["truncate_px"]
    for iy, dy in enumerate(ys):
        X = np.round(p[None, :, 0] + xs[:, None]).astype(int)
        Y = np.round(p[None, :, 1] + dy).astype(int).repeat(len(xs), 0)
        ok = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
        d = np.full(X.shape, trunc, np.float32)
        for k in np.unique(b):
            idx = np.nonzero(b == k)[0]
            xi, yi = np.clip(X[:, idx], 0, w - 1), np.clip(Y[:, idx], 0, h - 1)
            d[:, idx] = np.where(ok[:, idx], np.minimum(maps[k][yi, xi], trunc), trunc)
        cost[iy] = d.mean(1)
    # cost at each translation, painted where the part's centre would be
    norm = (cost - cost.min()) / max(float(cost.max() - cost.min()), 1e-6)
    heat = cv2.applyColorMap((255 * norm).astype(np.uint8), cv2.COLORMAP_TURBO)
    base = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    big = cv2.resize(heat, (len(xs) * step, len(ys) * step), interpolation=cv2.INTER_NEAREST)
    ox, oy = int(c[0] + xs[0]), int(c[1] + ys[0])
    a0, b0 = max(0, ox), max(0, oy)
    a1, b1 = min(base.shape[1], ox + big.shape[1]), min(base.shape[0], oy + big.shape[0])
    if a1 > a0 and b1 > b0:
        region = base[b0:b1, a0:a1]
        base[b0:b1, a0:a1] = cv2.addWeighted(region, 0.45, big[b0 - oy:b1 - oy, a0 - ox:a1 - ox], 0.55, 0)
    ex, ey = int(c[0]), int(c[1])
    fx, fy = int(c[0] + loc.dx), int(c[1] + loc.dy)
    cv2.drawMarker(base, (ex, ey), (255, 255, 255), cv2.MARKER_CROSS, 26, 3)
    cv2.circle(base, (fx, fy), 12, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.polylines(base, [np.round(p + (loc.dx, loc.dy)).astype(np.int32).reshape(-1, 1, 2)], False,
                  (255, 255, 255), 1, cv2.LINE_AA)
    s = size / max(base.shape[:2])
    base = cv2.resize(base, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return titled(base, f"{stencil} {short_name(roi.name)}")


def heatmap_grid(res, stencils: list[int] | None = None, cols: int = 4) -> np.ndarray | None:
    ids = stencils or [r.stencil for r in res.results("cad_only") if r.front_face]
    tiles = [t for t in (search_heatmap(res, s) for s in ids) if t is not None]
    return grid(tiles, cols) if tiles else None


def location_table(res, mode: str | None = None) -> pd.DataFrame:
    rows = []
    for r in res.results(mode):
        rows.append({"stencil": r.stencil, "name": r.name, "status": r.status, "location": r.location_status,
                     "dx px": None if r.dx is None else round(r.dx, 1), "dy px": None if r.dy is None else round(r.dy, 1),
                     "shift px": None if r.shift_px is None else round(r.shift_px, 1),
                     "threshold px": None if r.threshold_px is None else round(r.threshold_px, 1),
                     "scale": None if r.scale is None else round(r.scale, 3),
                     "angle deg": r.angle_deg, "match conf": None if r.match_conf is None else round(r.match_conf, 2),
                     "reason": r.reason})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 7. report

def report_table(res) -> pd.DataFrame:
    """The rows of report.csv (same function the CLI writes with)."""
    from vizexpert.report.writer import build_report, csv_rows
    return pd.DataFrame(csv_rows(build_report(res)))


# ---------------------------------------------------------------- 8. evaluation summary

def evaluation_summary(seed: int = 2028) -> pd.DataFrame | None:
    """The held-out v1 / v2 / v3 comparison (outputs/eval/compare_seed<seed>.md), as a table."""
    f = ROOT / "outputs" / "eval" / f"compare_seed{seed}.md"
    if not f.exists():
        return None
    lines = [l for l in f.read_text(encoding="utf-8").splitlines() if l.startswith("|")]
    import re

    def cells(line):                 # a metric name may contain "|x|" (absolute value): protect it
        mark = chr(0x2016)
        line = re.sub(r"\|(\S[^|]*?\S)\|", lambda m: mark + m.group(1) + mark, line.strip()[1:-1])
        return [c.strip().replace("**", "").replace(mark, "|") for c in line.split("|")]
    head = cells(lines[0])
    rows = [cells(l) for l in lines[2:]]
    df = pd.DataFrame(rows, columns=head)
    return df.rename(columns={head[0]: "metric"})


def evaluation_figure(version: str = "v3", seed: int = 2028) -> np.ndarray | None:
    f = ROOT / "outputs" / "eval" / "synthetic" / f"{version}_seed{seed}" / "roc.png"
    if not f.exists():
        return None
    return cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- per-part zoom (app)

def zoom_box(roi, shape: tuple[int, int], context: float = 1.15) -> tuple[int, int, int, int]:
    """Square box (x0, y0, x1, y1) around a part's search window, clipped to the image."""
    x0, y0, x1, y1 = roi.roi
    side = int(max(x1 - x0, y1 - y0) * context)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    h, w = shape[:2]
    a, b = max(0, cx - side // 2), max(0, cy - side // 2)
    return a, b, min(w, a + side), min(h, b + side)


def annotated_part(res, stencil: int, mode: str | None = None) -> tuple[np.ndarray, str] | None:
    """(analysed photo with this part's expected region in its status colour, where it was found in
    white and its search window in grey; status)."""
    roi = next((r for r in res.rois if r.stencil == stencil), None)
    if roi is None or not roi.visible or not res.ok:
        return None
    r = next((x for x in res.results(mode) if x.stencil == stencil), None)
    status = r.status if r is not None else "NOT_VISIBLE"
    img = res.real_bgr.copy()
    x0, y0, x1, y1 = roi.roi
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (170, 170, 170), 2, cv2.LINE_AA)
    cv2.drawContours(img, roi.outline(), -1, STATUS_COLORS.get(status, (160, 160, 160)), 5, cv2.LINE_AA)
    loc = res.locations.get(stencil)
    if r is not None and r.shift_reliable and loc is not None:
        cs = found_outline(roi, loc)
        if cs:
            cv2.drawContours(img, cs, -1, (255, 255, 255), 3, cv2.LINE_AA)
    return img, status


def fit(img: np.ndarray, size: int) -> np.ndarray:
    s = size / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def cad_crop(res, stencil: int, size: int = 360, context: float = 1.6) -> np.ndarray | None:
    """The part in the CAD render (what it should look like), outlined in white."""
    p = next((q for q in res.visibility.parts if q.stencil == stencil), None)
    if p is None or p.bbox is None:
        return None
    x, y, w, h = p.bbox
    img = res.case.cad_bgr.copy()
    cnts, _ = cv2.findContours(p.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, [c + (x, y) for c in cnts], -1, (255, 255, 255), 2, cv2.LINE_AA)
    side = int(max(w, h) * context)
    cx, cy = x + w // 2, y + h // 2
    H, W = img.shape[:2]
    a, b = max(0, cx - side // 2), max(0, cy - side // 2)
    return fit(img[b:min(H, b + side), a:min(W, a + side)], size)


def part_zoom(res, stencil: int, mode: str | None = None, size: int = 480) -> np.ndarray | None:
    """The photo around one part: expected region outlined in its status colour, where it was
    found in white (when the location is reliable), the search window in grey."""
    ann = annotated_part(res, stencil, mode)
    if ann is None:
        return None
    img, status = ann
    roi = next(r for r in res.rois if r.stencil == stencil)
    a, b, c, d = zoom_box(roi, img.shape)
    return titled(fit(img[b:d, a:c], size), f"{stencil} {short_name(roi.name)}: {status}")
