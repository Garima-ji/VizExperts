"""Phase 4: where exactly is each part, how big, at what angle?

For each part, the CAD outline (warped into the photo) is matched to the photo's
orientation-binned edges inside the part's OWN padded ROI:

* template = all the part's outline points, minus the stretch it shares with parts resting
  on it (a washer is located by its own rim, not by its nut's outline);
* photo edges inside other parts' expected regions are masked out (so a nut can't lock onto
  its washer's rim or onto a look-alike neighbour), except within `own_margin` of the part;
* coarse: translation over the whole ROI (the part's bbox must stay inside it), plus a
  rotation sweep over the symmetry period for hex parts;
* fine: coordinate descent over scale (0.80-1.25), rotation (hex: within +-30 deg) and
  translation, then a sub-pixel parabola on the translation score.

Scale and rotation are about the part's expected centroid. Everything is in full-resolution
photo pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vizexpert.geometry.search import oriented_translation_search
from vizexpert.parts.roi import PartROI
from vizexpert.registration.oriented import OrientedEdges

PERIOD = {"hex": 60.0, "circular": None, "none": 360.0}


@dataclass
class PartLocation:
    stencil: int
    dx: float                      # found - expected centroid (photo px), before parallax correction
    dy: float
    scale: float                   # found size / expected size
    angle_deg: float | None        # rotation vs CAD, wrapped to the symmetry period (None: circular)
    match_conf: float              # share of template points with a compatible photo edge within 3 px
    match_conf_zero: float         # same, at the expected pose
    score: float                   # mean truncated edge distance at the chosen pose (px, lower = better)
    alt_score: float               # same for the other hypothesis (near vs far)
    scale_at_limit: bool           # scale hit the end of the search range: size not established
    n_points: int
    at_roi_edge: bool              # optimum touches the ROI limit (part may lie outside)
    expected_center: tuple[float, float]
    found_center: tuple[float, float]


def _rot(theta_deg: float) -> np.ndarray:
    t = np.deg2rad(theta_deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def template(roi: PartROI, wl_crop: np.ndarray, origin: tuple[int, int], children: set[int],
             max_points: int = 900) -> tuple[np.ndarray, np.ndarray]:
    """Outline points (crop coords) + unit normals; points touching a child part are dropped."""
    x, y, _, _ = roi.bbox
    m = roi.mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pts = np.vstack([c.reshape(-1, 2) for c in cnts]).astype(np.float64)
    pad = 6
    f = cv2.GaussianBlur(cv2.copyMakeBorder(m.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, 0),
                         (0, 0), 2.0)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    xi, yi = pts[:, 0].astype(int) + pad, pts[:, 1].astype(int) + pad
    n = np.stack([gx[yi, xi], gy[yi, xi]], 1).astype(np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    pc = pts + (x - origin[0], y - origin[1])
    if children:
        near_child = cv2.dilate(np.isin(wl_crop, list(children)).astype(np.uint8), np.ones((7, 7), np.uint8))
        h, w = wl_crop.shape
        xi2 = np.clip(np.round(pc[:, 0]).astype(int), 0, w - 1)
        yi2 = np.clip(np.round(pc[:, 1]).astype(int), 0, h - 1)
        keep = near_child[yi2, xi2] == 0
        if keep.sum() >= 30:
            pc, n = pc[keep], n[keep]
    if len(pc) > max_points:
        sel = np.linspace(0, len(pc) - 1, max_points).astype(int)
        pc, n = pc[sel], n[sel]
    return pc, n


def edge_mask(roi: PartROI, wl_crop: np.ndarray, parents: set[int], children: set[int], own_margin: int) -> np.ndarray:
    """Photo edges allowed for this part: everything except other parts' regions, but always
    keep a band of `own_margin` px around the part itself (and its children)."""
    own = (wl_crop == roi.stencil) | np.isin(wl_crop, list(children))
    neigh = (wl_crop > 0) & ~own & ~np.isin(wl_crop, list(parents))
    neigh = cv2.dilate(neigh.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    near_own = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 3) <= own_margin
    return (~neigh | near_own).astype(np.uint8) * 255


def locate_part(roi: PartROI, gray: np.ndarray, wlabels: np.ndarray, parents: set[int], children: set[int],
                cfg: dict, reg_cfg: dict, prior: tuple[float, float] = (0.0, 0.0),
                cache: dict | None = None) -> PartLocation | None:
    """`prior`: expected offset of the part (e.g. the front-face parallax prediction); the "near"
    hypothesis is searched around it. `cache` keeps the ROI-wide ("far") search between calls."""
    x0, y0, x1, y1 = roi.roi
    crop = gray[y0:y1, x0:x1]
    wl = wlabels[y0:y1, x0:x1]
    side = max(roi.bbox[2], roi.bbox[3])
    margin = int(max(cfg["own_margin_min_px"], cfg["own_margin_frac"] * side))
    oe = OrientedEdges(crop, 1.0, reg_cfg["qa_orientation_bins"], reg_cfg["edge_blur_sigma"],
                       reg_cfg["edge_hi_percentile"], mask=edge_mask(roi, wl, parents, children, margin))
    pts, nrm = template(roi, wl, (x0, y0), children)
    if len(pts) < 30:
        return None
    c = np.array([roi.centroid[0] - x0, roi.centroid[1] - y0])
    bx, by, bw, bh = roi.bbox
    # translations that keep the (scaled) part bbox inside the ROI crop
    lo_x, hi_x = -(bx - x0), (x1 - (bx + bw))
    lo_y, hi_y = -(by - y0), (y1 - (by + bh))

    def allowed(dxs, dys):
        return (dxs >= lo_x) & (dxs <= hi_x) & (dys >= lo_y) & (dys <= hi_y)

    period = PERIOD.get(roi.symmetry, 360.0)
    rot_range = cfg["hex_rot_half_range_deg"] if period == 60.0 else (0.0 if period is None else cfg["rot_half_range_deg"])

    def pose(s, th):
        R = _rot(th)
        return c + s * (pts - c) @ R.T, nrm @ R.T

    sub = np.linspace(0, len(pts) - 1, min(len(pts), cfg["coarse_points"])).astype(int)

    def search(s, th, radius, step, cx=0, cy=0):
        cx, cy = int(round(cx)), int(round(cy))
        p, n = pose(s, th)
        if radius > 3:                       # coarse grids score a subsample of the outline
            p, n = p[sub], n[sub]
        p = p + (cx, cy)
        r = oriented_translation_search(p, n, oe, radius, step, truncate=cfg["truncate_px"],
                                        allowed=lambda a, b: allowed(a + cx, b + cy))
        return r["score"], cx + r["dx"], cy + r["dy"], r

    scales = np.arange(cfg["scale_range"][0], cfg["scale_range"][1] + 1e-9, cfg["scale_step"])

    def refine(start_radius, cx=0.0, cy=0.0):
        """Coarse translation(+rotation) over `start_radius` around (cx, cy), then coordinate
        descent over scale, rotation and translation."""
        if period == 60.0 and cfg.get("hex_coarse_rot_step_deg"):
            # v2: the whole 60 deg period (-30 and +30 are the same pose) at a finer step
            angles = np.arange(-30.0, 30.0 - 1e-9, cfg["hex_coarse_rot_step_deg"])
        else:
            angles = np.arange(-rot_range, rot_range + 1e-9, cfg["coarse_rot_step_deg"]) if rot_range > 0 else [0.0]
        step = cfg["coarse_step_px"] if start_radius > 3 * cfg["coarse_step_px"] else 1
        sc, dx, dy, _, th = min((search(1.0, t, start_radius, step, cx, cy) + (t,) for t in angles),
                                key=lambda t: t[0])
        s = 1.0
        for _ in range(cfg["refine_iters"]):
            sc, dx, dy, _, s = min((search(sv, th, 3, 1, dx, dy) + (sv,) for sv in scales), key=lambda t: t[0])
            if rot_range > 0:
                rots = np.arange(th - cfg["fine_rot_half_range_deg"], th + cfg["fine_rot_half_range_deg"] + 1e-9,
                                 cfg["fine_rot_step_deg"])
                sc, dx, dy, _, th = min((search(s, tv, 3, 1, dx, dy) + (tv,) for tv in rots), key=lambda t: t[0])
        sc, dx, dy, r = search(s, th, 3, 1, dx, dy)
        return sc, dx, dy, s, th, r

    # two hypotheses: the best pose anywhere in the ROI, and the best pose near the expected
    # position. The far one wins only when it is clearly better (by `shift_evidence_px` in mean
    # truncated edge distance): look-alike structure (a plate edge next to a side-view bolt, the
    # chamfer circle inside a bolt head) must not create a shift on its own.
    radius = int(max(abs(lo_x), hi_x, abs(lo_y), hi_y))
    near_r = int(max(cfg["near_radius_min_px"], cfg["near_radius_frac"] * side))
    if cache is not None and roi.stencil in cache:
        far = cache[roi.stencil]
    else:
        far = refine(radius)
        if cache is not None:
            cache[roi.stencil] = far
    px, py = prior
    near = refine(near_r, px, py) if max(abs(far[1] - px), abs(far[2] - py)) > near_r else far
    use_far = far[0] < near[0] - cfg["shift_evidence_px"]
    sc, dx, dy, s, th, r = far if use_far else near
    alt = near if use_far else far
    # sub-pixel: parabola through the scores at +-1 px in x and y
    p, n = pose(s, th)

    def score_at(ddx, ddy):
        return oriented_translation_search(p + (ddx, ddy), n, oe, 0, 1, truncate=cfg["truncate_px"])["score"]

    s0 = score_at(dx, dy)

    def vertex(m1, z, p1):
        den = m1 - 2 * z + p1
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))

    fx = dx + vertex(score_at(dx - 1, dy), s0, score_at(dx + 1, dy))
    fy = dy + vertex(score_at(dx, dy - 1), s0, score_at(dx, dy + 1))
    zero = oriented_translation_search(pts, nrm, oe, 0, 1, truncate=cfg["truncate_px"])
    at_edge = dx in (lo_x, hi_x) or dy in (lo_y, hi_y)
    ang = None if period is None else float(((th + period / 2) % period) - period / 2)
    exp_c = (float(roi.centroid[0]), float(roi.centroid[1]))
    return PartLocation(roi.stencil, float(fx), float(fy), float(s), ang, float(r["support"]),
                        float(zero["support_at_zero"]), float(sc), float(alt[0]),
                        bool(s <= scales[0] + 1e-9 or s >= scales[-1] - 1e-9), len(pts), bool(at_edge), exp_c,
                        (exp_c[0] + float(fx), exp_c[1] + float(fy)))
