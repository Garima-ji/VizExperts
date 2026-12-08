"""Phase 4: residual parallax correction, px -> mm, and the location / size status.

Parallax: registration aligns the box, but hardware on the front face sits closer to the
camera, so its CAD position is off by a smooth field (on case 1 mostly an expansion about
the image centre, ~15 px at the edges). The field is fitted ONLY on front-face hardware
listed in the case config (never the box), with a robust similarity transform
(Huber-weighted IRLS, then a refit without parts > outlier_k * huber_px off; a translation median when fewer than `min_parts_similarity` parts).
Like peer-S2, this assumes most front-face parts are in place: a part that really moved is
an outlier in the fit and keeps its residual; if most parts moved together, the shift is
absorbed (out of scope for the prototype, see README).

Parts not on the front face are measured but not corrected, and their location is not
judged (their plane is not the registered plane nor the front face: side views of bolts
and nuts, where an in-plane shift is ill-defined): location_status NOT_ASSESSED.

Three statuses per part:
  presence         Phase 3: PRESENT / MISSING / ANOMALY / UNCERTAIN
  location_status  NOT_ASSESSED (not on the front face) or, for located front-face parts:
                     match_conf < conf_min or scale at the search limit -> UNCERTAIN (shift unreliable)
                     |scale - 1| > size_tolerance[symmetry]            -> WRONG_SIZE
                     shift > max(k_reg * reg_rmse, k_size * d_eq)      -> SHIFTED
                     otherwise                                         -> OK
                   None when the part was not located (MISSING, not visible)
  status (final)   presence unless it is PRESENT; then OK / SHIFTED / WRONG_SIZE / UNCERTAIN from
                   the location, or PRESENT when the location was not assessed (never OK unchecked)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vizexpert.geometry.locate import PartLocation
from vizexpert.parts.roi import PartROI

OK, SHIFTED, WRONG_SIZE, UNCERTAIN = "OK", "SHIFTED", "WRONG_SIZE", "UNCERTAIN"
NOT_ASSESSED, PRESENT = "NOT_ASSESSED", "PRESENT"


@dataclass
class ParallaxModel:
    kind: str                  # "similarity" | "translation" | "none"
    params: np.ndarray         # similarity: (a, b, tx, ty) with d = [[a,-b],[b,a]] @ (x,y) + t
    n_parts: int
    used: list[int]

    def predict(self, x: float, y: float) -> tuple[float, float]:
        a, b, tx, ty = self.params
        return float(a * x - b * y + tx), float(b * x + a * y + ty)


def fit_parallax(locs: dict[int, PartLocation], front: list[int], cfg: dict) -> ParallaxModel:
    use = [k for k in front if k in locs]
    if not use:
        return ParallaxModel("none", np.zeros(4), 0, [])
    P = np.array([locs[k].expected_center for k in use], float)
    D = np.array([(locs[k].dx, locs[k].dy) for k in use], float)
    if len(use) < cfg["min_parts_similarity"]:
        t = np.median(D, 0)
        return ParallaxModel("translation", np.array([0, 0, t[0], t[1]]), len(use), use)
    # coordinates centred / scaled for conditioning
    c = P.mean(0)
    Q = P - c
    M = np.zeros((2 * len(use), 4))
    M[0::2] = np.stack([Q[:, 0], -Q[:, 1], np.ones(len(use)), np.zeros(len(use))], 1)
    M[1::2] = np.stack([Q[:, 1], Q[:, 0], np.zeros(len(use)), np.ones(len(use))], 1)
    v = D.reshape(-1)
    w = np.ones(len(use))
    k = cfg["huber_px"]
    for _ in range(20):
        W = np.repeat(np.sqrt(w), 2)
        p, *_ = np.linalg.lstsq(M * W[:, None], v * W, rcond=None)
        r = np.hypot(*(v - M @ p).reshape(-1, 2).T)
        w = np.where(r <= k, 1.0, k / np.maximum(r, 1e-9))
    # final refit without clear outliers (a part that really moved must not bend the field)
    inl = r <= cfg["outlier_k"] * k
    if inl.sum() >= cfg["min_parts_similarity"]:
        W = np.repeat(inl.astype(float), 2)
        p, *_ = np.linalg.lstsq(M * W[:, None], v * W, rcond=None)
    a, b, tx, ty = p
    # back to absolute coordinates: d = A (x - c) + t = A x + (t - A c)
    tx, ty = tx - (a * c[0] - b * c[1]), ty - (b * c[0] + a * c[1])
    return ParallaxModel("similarity", np.array([a, b, tx, ty]), len(use), use)


def across_flats_px(roi: PartROI) -> float:
    """Short side of the minimum-area rectangle of the part's (convex) CAD footprint."""
    pts = cv2.findNonZero(roi.mask.astype(np.uint8))
    if pts is None:
        return float("nan")
    (_, _), (w, h), _ = cv2.minAreaRect(cv2.convexHull(pts))
    return float(min(w, h))


def mm_per_px(rois: dict[int, PartROI], locs: dict[int, PartLocation], ref_stencils: list[int],
              across_flats_mm: float) -> tuple[float | None, dict[int, float]]:
    """mm per photo px from the across-flats of the reference hex parts that were located."""
    meas = {k: across_flats_px(rois[k]) * locs[k].scale for k in ref_stencils if k in locs}
    meas = {k: v for k, v in meas.items() if np.isfinite(v) and v > 0}
    if not meas:
        return None, {}
    return float(across_flats_mm / np.median(list(meas.values()))), meas


def d_eq(roi: PartROI) -> float:
    return float(2.0 * np.sqrt(roi.area / np.pi))


@dataclass
class LocationResult:
    stencil: int
    name: str
    phase3: str                      # presence status
    status: str                      # final status
    reason: str
    front_face: bool
    location_status: str | None = None
    location_reason: str = ""
    shift_reliable: bool = False
    symmetry: str = ""
    dx: float | None = None          # after parallax correction (front-face parts), else raw
    dy: float | None = None
    raw_dx: float | None = None
    raw_dy: float | None = None
    shift_px: float | None = None
    shift_mm: float | None = None
    threshold_px: float | None = None
    scale: float | None = None
    size_tolerance: float | None = None
    angle_deg: float | None = None
    match_conf: float | None = None
    d_eq_px: float | None = None


    @property
    def label(self) -> str:
        """Overlay / report label: final status plus the location caveat."""
        extra = {NOT_ASSESSED: " (location not checked)"}.get(self.location_status, "")
        if self.location_status == UNCERTAIN and self.phase3 == PRESENT:
            extra = " (location)"
        return f"{self.stencil} {self.status}{extra}"


def size_tolerance(cfg: dict, symmetry: str) -> float:
    t = cfg["size_tolerance"]
    return float(t.get(symmetry, t["default"]) if isinstance(t, dict) else t)


def judge(roi: PartROI, phase3: str, loc: PartLocation | None, front: bool, model: ParallaxModel,
          rmse: float, mmpp: float | None, cfg: dict, structural: bool = False) -> LocationResult:
    res = LocationResult(roi.stencil, roi.name, phase3, phase3, f"presence: {phase3}", front,
                         symmetry=roi.symmetry, d_eq_px=d_eq(roi))
    if structural:
        if phase3 == "PRESENT":
            res.status = res.location_status = OK
            res.reason = res.location_reason = "structural part (box / plate): its position is the registration"
        return res
    if loc is None:
        if phase3 == "PRESENT":
            res.location_status, res.location_reason = UNCERTAIN, "could not build an outline template"
            res.status, res.reason = UNCERTAIN, res.location_reason
        return res
    cx, cy = loc.expected_center
    px, py = model.predict(cx, cy) if front else (0.0, 0.0)
    res.raw_dx, res.raw_dy = loc.dx, loc.dy
    res.dx, res.dy = loc.dx - px, loc.dy - py
    res.shift_px = float(np.hypot(res.dx, res.dy))
    res.shift_mm = res.shift_px * mmpp if mmpp else None
    res.threshold_px = float(max(cfg["shift_k_reg"] * rmse, cfg["shift_k_size"] * res.d_eq_px))
    res.scale, res.angle_deg, res.match_conf = loc.scale, loc.angle_deg, loc.match_conf
    tol = res.size_tolerance = size_tolerance(cfg, roi.symmetry)
    if not front:
        res.location_status = NOT_ASSESSED
        res.location_reason = "location not checked (not on the front-face plane)"
    elif loc.match_conf < cfg["conf_min"]:
        res.location_status = UNCERTAIN
        res.location_reason = f"weak outline match (conf {loc.match_conf:.2f} < {cfg['conf_min']}): shift unreliable"
    elif loc.scale_at_limit:
        res.location_status = UNCERTAIN
        res.location_reason = f"size outside the search range (scale {loc.scale:.2f}): shift unreliable"
    else:
        res.shift_reliable = True
        if abs(loc.scale - 1) > tol:
            res.location_status, res.location_reason = WRONG_SIZE, f"scale {loc.scale:.3f} (tolerance +-{tol:.0%})"
        elif res.shift_px > res.threshold_px:
            res.location_status = SHIFTED
            res.location_reason = f"shift {res.shift_px:.1f} px > {res.threshold_px:.1f} px"
        else:
            res.location_status = OK
            res.location_reason = (f"shift {res.shift_px:.1f} px <= {res.threshold_px:.1f} px, "
                                   f"scale {loc.scale:.3f}")
    if phase3 == "PRESENT":
        res.status = PRESENT if res.location_status == NOT_ASSESSED else res.location_status
        res.reason = res.location_reason
    elif cfg.get("precedence", "v1") == "v2" and res.shift_reliable and res.location_status in (SHIFTED, WRONG_SIZE):
        # v2: MISSING > SHIFTED / WRONG_SIZE (confident location) > ANOMALY > UNCERTAIN. A part that
        # moved also looks "changed" (S4) or off its CAD outline; a confident location explains that.
        res.status = res.location_status
        res.reason = f"{res.location_reason} (presence check alone: {phase3})"
    return res
