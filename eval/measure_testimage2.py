"""Ground-truth measurement of what the TestImage2 edit did to the top-right stack (decision 1).

Real-to-real only (BG_00 vs TestImage2: same camera, same domain). Used ONLY to build
ground truth, never by the CAD-vs-real pipeline.

Method
1. Rigid fit: a disc of BG_00 around the stack is matched into TestImage2 over all
   rotations (coarse 2°, then 0.25°) and translations (± search px) with masked
   normalised cross-correlation. Result: a 2x3 rigid map T, its angle, its fixed point.
2. Part centres in BG_00: circle fitted to the strongest radial edge on rays from a
   start point (washer: outer rim; nut: hex head outline).
3. Displacement of a part = T(centre) - centre. A pure rotation about the part's own
   centre gives ~0, however large the angle.
"""

from __future__ import annotations

import cv2
import numpy as np


def rigid_fit(ref_gray: np.ndarray, test_gray: np.ndarray, center: tuple[float, float], radius: int = 140,
              search: int = 40, coarse_step: float = 2.0, fine_step: float = 0.25) -> dict:
    cx, cy = int(round(center[0])), int(round(center[1]))
    R = radius
    templ = ref_gray[cy - R:cy + R + 1, cx - R:cx + R + 1]
    mask = np.zeros_like(templ)
    cv2.circle(mask, (R, R), R - 4, 255, -1)
    S = test_gray[cy - R - search:cy + R + search + 1, cx - R - search:cx + R + search + 1]

    def scan(angles):
        best = None
        for a in angles:
            M = cv2.getRotationMatrix2D((R, R), float(a), 1.0)
            t = cv2.warpAffine(templ, M, templ.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            res = np.nan_to_num(cv2.matchTemplate(S, t, cv2.TM_CCOEFF_NORMED, mask=mask), nan=-1.0)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if best is None or mx > best[0]:
                best = (mx, float(a), loc, res)
        return best

    a0 = scan(np.arange(0, 360, coarse_step))[1]
    score, angle, (lx, ly), res = scan(np.arange(a0 - coarse_step, a0 + coarse_step + 1e-9, fine_step))

    def sub(l, m, r):
        den = l - 2 * m + r
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    ox = sub(res[ly, lx - 1], res[ly, lx], res[ly, lx + 1]) if 0 < lx < res.shape[1] - 1 else 0.0
    oy = sub(res[ly - 1, lx], res[ly, lx], res[ly + 1, lx]) if 0 < ly < res.shape[0] - 1 else 0.0
    t = np.array([lx + ox - search, ly + oy - search])            # translation of the disc centre
    # Full-image map: rotate about (cx, cy) by `angle` (OpenCV: counter-clockwise, y down), then translate.
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, 1.0)
    M[:, 2] += t
    A = M[:, :2]
    fixed = np.linalg.solve(np.eye(2) - A, M[:, 2]) if abs(np.linalg.det(np.eye(2) - A)) > 1e-6 else None
    angle_cw = (-angle) % 360
    return {"score": float(score), "angle_ccw_deg": float(angle % 360), "angle_cw_deg": float(angle_cw),
            "disc_centre_translation": t.tolist(), "M": M.tolist(),
            "fixed_point": None if fixed is None else fixed.tolist(), "at_search_edge":
                bool(lx in (0, res.shape[1] - 1) or ly in (0, res.shape[0] - 1))}


def fit_circle_radial(gray: np.ndarray, start: tuple[float, float], r_min: float, r_max: float,
                      n_rays: int = 180, blur: float = 2.0) -> dict:
    """Circle through the strongest radial edge on rays from `start` (robust Kasa fit)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), blur)
    th = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)[:, None]
    rs = np.arange(r_min, r_max, 0.5)[None, :]
    mx = (start[0] + rs * np.cos(th)).astype(np.float32)
    my = (start[1] + rs * np.sin(th)).astype(np.float32)
    prof = cv2.remap(g, mx, my, cv2.INTER_LINEAR)
    grad = np.abs(np.diff(prof, axis=1))
    idx = grad.argmax(axis=1)
    pts = np.stack([mx[np.arange(n_rays), idx], my[np.arange(n_rays), idx]], axis=1).astype(np.float64)

    def kasa(p):
        A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
        b = (p ** 2).sum(1)
        cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
        return cx, cy, np.sqrt(c + cx ** 2 + cy ** 2)

    keep = np.ones(len(pts), bool)
    for _ in range(3):
        cx, cy, r = kasa(pts[keep])
        resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        keep = resid <= max(2.5 * np.median(resid[keep]), 1.0)
    cx, cy, r = kasa(pts[keep])
    resid = np.abs(np.hypot(pts[keep, 0] - cx, pts[keep, 1] - cy) - r)
    return {"cx": float(cx), "cy": float(cy), "r": float(r), "rms_residual": float(np.sqrt(np.mean(resid ** 2))),
            "inlier_rays": int(keep.sum()), "rays": n_rays}


def displacement(M: list | np.ndarray, point: tuple[float, float]) -> tuple[float, float]:
    M = np.asarray(M)
    p = np.array([point[0], point[1], 1.0])
    q = M @ p
    return float(q[0] - point[0]), float(q[1] - point[1])
