"""Homography fitting, scaling, sanity checks and ECC refinement."""

from __future__ import annotations

import cv2
import numpy as np

from vizexpert.registration.preprocess import gradient_magnitude, resize


def normalize(H: np.ndarray) -> np.ndarray:
    return H / H[2, 2]


def fit_homography(pa: np.ndarray, pb: np.ndarray, thresh: float):
    """MAGSAC homography a->b. Returns (H, inlier bool mask) or (None, None)."""
    if len(pa) < 8:
        return None, None
    H, inl = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, thresh, maxIters=10000, confidence=0.999)
    if H is None:
        return None, None
    return normalize(H), inl.ravel().astype(bool)


def rescale_homography(H_work: np.ndarray, scale: float) -> np.ndarray:
    """Convert a homography estimated on images resized by `scale` to full resolution."""
    S = np.diag([scale, scale, 1.0])
    return normalize(np.linalg.inv(S) @ H_work @ S)


def warp_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)


def local_scale_rotation(H: np.ndarray, center: tuple[float, float]) -> tuple[float, float]:
    """Scale factor and rotation (deg) of H's local affine approximation at `center`."""
    c = np.array([center, (center[0] + 1, center[1]), (center[0], center[1] + 1)], np.float64)
    m = warp_points(H, c)
    J = np.column_stack([m[1] - m[0], m[2] - m[0]])
    scale = float(np.sqrt(abs(np.linalg.det(J))))
    rot = float(np.degrees(np.arctan2(J[1, 0], J[0, 0])))
    return scale, rot


def check_sanity(H: np.ndarray, quad: np.ndarray, image_diag: float, max_scale_change: float,
                 max_rotation_deg: float, max_shift_frac: float) -> tuple[bool, list[str], dict]:
    """Reject homographies implausible for near-identical viewpoints."""
    msgs: list[str] = []
    center = quad.mean(axis=0)
    scale, rot = local_scale_rotation(H, tuple(center))
    shift = float(np.linalg.norm(warp_points(H, center[None])[0] - center))
    wq = warp_points(H, quad).astype(np.float32)
    area_ratio = abs(cv2.contourArea(wq)) / max(abs(cv2.contourArea(quad.astype(np.float32))), 1e-6)
    convex = bool(cv2.isContourConvex(wq.reshape(-1, 1, 2)))
    if abs(scale - 1) > max_scale_change:
        msgs.append(f"local scale {scale:.3f} outside 1±{max_scale_change}")
    if abs(rot) > max_rotation_deg:
        msgs.append(f"rotation {rot:.1f}° exceeds {max_rotation_deg}°")
    if shift > max_shift_frac * image_diag:
        msgs.append(f"centre shift {shift:.0f}px exceeds {max_shift_frac:.0%} of diagonal")
    lo, hi = (1 - max_scale_change) ** 2, (1 + max_scale_change) ** 2
    if not lo <= area_ratio <= hi:
        msgs.append(f"assembly area ratio {area_ratio:.3f} outside [{lo:.2f}, {hi:.2f}]")
    if not convex:
        msgs.append("warped assembly quad is not convex")
    stats = {"scale": scale, "rotation_deg": rot, "centre_shift_px": shift, "area_ratio": area_ratio}
    return not msgs, msgs, stats


def ecc_refine(H: np.ndarray, cad_gray: np.ndarray, real_gray: np.ndarray, cad_mask: np.ndarray,
               scales: list[float], iterations: int, eps: float, blur_sigma: float) -> tuple[np.ndarray, float]:
    """Refine CAD->real H by ECC on gradient-magnitude images, coarse to fine.

    ECC finds W with template(x) ~ input(W x); template = real, input = CAD, so W = H^-1.
    The template mask is the CAD assembly mask warped into the real image, so the
    background clutter outside the assembly is ignored. Raises cv2.error on divergence.
    """
    W = normalize(np.linalg.inv(H))
    cc = float("nan")
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, iterations, eps)
    for s in scales:
        S = np.diag([s, s, 1.0])
        t = gradient_magnitude(resize(real_gray, s), blur_sigma)
        i = gradient_magnitude(resize(cad_gray, s), blur_sigma)
        Hs = S @ np.linalg.inv(W) @ np.linalg.inv(S)
        m = cv2.warpPerspective(resize(cad_mask, s, nearest=True), Hs, (t.shape[1], t.shape[0]),
                                flags=cv2.INTER_NEAREST)
        Ws = (S @ W @ np.linalg.inv(S)).astype(np.float32)
        cc, Ws = cv2.findTransformECC(t, i, Ws, cv2.MOTION_HOMOGRAPHY, criteria, m, 5)
        W = normalize(np.linalg.inv(S) @ Ws.astype(np.float64) @ S)
    return normalize(np.linalg.inv(W)), float(cc)
