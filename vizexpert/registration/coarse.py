"""Coarse silhouette initialisation: find the assembly in the photo when it is far from identity.

The CAD assembly's gradient-magnitude image (masked to its dilated silhouette) is matched
into the photo's gradient image over a rotation x scale grid at very low resolution with
masked normalised cross-correlation, then refined on a finer grid at a higher resolution.
The result is a similarity transform used to start ECC.
"""

from __future__ import annotations

import cv2
import numpy as np

from vizexpert.registration import preprocess as pp


def _transform_template(T: np.ndarray, M: np.ndarray, angle: float, scale: float):
    """Rotate/scale a template about its centre onto a canvas that fits it. Returns (T', M', A)
    where A (2x3) maps template coords to canvas coords."""
    h, w = T.shape
    A = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ A.T
    mn, mx = corners.min(0), corners.max(0)
    A[:, 2] -= mn
    size = (int(np.ceil(mx[0] - mn[0])), int(np.ceil(mx[1] - mn[1])))
    Tt = cv2.warpAffine(T, A, size, flags=cv2.INTER_LINEAR, borderValue=0)
    Mt = cv2.warpAffine(M, A, size, flags=cv2.INTER_NEAREST, borderValue=0)
    return Tt, Mt, A


def _search(cad_g, real_g, cad_mask, s, angles, scales, blur, top_k: int = 1):
    """Best (score, H, angle, scale) per pose over the grid, best first, `top_k` of them."""
    c, r = pp.resize(cad_g, s), pp.resize(real_g, s)
    m = pp.resize(cad_mask, s, nearest=True)
    gc = pp.gradient_magnitude(c, blur)
    gr = pp.gradient_magnitude(r, blur)
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    T, M = gc[y0:y1, x0:x1], m[y0:y1, x0:x1]
    found = []
    for sc in scales:
        for a in angles:
            Tt, Mt, A = _transform_template(T, M, float(a), float(sc))
            if Tt.shape[0] >= gr.shape[0] or Tt.shape[1] >= gr.shape[1]:
                continue
            res = cv2.matchTemplate(gr, Tt, cv2.TM_CCOEFF_NORMED, mask=Mt)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, mx, _, loc = cv2.minMaxLoc(res)
            found.append((mx, float(a), float(sc), loc, A))
    found.sort(key=lambda t: -t[0])
    out = []
    Tq = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    S = np.diag([s, s, 1.0])
    for score, a, sc, (lx, ly), A in found[:top_k]:
        # CAD coarse p -> template q = p - (x0, y0) -> canvas A q -> photo coarse: + (lx, ly)
        L = np.array([[1, 0, lx], [0, 1, ly], [0, 0, 1]], float)
        H = np.linalg.inv(S) @ L @ np.vstack([A, [0, 0, 1]]) @ Tq @ S
        out.append((H / H[2, 2], float(score), a, sc))
    return out


def coarse_candidates(cad_gray: np.ndarray, real_gray: np.ndarray, cad_mask: np.ndarray, cfg: dict) -> list[dict]:
    """The `coarse_top_k` best distinct poses (angle, scale), each refined at higher resolution.

    The low-resolution correlation peak is weak (scores ~0.2-0.4) and is not always at the
    right pose, so several are kept and the caller picks among them after edge-ICP.
    """
    a0, a1, ast = cfg["coarse_angles_deg"]
    s0, s1, sst = cfg["coarse_scales"]
    angles = np.arange(a0, a1 + 1e-9, ast)
    scales = np.arange(s0, s1 + 1e-9, sst)
    ranked = _search(cad_gray, real_gray, cad_mask, cfg["coarse_scale"], angles, scales, 1.0, top_k=len(angles) * len(scales))
    k = int(cfg.get("coarse_top_k", 1))
    seeds = []
    for _, _, a, sc in ranked:
        if not any(abs(a - a2) <= ast + 1e-9 and abs(sc - s2) <= sst + 1e-9 for a2, s2 in seeds):
            seeds.append((a, sc))       # skip grid neighbours of an already kept pose
        if len(seeds) >= k:
            break
    out = []
    for a, sc in seeds:     # refine each seed on a finer grid at a higher resolution
        fa = np.arange(a - ast / 2, a + ast / 2 + 1e-9, ast / 4)
        fs = np.arange(sc - sst / 2, sc + sst / 2 + 1e-9, sst / 4)
        H, score, ra, rs = _search(cad_gray, real_gray, cad_mask, cfg["coarse_refine_scale"], fa, fs, 1.0)[0]
        out.append({"H": H, "score": score, "angle_deg": ra, "scale": rs})
    return out


def coarse_similarity(cad_gray: np.ndarray, real_gray: np.ndarray, cad_mask: np.ndarray, cfg: dict) -> dict:
    """Single best coarse pose."""
    return coarse_candidates(cad_gray, real_gray, cad_mask, {**cfg, "coarse_top_k": 1})[0]
