"""In-plane rotation support: photos of the same face taken with the camera rotated (any angle).

The frozen registration (register.py) searches only +-8 deg around upright. This module wraps it:

1. Rotation hypotheses: the photo is turned by 0 / 90 / 180 / 270 deg (np.rot90, exact) and the
   existing low-resolution silhouette search runs over +-45 deg around each, so every angle is
   covered. Each hypothesis's pose is scored by an orientation-aware edge score: the share of ALL
   CAD outlines (box outline + interior structure: slots, hardware layout) that has a photo edge
   of matching orientation nearby. Interior structure is what tells 0 from 180 deg on a
   near-symmetric box.
2. Ambiguity: if the best two distinct hypotheses (> 20 deg apart) score within
   `rotation_ambiguity_margin` (relative), the photo is REGISTRATION_FAILED; no guess.
3. Upright: the photo is brought upright by the hypothesis's rotation and the frozen registration
   runs unchanged on it:
     |rotation| <= rotation_identity_deg   -> the photo as is (bit-identical to before)
     within that of a multiple of 90 deg   -> np.rot90 (exact pixels, no resampling)
     otherwise                             -> rotated (bilinear) onto a CAD-sized canvas
   The final H maps CAD -> the ORIGINAL photo: H = G^-1 @ H_upright, where G maps original photo
   coordinates to upright ones. G is kept in rotation_info.
4. Analysis frame: the frozen detector was built and evaluated on upright photos, and its
   appearance signals (DINOv2 crops, axis-aligned windows) are not rotation-invariant. So the
   pipeline analyses `upright_view()`: the photo turned upright with G (the same exact
   rot90 / warp) and H_upright = G @ H. Part positions and angles are then relative to the
   registered frame (global rotation subtracted); the global rotation is reported separately.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from vizexpert.registration import homography as hg
from vizexpert.registration import preprocess as pp
from vizexpert.registration.coarse import _search
from vizexpert.registration.oriented import OrientedEdges, boundary_normals, oriented_qa
from vizexpert.registration.quality import label_boundary_points
from vizexpert.registration.register import GATE_FAIL, RegistrationResult, register


def rot90_matrix(k: int, w: int, h: int) -> np.ndarray:
    """3x3 matrix mapping pixel (x, y) of a w x h image to its position in np.rot90(img, k)."""
    M = np.eye(3)
    for _ in range(k % 4):
        # np.rot90 (counter-clockwise): x' = y, y' = (w - 1) - x; then the width becomes h
        M = np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1.0]]) @ M
        w, h = h, w
    return M


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def rotation_of(H: np.ndarray, center) -> float:
    """In-plane rotation (deg, counter-clockwise in the image as displayed) of H at a CAD point."""
    p = hg.warp_points(H, np.array([[center[0], center[1]], [center[0] + 50.0, center[1]]]))
    d = p[1] - p[0]
    return float(np.degrees(np.arctan2(-d[1], d[0])))


def rotation_hypotheses(cad_g: np.ndarray, real_g: np.ndarray, cad_mask: np.ndarray, labels: np.ndarray,
                        cfg: dict) -> list[dict]:
    """One pose per 90-degree sector, best first: {"k", "angle_deg", "H" (CAD -> original photo),
    "score", "coverage"}."""
    h, w = real_g.shape
    half, step = float(cfg.get("rotation_half_range_deg", 45)), float(cfg.get("rotation_step_deg", 3))
    angles = np.arange(-half, half + 1e-9, step)
    s0, s1, sst = cfg["coarse_scales"]
    scales = np.arange(s0, s1 + 1e-9, sst)
    labs = {int(v) for v in np.unique(labels) if v > 0}
    pts = label_boundary_points(labels, int(cfg.get("rotation_score_step", 6)))
    nrm = boundary_normals(labels, pts, labs)
    oe = OrientedEdges(real_g, cfg["qa_oriented_scale"], cfg["qa_orientation_bins"], cfg["edge_blur_sigma"],
                       cfg["edge_hi_percentile"])
    cap = float(cfg.get("rotation_score_cap_px", 12.0))
    ys, xs = np.nonzero(labels)
    center = (float(xs.mean()), float(ys.mean()))
    out = []
    for k in range(4):
        rk = np.ascontiguousarray(np.rot90(real_g, k))
        found = _search(cad_g, rk, cad_mask, cfg["coarse_scale"], angles, scales, 1.0, top_k=1)
        if not found:
            continue
        _, _, a, sc = found[0]
        fa = np.arange(a - step / 2, a + step / 2 + 1e-9, step / 4)
        fs = np.arange(sc - sst / 2, sc + sst / 2 + 1e-9, sst / 4)
        ref = _search(cad_g, rk, cad_mask, cfg["coarse_refine_scale"], fa, fs, 1.0)
        if not ref:
            continue
        Hk = ref[0][0]
        H = np.linalg.inv(rot90_matrix(k, w, h)) @ Hk
        H = H / H[2, 2]
        qa = oriented_qa(H, pts, nrm, oe, cap, 90)
        out.append({"k": k, "angle_deg": round(rotation_of(H, center), 2), "H": H, "score": float(qa.coverage),
                    "ncc": float(ref[0][1])})
    out.sort(key=lambda c: -c["score"])
    return out


def register_any_rotation(cad_bgr: np.ndarray, labels: np.ndarray, real_bgr: np.ndarray, cfg: dict
                          ) -> RegistrationResult:
    t0 = time.perf_counter()
    cad_g = pp.clahe(pp.to_gray(cad_bgr), cfg["clahe_clip"], cfg["clahe_tile"])
    real_g = pp.clahe(pp.to_gray(real_bgr), cfg["clahe_clip"], cfg["clahe_tile"])
    asm = (labels > 0).astype(np.uint8) * 255
    kd = int(cfg["cad_mask_dilate_px"])
    cad_mask = cv2.dilate(asm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kd + 1, 2 * kd + 1)))
    hyps = rotation_hypotheses(cad_g, real_g, cad_mask, labels, cfg)
    info = {"hypotheses": [{k: v for k, v in c.items() if k != "H"} for c in hyps]}
    if not hyps:
        return _failed(cfg, info, "rotation search found no pose", t0)
    best = hyps[0]
    rival = next((c for c in hyps[1:] if abs(_wrap(c["angle_deg"] - best["angle_deg"])) > 20.0), None)
    margin = float(cfg.get("rotation_ambiguity_margin", 0.15))
    if rival is not None and rival["score"] >= (1.0 - margin) * best["score"]:
        return _failed(cfg, info, f"ambiguous rotation: {best['angle_deg']:.0f} deg (score {best['score']:.3f}) vs "
                                  f"{rival['angle_deg']:.0f} deg ({rival['score']:.3f}) within {margin:.0%}", t0)
    theta = best["angle_deg"]
    tol = float(cfg.get("rotation_identity_deg", 8.0))
    h, w = real_bgr.shape[:2]
    k90 = int(round(theta / 90.0)) % 4
    resid = _wrap(theta - 90.0 * k90)
    if abs(_wrap(theta)) <= tol:
        path, G, upright = "identity", np.eye(3), real_bgr
    elif abs(resid) <= tol:
        # the photo shows the CAD turned by k90 x 90 deg counter-clockwise: undo with np.rot90(-k90)
        kk = (-k90) % 4
        path, G = f"rot90x{kk}", rot90_matrix(kk, w, h)
        upright = np.ascontiguousarray(np.rot90(real_bgr, kk))
    else:
        # rotate by -theta about the assembly's centre and put that centre where the CAD has it,
        # on a CAD-sized canvas (the frozen registration expects a near-identity view)
        ys, xs = np.nonzero(labels)
        c_cad = np.array([xs.mean(), ys.mean()])
        c_ph = hg.warp_points(best["H"], c_cad[None])[0]
        A = cv2.getRotationMatrix2D((float(c_ph[0]), float(c_ph[1])), -theta, 1.0)
        A[:, 2] += c_cad - c_ph
        G = np.vstack([A, [0, 0, 1.0]])
        ch, cw = labels.shape[:2]
        upright = cv2.warpAffine(real_bgr, A, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        path = "warp"
    res = register(cad_bgr, labels, upright, cfg)
    if path != "identity":
        Gi = np.linalg.inv(G)
        res.H = hg.normalize(Gi @ res.H)
        for c in res.candidates or []:
            if c.H is not None:
                c.H = hg.normalize(Gi @ c.H)
        if res.inlier_pts_real is not None and len(res.inlier_pts_real):
            res.inlier_pts_real = hg.warp_points(Gi, res.inlier_pts_real)
        res.messages.append(f"photo rotated {theta:.1f} deg in-plane: registered upright ({path}), H maps CAD to "
                            f"the original photo")
    ys, xs = np.nonzero(labels)
    res.rotation_deg = round(rotation_of(res.H, (float(xs.mean()), float(ys.mean()))), 2) if res.gate != GATE_FAIL \
        else round(theta, 2)
    res.rotation_path = path
    up_h, up_w = upright.shape[:2]
    res.rotation_info = {**info, "chosen_deg": round(theta, 2), "rival_ratio":
                         round(rival["score"] / best["score"], 3) if rival and best["score"] > 0 else None,
                         "G": np.asarray(G, float).tolist(), "upright_size": [int(up_w), int(up_h)]}
    res.seconds = time.perf_counter() - t0
    return res


def upright_view(real_bgr: np.ndarray, reg: RegistrationResult) -> tuple[np.ndarray, np.ndarray]:
    """(photo turned upright, H mapping CAD to it): the frame the frozen detector analyses.
    Identity (the photo and reg.H unchanged) unless the rotation search turned the photo."""
    path = getattr(reg, "rotation_path", "off") or "off"
    info = reg.rotation_info or {}
    if reg.gate == GATE_FAIL or path in ("off", "identity", "failed") or "G" not in info:
        return real_bgr, reg.H
    G = np.array(info["G"], np.float64)
    if path.startswith("rot90x"):
        up = np.ascontiguousarray(np.rot90(real_bgr, int(path[len("rot90x"):])))
    else:
        w, h = info["upright_size"]
        up = cv2.warpAffine(real_bgr, G[:2], (int(w), int(h)), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
    return up, hg.normalize(G @ reg.H)


def _failed(cfg: dict, info: dict, msg: str, t0: float) -> RegistrationResult:
    return RegistrationResult(H=np.eye(3), method="rotation-search", gate=GATE_FAIL, n_matches=0, n_inliers=0,
                              inlier_rmse=None, edge_rmse=float("inf"), edge_coverage=0.0, edge_rmse_plain=None,
                              edge_rmse_all_parts=None, sanity_ok=False,
                              messages=[msg, "registration failed: per-part statuses will not be produced"],
                              candidates=[], anchors=[], seconds=time.perf_counter() - t0,
                              rotation_deg=None, rotation_path="failed", rotation_info=info)
