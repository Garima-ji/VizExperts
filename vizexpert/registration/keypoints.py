"""SIFT keypoint matching with ratio test, mutual check and a displacement prior."""

from __future__ import annotations

import cv2
import numpy as np


def sift_matches(img_a: np.ndarray, img_b: np.ndarray, mask_a: np.ndarray | None, mask_b: np.ndarray | None,
                 nfeatures: int = 20000, ratio: float = 0.75, max_disp: float | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Return matched points (Nx2 float32) in image a and image b."""
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    ka, da = sift.detectAndCompute(img_a, mask_a)
    kb, db = sift.detectAndCompute(img_b, mask_b)
    empty = np.zeros((0, 2), np.float32)
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return empty, empty
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_filter(knn):
        out = {}
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                out[pair[0].queryIdx] = pair[0].trainIdx
        return out

    fwd = ratio_filter(bf.knnMatch(da, db, k=2))
    bwd = ratio_filter(bf.knnMatch(db, da, k=2))
    pairs = [(i, j) for i, j in fwd.items() if bwd.get(j) == i]
    if not pairs:
        return empty, empty
    pa = np.float32([ka[i].pt for i, _ in pairs])
    pb = np.float32([kb[j].pt for _, j in pairs])
    if max_disp is not None:
        keep = np.linalg.norm(pa - pb, axis=1) <= max_disp
        pa, pb = pa[keep], pb[keep]
    return pa, pb


def guided_sift_matches(img_a: np.ndarray, img_b: np.ndarray, mask_a: np.ndarray | None,
                        mask_b: np.ndarray | None, H_prior: np.ndarray, radius: float,
                        nfeatures: int = 20000, ratio: float = 0.8, contrast_threshold_a: float = 0.02
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Match each keypoint of `a` only against keypoints of `b` near its predicted position.

    Global matching fails across the CAD/photo domain gap: the smooth render has few
    keypoints, while the photo has thousands on background texture, so the global ratio
    test rejects almost everything. With a position prior (H_prior, a->b in these image
    coordinates), the ratio test runs only among the photo keypoints within `radius`.
    """
    sift_a = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=contrast_threshold_a)
    sift_b = cv2.SIFT_create(nfeatures=nfeatures)
    ka, da = sift_a.detectAndCompute(img_a, mask_a)
    kb, db = sift_b.detectAndCompute(img_b, mask_b)
    empty = np.zeros((0, 2), np.float32)
    if da is None or db is None or len(ka) == 0 or len(kb) < 2:
        return empty, empty
    pa_all = np.float32([k.pt for k in ka])
    pb_all = np.float32([k.pt for k in kb])
    pred = cv2.perspectiveTransform(pa_all.reshape(-1, 1, 2), H_prior).reshape(-1, 2)
    # bucket photo keypoints on a grid of cell size `radius` for fast neighbour lookup
    cell = np.floor(pb_all / radius).astype(np.int64)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (cx, cy) in enumerate(cell):
        buckets.setdefault((int(cx), int(cy)), []).append(idx)
    out_a, out_b = [], []
    for i, p in enumerate(pred):
        cx, cy = int(np.floor(p[0] / radius)), int(np.floor(p[1] / radius))
        cand = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in buckets.get((cx + dx, cy + dy), ())]
        if len(cand) < 2:
            continue
        cand = np.array(cand)
        cand = cand[np.linalg.norm(pb_all[cand] - p, axis=1) <= radius]
        if len(cand) < 2:
            continue
        d = np.linalg.norm(db[cand] - da[i], axis=1)
        o = np.argsort(d)
        if d[o[0]] < ratio * d[o[1]]:
            out_a.append(pa_all[i])
            out_b.append(pb_all[cand[o[0]]])
    if not out_a:
        return empty, empty
    return np.float32(out_a), np.float32(out_b)
