"""Local search for a part's real position.

Phase 2 uses the translation-only chamfer search to check that ROIs contain the real
parts. Phase 4 extends it with scale and rotation.
"""

from __future__ import annotations

import numpy as np


def outline_points(contours: list[np.ndarray], max_points: int = 600) -> np.ndarray:
    pts = np.vstack([c.reshape(-1, 2) for c in contours]).astype(np.float32) if contours else np.zeros((0, 2))
    if len(pts) > max_points:
        pts = pts[np.linspace(0, len(pts) - 1, max_points).astype(int)]
    return pts


def filled_outline(mask: np.ndarray, offset: tuple[int, int] = (0, 0), max_points: int = 600):
    """Outer outline of a part mask (holes filled) with unit outward normals.

    `mask` is a crop; `offset` = (x0, y0) of the crop in the full image. Using the filled
    outer outline makes an occluded washer (a C-shape around its nut) a full disc edge
    plus the nut edge, both of which exist in the photo.
    """
    import cv2
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    pts = outline_points(list(cnts), max_points)
    pad = 6
    f = cv2.GaussianBlur(cv2.copyMakeBorder(filled.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, 0),
                         (0, 0), 2.0)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    xi, yi = pts[:, 0].astype(int) + pad, pts[:, 1].astype(int) + pad
    n = -np.stack([gx[yi, xi], gy[yi, xi]], 1)          # gradient points inward; flip to outward
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    return pts + np.asarray(offset, np.float32), n


def oriented_translation_search(points: np.ndarray, normals: np.ndarray, edges, radius: int, step: int = 4,
                                truncate: float = 6.0, allowed=None) -> dict:
    """Translation maximising orientation-compatible edge support of an outline.

    `edges` is an OrientedEdges; each point is matched only to photo edges whose gradient
    orientation agrees with its normal (about +-34 deg), which ignores most background
    texture. Score = mean truncated distance (full-res px, lower is better); `support` =
    fraction of points with a compatible edge within 3 px at the optimum.
    `allowed(dx, dy) -> bool array` optionally restricts the offsets considered.
    All offsets of a grid are scored at once (vectorised).
    """
    s = edges.scale
    maps = edges.compatible_distance_maps()
    b = edges.bin_of(normals)
    h, w = edges.shape
    groups = [(np.nonzero(b == k)[0], maps[k]) for k in range(edges.n_bins) if (b == k).any()]
    pts = np.asarray(points, np.float64)

    def dists(dxs: np.ndarray, dys: np.ndarray) -> np.ndarray:
        """(n_offsets, n_points) distances in full-res px (inf off-image)."""
        out = np.full((len(dxs), len(pts)), np.inf, np.float32)
        x = np.round((pts[None, :, 0] + dxs[:, None]) * s).astype(np.int64)
        y = np.round((pts[None, :, 1] + dys[:, None]) * s).astype(np.int64)
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        for idx, mp in groups:
            out[:, idx] = np.where(ok[:, idx], mp[yc[:, idx], xc[:, idx]] / s, np.inf)
        return out

    def best_of(dxs, dys):
        if allowed is not None:
            keep = allowed(dxs, dys)
            dxs, dys = dxs[keep], dys[keep]
        if len(dxs) == 0:
            return None
        sc = np.minimum(dists(dxs, dys), truncate).mean(1)
        i = int(np.argmin(sc))
        return float(sc[i]), int(dxs[i]), int(dys[i])

    g = np.arange(-radius, radius + 1, step)
    gx, gy = np.meshgrid(g, g)
    best = best_of(gx.ravel(), gy.ravel())
    if best is None:
        best = (float("inf"), 0, 0)
    _, bx, by = best
    f = np.arange(-step, step + 1)
    fx, fy = np.meshgrid(bx + f, by + f)
    fine = best_of(fx.ravel(), fy.ravel())
    sc, dx, dy = fine if fine is not None else best
    d_best = dists(np.array([dx]), np.array([dy]))[0]
    d_zero = dists(np.array([0]), np.array([0]))[0]
    return {"dx": int(dx), "dy": int(dy), "score": sc,
            "score_at_zero": float(np.minimum(d_zero, truncate).mean()),
            "support": float((d_best <= 3.0).mean()), "support_at_zero": float((d_zero <= 3.0).mean()),
            "at_edge": max(abs(dx), abs(dy)) >= radius}


def chamfer_translation_search(points: np.ndarray, dist_map: np.ndarray, radius: int, step: int = 2,
                               truncate: float = 10.0) -> dict:
    """Translation minimising the mean truncated distance from `points` to the nearest edge.

    Coarse grid (step) over [-radius, radius]^2, then a 1 px refinement around the best.
    `at_edge` is True when the optimum lies on the search border (the part may be farther).
    """
    h, w = dist_map.shape

    def score(dx, dy):
        p = points + (dx, dy)
        x = np.clip(np.round(p[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(p[:, 1]).astype(int), 0, h - 1)
        inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        d = np.where(inside, np.minimum(dist_map[y, x], truncate), truncate)
        return float(d.mean())

    grid = range(-radius, radius + 1, step)
    best = min(((score(dx, dy), dx, dy) for dx in grid for dy in grid))
    _, bx, by = best
    fine = range(-step, step + 1)
    best = min(((score(bx + i, by + j), bx + i, by + j) for i in fine for j in fine))
    s, dx, dy = best
    return {"dx": int(dx), "dy": int(dy), "score": s, "score_at_zero": score(0, 0),
            "at_edge": max(abs(dx), abs(dy)) >= radius}
