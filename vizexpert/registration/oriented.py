"""Orientation-aware edge matching: QA metric and edge-ICP refinement.

Photo edges are split into orientation bins; a CAD outline point is only matched to photo
edges whose gradient orientation agrees with the point's normal (its bin and the two
neighbouring bins, i.e. about ±34° with 8 bins). Background clutter (bedsheet, cushion,
wall) has edges of every orientation nearby, so plain nearest-edge distance flatters a
misaligned outline; requiring the orientation to agree removes most of that.

Everything runs at `scale` (default 0.5) of full resolution; distances are reported in
full-resolution pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vizexpert.registration import preprocess as pp
from vizexpert.registration.homography import normalize, warp_points


def boundary_normals(labels: np.ndarray, points: np.ndarray, only_labels: set[int]) -> np.ndarray:
    """Unit normals of the anchor-region outline at `points` (CAD coords)."""
    m = np.isin(labels, list(only_labels)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 2.0)
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    x = np.clip(np.round(points[:, 0]).astype(int), 0, labels.shape[1] - 1)
    y = np.clip(np.round(points[:, 1]).astype(int), 0, labels.shape[0] - 1)
    n = np.stack([gx[y, x], gy[y, x]], 1)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(norm > 1e-6, n / np.maximum(norm, 1e-6), np.array([[1.0, 0.0]]))


class OrientedEdges:
    """Per-orientation-bin nearest-edge lookup for a photo."""

    def __init__(self, gray: np.ndarray, scale: float = 0.5, n_bins: int = 8, blur_sigma: float = 1.5,
                 hi_percentile: float = 90, mask: np.ndarray | None = None):
        self.scale, self.n_bins = scale, n_bins
        g = pp.resize(gray, scale)
        edges = pp.auto_canny(g, blur_sigma * scale, hi_percentile)
        if mask is not None:
            edges[pp.resize(mask, scale, nearest=True) == 0] = 0
        gb = cv2.GaussianBlur(g.astype(np.float32), (0, 0), max(1.0, blur_sigma * scale))
        gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
        ys, xs = np.nonzero(edges)
        theta = np.mod(np.arctan2(gy[ys, xs], gx[ys, xs]), np.pi)
        bins = (theta / (np.pi / n_bins)).astype(int) % n_bins
        self.shape = g.shape
        self.labels, self.coords, self.normals = [], [], []
        for k in range(n_bins):
            sel = bins == k
            img = np.full(g.shape, 255, np.uint8)
            img[ys[sel], xs[sel]] = 0
            if not sel.any():
                self.labels.append(None); self.coords.append(None); self.normals.append(None)
                continue
            _, lab = cv2.distanceTransformWithLabels(img, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ids = lab[ys[sel], xs[sel]]
            lut = np.zeros((ids.max() + 1, 2), np.float32)
            lut[ids] = np.stack([xs[sel], ys[sel]], 1)
            nl = np.zeros((ids.max() + 1, 2), np.float32)
            nl[ids] = np.stack([np.cos(theta[sel]), np.sin(theta[sel])], 1)
            self.labels.append(lab); self.coords.append(lut); self.normals.append(nl)

    def compatible_distance_maps(self) -> list[np.ndarray]:
        """For each bin k: distance (work-scale px) to the nearest edge in bins k-1, k, k+1."""
        if getattr(self, "_cmaps", None) is None:
            big = float(max(self.shape))
            raw = []
            for k in range(self.n_bins):
                if self.labels[k] is None:
                    raw.append(np.full(self.shape, big, np.float32))
                    continue
                img = np.full(self.shape, 255, np.uint8)
                lut = self.coords[k]
                img[lut[1:, 1].astype(int), lut[1:, 0].astype(int)] = 0
                raw.append(cv2.distanceTransform(img, cv2.DIST_L2, 5))
            n = self.n_bins
            self._cmaps = [np.minimum(np.minimum(raw[(k - 1) % n], raw[k]), raw[(k + 1) % n]) for k in range(n)]
        return self._cmaps

    def bin_of(self, normals: np.ndarray) -> np.ndarray:
        phi = np.mod(np.arctan2(normals[:, 1], normals[:, 0]), np.pi)
        return (phi / (np.pi / self.n_bins)).astype(int) % self.n_bins

    def nearest(self, pts_full: np.ndarray, normals: np.ndarray):
        """Nearest orientation-compatible edge for each point. Returns (dist_full_px, q_full, n_q)."""
        s = self.scale
        p = pts_full * s
        h, w = self.shape
        x = np.clip(np.round(p[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(p[:, 1]).astype(int), 0, h - 1)
        inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        phi = np.mod(np.arctan2(normals[:, 1], normals[:, 0]), np.pi)
        b0 = (phi / (np.pi / self.n_bins)).astype(int) % self.n_bins
        best_d = np.full(len(p), np.inf)
        best_q = np.zeros((len(p), 2))
        best_n = np.zeros((len(p), 2))
        for off in (-1, 0, 1):
            b = (b0 + off) % self.n_bins
            for k in np.unique(b):
                if self.labels[k] is None:
                    continue
                sel = np.nonzero((b == k) & inside)[0]
                ids = self.labels[k][y[sel], x[sel]]
                q = self.coords[k][ids]
                d = np.linalg.norm(q - p[sel], axis=1)
                better = d < best_d[sel]
                idx = sel[better]
                best_d[idx], best_q[idx], best_n[idx] = d[better], q[better], self.normals[k][ids[better]]
        return best_d / s, best_q / s, best_n


def warp_normals(H: np.ndarray, pts: np.ndarray, normals: np.ndarray) -> np.ndarray:
    a = warp_points(H, pts)
    b = warp_points(H, pts + 3.0 * normals)
    n = b - a
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


@dataclass
class OrientedQA:
    rmse: float          # RMS distance over outline points that HAVE a compatible edge within `cap` (trimmed)
    coverage: float      # fraction of outline points with a compatible edge within `near` px
    matched: float       # fraction of outline points with a compatible edge within `cap`


def oriented_qa(H: np.ndarray, pts: np.ndarray, normals: np.ndarray, edges: OrientedEdges,
                cap: float = 10.0, trim_percentile: float = 90, near: float = 3.0) -> OrientedQA:
    """Alignment residual (rmse) and support (coverage) of the warped anchor outline.

    Outline points without any compatible photo edge (faint plate edges, occluded box
    edges) say nothing about the residual, so they are left out of the RMSE and show up
    in `coverage` / `matched` instead. A misaligned outline loses coverage quickly.
    """
    wp = warp_points(H, pts)
    d, _, _ = edges.nearest(wp, warp_normals(H, pts, normals))
    m = d[d <= cap]
    if len(m) < 10:
        return OrientedQA(float("inf"), float(np.mean(d <= near)), float(len(m) / max(len(d), 1)))
    kept = m[m <= np.percentile(m, trim_percentile)]
    return OrientedQA(float(np.sqrt(np.mean(kept ** 2))), float(np.mean(d <= near)), float(len(m) / len(d)))


def icp_refine(H: np.ndarray, pts: np.ndarray, normals: np.ndarray, edges: OrientedEdges,
               radii=(30, 20, 14, 10, 7, 5, 5, 5), huber: float = 2.0, min_pairs: int = 50) -> np.ndarray:
    """Point-to-line ICP: affine update (6 DoF) composed onto H, shrinking match radius."""
    H = normalize(H.copy())
    for r in radii:
        wp = warp_points(H, pts)
        d, q, nq = edges.nearest(wp, warp_normals(H, pts, normals))
        ok = d <= r
        if ok.sum() < min_pairs:
            break
        p, q, n = wp[ok], q[ok], nq[ok]
        c = p.mean(0)
        sc = max(np.abs(p - c).max(), 1.0)
        pn = (p - c) / sc
        J = np.column_stack([n[:, 0] * pn[:, 0], n[:, 0] * pn[:, 1], n[:, 1] * pn[:, 0], n[:, 1] * pn[:, 1],
                             n[:, 0] / sc, n[:, 1] / sc])
        r0 = ((p - q) * n).sum(1) / sc
        w = np.ones(len(r0))
        for _ in range(3):                                  # IRLS with Huber weights
            sw = np.sqrt(w)
            delta = np.linalg.lstsq(J * sw[:, None], -r0 * sw, rcond=None)[0]
            res = (J @ delta + r0) * sc
            w = np.where(np.abs(res) <= huber, 1.0, huber / np.maximum(np.abs(res), 1e-9))
        a, b, cc, dd, tx, ty = delta
        # update in normalised coords: p' = p + [[a b][c d]] pn*sc... -> build in pixel coords
        A = np.array([[1 + a, b, 0], [cc, 1 + dd, 0], [0, 0, 1.0]])
        T1 = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1.0]])
        T2 = np.array([[1, 0, c[0] + tx], [0, 1, c[1] + ty], [0, 0, 1.0]])
        H = normalize(T2 @ A @ T1 @ H)
    return H
