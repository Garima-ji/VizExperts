"""Registration QA: edge RMSE and inlier reprojection RMSE."""

from __future__ import annotations

import cv2
import numpy as np

from vizexpert.registration.homography import warp_points


def label_boundary_points(labels: np.ndarray, step: int = 3, only_labels: set[int] | None = None) -> np.ndarray:
    """Pixels where the CAD label changes (part outlines, silhouette, slots), subsampled.

    With `only_labels`, keep only boundaries whose both sides are in `only_labels` or
    background: e.g. the anchor parts' silhouettes, without the small parts on them.
    """
    b = np.zeros(labels.shape, bool)
    h = labels[:, :-1] != labels[:, 1:]
    v = labels[:-1, :] != labels[1:, :]
    if only_labels is not None:
        allowed = np.zeros(256, bool)
        allowed[0] = True
        allowed[list(only_labels)] = True
        h &= allowed[labels[:, :-1]] & allowed[labels[:, 1:]]
        v &= allowed[labels[:-1, :]] & allowed[labels[1:, :]]
    b[:, :-1] |= h
    b[:-1, :] |= v
    ys, xs = np.nonzero(b)
    return np.stack([xs, ys], axis=1).astype(np.float32)[::max(step, 1)]


def anchor_labels(labels: np.ndarray, min_frac: float) -> set[int]:
    """Large structural parts (box, plate...): largest share of the assembly area."""
    counts = np.bincount(labels.ravel(), minlength=256)
    total = counts[1:].sum()
    return {int(v) for v in np.nonzero(counts)[0] if v and counts[v] >= min_frac * total}


def edge_distance_map(edges: np.ndarray) -> np.ndarray:
    """Distance (px) from every pixel to the nearest edge pixel."""
    return cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)


def edge_rmse(H: np.ndarray, cad_pts: np.ndarray, dist_map: np.ndarray, trim_percentile: float = 90) -> float:
    """Trimmed RMS distance from CAD outline points (warped by H) to the nearest real edge.

    Trimming drops the worst (100 - trim)% of points: outlines of parts that are genuinely
    missing in the photo, and CAD edges with no visible counterpart, would otherwise
    dominate. Clutter edges near the silhouette can make this optimistic, which is why
    the overlays are also checked visually.
    """
    p = warp_points(H, cad_pts)
    h, w = dist_map.shape
    inside = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    if inside.sum() < 0.5 * len(p):
        return float("inf")
    p = p[inside]
    d = dist_map[np.round(p[:, 1]).astype(int), np.round(p[:, 0]).astype(int)]
    d = d[d <= np.percentile(d, trim_percentile)]
    return float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))


def reprojection_rmse(H: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> float | None:
    if len(pa) == 0:
        return None
    err = np.linalg.norm(warp_points(H, pa) - pb, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))
