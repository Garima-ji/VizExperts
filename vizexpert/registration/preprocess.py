"""Domain-invariant image representations: CLAHE gray, Canny edges, gradient magnitude."""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def clahe(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def resize(img: np.ndarray, scale: float, nearest: bool = False) -> np.ndarray:
    if scale == 1.0:
        return img
    interp = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def gradient_magnitude(gray: np.ndarray, blur_sigma: float = 0.0) -> np.ndarray:
    g = gray.astype(np.float32)
    if blur_sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), blur_sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def auto_canny(gray: np.ndarray, blur_sigma: float = 1.5, hi_percentile: float = 90,
               mask: np.ndarray | None = None) -> np.ndarray:
    """Canny with thresholds taken from the gradient-magnitude distribution.

    Median-based thresholds fail on the CAD render (mostly black background), so the
    high threshold is a percentile of the non-zero gradient magnitudes (optionally inside
    `mask`) and the low threshold is 40% of it.
    """
    g = cv2.GaussianBlur(gray, (0, 0), blur_sigma) if blur_sigma > 0 else gray
    mag = gradient_magnitude(g)
    vals = mag[mask > 0] if mask is not None else mag.ravel()
    vals = vals[vals > 1e-3]
    hi = float(np.percentile(vals, hi_percentile)) if vals.size else 100.0
    return cv2.Canny(g, 0.4 * hi, hi, L2gradient=True)


def edge_image_for_matching(gray: np.ndarray, blur_sigma: float, hi_percentile: float,
                            mask: np.ndarray | None = None) -> np.ndarray:
    """Blurred edge map: a colour/texture-free image SIFT can describe."""
    e = auto_canny(gray, blur_sigma, hi_percentile, mask)
    return cv2.GaussianBlur(e, (0, 0), 2.0)
