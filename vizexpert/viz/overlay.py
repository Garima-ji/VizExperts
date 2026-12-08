"""Overlays shared by the CLI, notebook and app."""

from __future__ import annotations

import colorsys
from pathlib import Path

import cv2
import numpy as np

from vizexpert.parts.spec import PartSpec


def part_color(stencil: int) -> tuple[int, int, int]:
    """Stable, well-separated BGR colour per stencil."""
    h = (stencil * 0.618034) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.9, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def visible_label_image(shape: tuple[int, int], parts: list[PartSpec]) -> np.ndarray:
    """Label image holding only the largest component of each verifiable part."""
    out = np.zeros(shape, np.uint8)
    for p in sorted((p for p in parts if p.visible), key=lambda p: -p.largest_cc_px):   # small parts on top
        x, y, w, h = p.bbox
        out[y:y + h, x:x + w][p.mask] = p.stencil
    return out


def warp_labels(labels: np.ndarray, H: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(labels, H, (out_shape[1], out_shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)


def draw_outlines(image_bgr: np.ndarray, warped_labels: np.ndarray, thickness: int = 3,
                  stencils: list[int] | None = None) -> np.ndarray:
    out = image_bgr.copy()
    ids = stencils if stencils is not None else [int(v) for v in np.unique(warped_labels) if v]
    for v in ids:
        m = (warped_labels == v).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, part_color(v), thickness, cv2.LINE_AA)
    return out


def registration_overlay(real_bgr: np.ndarray, cad_shape: tuple[int, int], parts: list[PartSpec],
                         H: np.ndarray, thickness: int = 3) -> np.ndarray:
    """Real photo with the CAD outlines of every verifiable part, warped by H."""
    lab = visible_label_image(cad_shape, parts)
    return draw_outlines(real_bgr, warp_labels(lab, H, real_bgr.shape[:2]), thickness)


def crop(img: np.ndarray, center: tuple[float, float], half: int) -> np.ndarray:
    cx, cy = int(round(center[0])), int(round(center[1]))
    h, w = img.shape[:2]
    return img[max(0, cy - half):min(h, cy + half), max(0, cx - half):min(w, cx + half)].copy()


def downscale(img: np.ndarray, max_width: int) -> np.ndarray:
    s = min(1.0, max_width / img.shape[1])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def put_label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.8) -> None:
    for color, t in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, t, cv2.LINE_AA)


def save_png(path: str | Path, img: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"PNG encode failed: {path}")
    buf.tofile(str(path))
    return path
