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


def draw_rois(real_bgr: np.ndarray, rois: list, thickness: int = 4, label_scale: float = 1.6,
              include_large: bool = True, large_area_frac: float = 0.05) -> np.ndarray:
    """Expected outline (solid) and padded ROI (thin rectangle) for every verifiable part."""
    out = real_bgr.copy()
    img_area = real_bgr.shape[0] * real_bgr.shape[1]
    for r in rois:
        if not r.visible:
            continue
        large = r.area > large_area_frac * img_area
        if large and not include_large:
            continue
        col = part_color(r.stencil)
        cv2.drawContours(out, r.outline(), -1, col, thickness, cv2.LINE_AA)
        if not large:                                  # a full-frame ROI rectangle would just hide the photo
            x0, y0, x1, y1 = r.roi
            cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), col, max(2, thickness // 2), cv2.LINE_AA)
            put_label(out, str(r.stencil), (x0 + 6, y0 + int(32 * label_scale)), label_scale)
    return out


STATUS_COLORS = {                      # BGR
    "PRESENT": (200, 235, 150), "OK": (60, 200, 60),         # PRESENT (mint) = present, location not checked
    "MISSING": (40, 40, 230),
    "ANOMALY": (200, 60, 170),
    "UNCERTAIN": (0, 220, 255),
    "SHIFTED": (0, 140, 255), "WRONG_SIZE": (255, 160, 0),
}


def status_overlay(real_bgr: np.ndarray, rois: list, decisions: list, alpha: float = 0.35, thickness: int = 6,
                   label_scale: float = 1.6, large_area_frac: float = 0.05) -> np.ndarray:
    """Each verifiable part's expected region tinted with its status colour, outlined and labelled.
    Large structural parts get an outline only. NOT_VISIBLE parts are not drawn (no region)."""
    out = real_bgr.copy()
    tint = real_bgr.copy()
    by = {d.stencil: d for d in decisions}
    img_area = real_bgr.shape[0] * real_bgr.shape[1]
    small = []
    for r in sorted((r for r in rois if r.visible), key=lambda r: -r.area):
        d = by.get(r.stencil)
        if d is None or d.status not in STATUS_COLORS:
            continue
        col = STATUS_COLORS[d.status]
        if r.area <= large_area_frac * img_area:
            x, y, w, h = r.bbox
            tint[y:y + h, x:x + w][r.mask] = col
            small.append((r, d, col))
        else:
            cv2.drawContours(out, r.outline(), -1, col, thickness, cv2.LINE_AA)
    m = np.any(tint != real_bgr, axis=2)
    out[m] = cv2.addWeighted(real_bgr, 1 - alpha, tint, alpha, 0)[m]
    for r, d, col in small:
        cv2.drawContours(out, r.outline(), -1, col, thickness, cv2.LINE_AA)
    placed: list[tuple[int, int, int, int]] = []
    t = max(1, int(round(label_scale * 1.5)))
    for r, d, col in sorted(small, key=lambda e: (e[0].bbox[1], e[0].bbox[0])):
        x, y, w, h = r.bbox
        text = getattr(d, "label", None) or f"{r.stencil} {d.status}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, label_scale, t)
        ly = max(th + 6, y - 10)
        for _ in range(20):                       # step down until it clears earlier labels
            box = (x - 3, ly - th - 4, x + tw + 3, ly + base + 2)
            if not any(box[0] < p[2] and p[0] < box[2] and box[1] < p[3] and p[1] < box[3] for p in placed):
                break
            ly += th + base + 8
        placed.append((x - 3, ly - th - 4, x + tw + 3, ly + base + 2))
        put_label(out, text, (x, ly), label_scale)
    return out


def status_legend(img: np.ndarray, statuses=("PRESENT", "MISSING", "ANOMALY", "UNCERTAIN"), org=(12, 60),
                  scale: float = 0.6) -> None:
    x, y = org
    for s in statuses:
        cv2.rectangle(img, (x, y - 14), (x + 18, y + 4), STATUS_COLORS[s], -1)
        put_label(img, s, (x + 26, y), scale)
        y += 28


def crop(img: np.ndarray, center: tuple[float, float], half: int) -> np.ndarray:
    cx, cy = int(round(center[0])), int(round(center[1]))
    h, w = img.shape[:2]
    return img[max(0, cy - half):min(h, cy + half), max(0, cx - half):min(w, cx + half)].copy()


def downscale(img: np.ndarray, max_width: int) -> np.ndarray:
    s = min(1.0, max_width / img.shape[1])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def put_label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.8) -> None:
    """White text on a dark box (readable on any background)."""
    t = max(1, int(round(scale * 1.5)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t, cv2.LINE_AA)


def save_png(path: str | Path, img: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"PNG encode failed: {path}")
    buf.tofile(str(path))
    return path
