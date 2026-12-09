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
                   label_scale: float = 1.6, large_area_frac: float = 0.05, reserved: list | None = None) -> np.ndarray:
    """`reserved`: boxes (x0, y0, x1, y1) that labels must avoid (title, legend).
    Each verifiable part's expected region tinted with its status colour, outlined and labelled.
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
    labels = [(r, getattr(d, "label", None) or f"{r.stencil} {d.status}", col) for r, d, col in small]
    place_labels(out, labels, label_scale, reserved=reserved)
    return out


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def place_labels(img: np.ndarray, items: list, scale: float = 1.6, n_dirs: int = 24,
                 reserved: list | None = None) -> None:
    """Label every part OUTSIDE all part regions, with a leader line to the part's outline.

    items: (roi, text, colour). Candidate positions lie on rings around each part's centroid at
    growing radii, in n_dirs directions; directions pointing away from the centre of all labelled
    parts are tried first, so labels fan outwards and stacked parts (washer + nut, same centre) get
    different directions. The first position whose box clears every part's box and every label
    already placed is taken; if none clears, the least-overlapping one is used."""
    if not items:
        return
    h, w = img.shape[:2]
    t = max(1, int(round(scale * 1.5)))
    pad = int(6 * scale)
    obstacles = [(r.bbox[0], r.bbox[1], r.bbox[0] + r.bbox[2], r.bbox[1] + r.bbox[3]) for r, _, _ in items]
    reserved = [tuple(int(v) for v in b) for b in (reserved or [])]
    cs = np.array([r.centroid for r, _, _ in items], np.float64)
    hub = cs.mean(axis=0)
    placed: list[tuple] = []
    draws = []
    # parts nearest the hub first: they have the least free room around them
    order = sorted(range(len(items)), key=lambda i: np.hypot(*(cs[i] - hub)))
    for i in order:
        r, text, col = items[i]
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
        cx, cy = cs[i]
        x, y, bw, bh = r.bbox
        r0 = 0.5 * max(bw, bh)
        out_dir = np.arctan2(cy - hub[1], cx - hub[0]) if np.hypot(cx - hub[0], cy - hub[1]) > 1 else -np.pi / 2
        dirs = sorted((out_dir + 2 * np.pi * k / n_dirs for k in range(n_dirs)),
                      key=lambda a: abs(np.angle(np.exp(1j * (a - out_dir)))))
        best = None
        for radius in (r0 + 1.5 * pad + 0.5 * max(tw, th) * f for f in (0.6, 1.0, 1.6, 2.4, 3.4)):
            for a in dirs:
                lx, ly = cx + radius * np.cos(a), cy + radius * np.sin(a)
                box = (int(lx - tw / 2 - 3), int(ly - th / 2 - 4), int(lx + tw / 2 + 3), int(ly + th / 2 + base + 2))
                if box[0] < 0 or box[1] < 0 or box[2] > w or box[3] > h:
                    continue
                hits = (sum(_overlaps(box, o) for o in obstacles) + 3 * sum(_overlaps(box, o) for o in placed)
                        + 10 * sum(_overlaps(box, o) for o in reserved))
                if best is None or hits < best[0]:
                    best = (hits, box, a)
                if hits == 0:
                    break
            if best is not None and best[0] == 0:
                break
        if best is None:
            box = (x, max(0, y - th - 8), x + tw + 6, max(th + 8, y))
            a = -np.pi / 2
        else:
            _, box, a = best
        placed.append(box)
        # leader: from the part's outline (centroid + r0 towards the label) to the label box's nearest point
        bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        a2 = np.arctan2(by - cy, bx - cx)
        start = (int(cx + 0.5 * r0 * np.cos(a2) * 1.0), int(cy + 0.5 * r0 * np.sin(a2) * 1.0))
        if r.mask is not None:                  # step along the ray until leaving the part's mask
            for k in range(int(r0) + 2):
                px, py = int(cx + k * np.cos(a2)), int(cy + k * np.sin(a2))
                mx, my = px - x, py - y
                if not (0 <= mx < bw and 0 <= my < bh) or not r.mask[my, mx]:
                    start = (px, py)
                    break
        end = (int(np.clip(start[0], box[0], box[2])), int(np.clip(start[1], box[1], box[3])))
        draws.append((start, end, box, text, col))
    lw = max(3, 2 * t)
    for start, end, box, text, col in draws:          # leaders first, labels on top
        cv2.line(img, start, end, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.line(img, start, end, col, lw, cv2.LINE_AA)
        cv2.circle(img, start, lw + 1, col, -1, cv2.LINE_AA)
    for start, end, box, text, col in draws:
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
        org = (box[0] + 3, box[1] + th + 4)
        put_label(img, text, org, scale)
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), col, 2, cv2.LINE_AA)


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
