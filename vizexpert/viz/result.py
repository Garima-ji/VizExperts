"""Phase 5 figures: final result overlay (with legend), CAD | Real | Result panel, and
zoom tiles for every part that is not OK."""

from __future__ import annotations

import cv2
import numpy as np

from vizexpert.viz.overlay import STATUS_COLORS, downscale, put_label, status_overlay

LEGEND = [("OK", "OK"), ("PRESENT", "PRESENT (location not checked)"), ("SHIFTED", "SHIFTED"),
          ("WRONG_SIZE", "WRONG_SIZE"), ("MISSING", "MISSING"), ("ANOMALY", "ANOMALY"),
          ("UNCERTAIN", "UNCERTAIN (review)")]
NOT_OK = ("MISSING", "ANOMALY", "UNCERTAIN", "SHIFTED", "WRONG_SIZE")


def legend(img: np.ndarray, org=(12, 64), scale: float = 0.6, items=LEGEND) -> int:
    """Draw the status legend; returns the y below it."""
    x, y = org
    f = scale / 0.6
    for st, text in items:
        a, b = (x, int(y - 14 * f)), (int(x + 18 * f), int(y + 4 * f))
        cv2.rectangle(img, a, b, STATUS_COLORS[st], -1)
        cv2.rectangle(img, a, b, (0, 0, 0), 1)
        put_label(img, text, (int(x + 26 * f), y), scale)
        y += int(30 * f)
    return y


def found_outline(roi, loc) -> list[np.ndarray] | None:
    """The CAD outline moved to the pose the local search found (scale, rotation, shift)."""
    if loc is None:
        return None
    cs = roi.outline()
    if not cs:
        return None
    c = np.array(roi.centroid)
    t = np.deg2rad(loc.angle_deg or 0.0)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    out = []
    for k in cs:
        p = k.reshape(-1, 2).astype(np.float64)
        q = c + loc.scale * (p - c) @ R.T + (loc.dx, loc.dy)
        out.append(np.round(q).astype(np.int32).reshape(-1, 1, 2))
    return out


def result_overlay(res, max_width: int = 2000) -> np.ndarray:
    """Expected regions tinted by final status and labelled (with the location caveat); white
    outline = where the part was found; title with image, registration, mode and verdict."""
    real = res.real_bgr
    if not res.ok:
        out = downscale(real.copy(), max_width)
        put_label(out, f"{res.image_path.name}: REGISTRATION_FAILED - no part statuses", (12, 34), 0.9)
        for i, m in enumerate(res.registration.messages[:4]):
            put_label(out, m[:110], (12, 70 + 30 * i), 0.6)
        return out
    results = res.results()
    W = real.shape[1]
    # the title bar and legend are drawn at 1600-px-equivalent sizes: about 0.75 W x 0.035 W and
    # 0.38 W x 0.21 W in photo pixels; part labels keep clear of them
    out = status_overlay(real, res.rois, results, reserved=[(0, 0, 0.75 * W, 0.035 * W), (0, 0, 0.38 * W, 0.21 * W)])
    for r in results:
        loc = res.locations.get(r.stencil)
        if r.front_face and r.shift_reliable and loc is not None:
            roi = next(x for x in res.rois if x.stencil == r.stencil)
            cs = found_outline(roi, loc)
            if cs:
                cv2.drawContours(out, cs, -1, (255, 255, 255), 3, cv2.LINE_AA)
    out = downscale(out, max_width)
    from vizexpert.report.writer import summary
    sm = summary(res)
    f = out.shape[1] / 1600
    put_label(out, f"{res.case.name} / {res.image_path.name}   registration {res.registration.gate} "
                   f"(edge RMSE {res.registration.edge_rmse:.1f} px)   mode: {res.mode.replace('_', '-')}   "
                   f"verdict: {sm['verdict']}", (12, int(34 * f)), 0.75 * f)
    y = legend(out, (12, int(80 * f)), 0.6 * f)
    put_label(out, "white outline: where the part was found (front-face parts)", (12, y), 0.55 * f)
    return out


def _title(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((44, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def panel(res, overlay: np.ndarray | None = None, height: int = 700) -> np.ndarray:
    """CAD | Real | Result, side by side at a common height."""
    ov = overlay if overlay is not None else result_overlay(res)
    tiles = []
    for name, img in (("CAD", res.case.cad_bgr), ("Real", res.real_bgr), ("Result", ov)):
        s = height / img.shape[0]
        tiles.append(_title(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), name))
    gap = np.full((tiles[0].shape[0], 8, 3), 255, np.uint8)
    return np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])


def zoom_tiles(res, tile: int = 320, per_row: int = 4) -> np.ndarray | None:
    """One tile per part whose final status is not OK / PRESENT: the photo around the part, its
    expected region outlined in the status colour, where it was found in white, and the reason."""
    if not res.ok:
        return None
    by = {r.stencil: r for r in res.rois}
    items = [r for r in res.results() if r.status in NOT_OK]
    if not items:
        return None
    tiles = []
    for r in items:
        roi = by[r.stencil]
        img = res.real_bgr.copy()
        cv2.drawContours(img, roi.outline(), -1, STATUS_COLORS[r.status], 4, cv2.LINE_AA)
        loc = res.locations.get(r.stencil)
        if r.shift_reliable:
            cs = found_outline(roi, loc)
            if cs:
                cv2.drawContours(img, cs, -1, (255, 255, 255), 2, cv2.LINE_AA)
        x0, y0, x1, y1 = roi.roi
        side = max(x1 - x0, y1 - y0)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        h, w = img.shape[:2]
        a, b = max(0, cx - side // 2), max(0, cy - side // 2)
        crop = img[b:min(h, b + side), a:min(w, a + side)]
        s = tile / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t = np.full((tile, tile, 3), 40, np.uint8)
        t[:crop.shape[0], :crop.shape[1]] = crop
        info = np.full((64, tile, 3), 25, np.uint8)
        cv2.putText(info, f"{r.stencil} {r.name[:22]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.putText(info, r.status, (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, STATUS_COLORS[r.status], 2, cv2.LINE_AA)
        cv2.putText(info, r.reason[:44], (6, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        tiles.append(np.vstack([t, info]))
    while len(tiles) % per_row:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]
    return np.vstack(rows)
