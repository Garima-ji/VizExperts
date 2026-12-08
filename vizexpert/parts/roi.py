"""Phase 2: project each verifiable CAD part into the real photo.

For every part the warped largest-component mask gives the expected region; the padded
ROI around it is where later stages look. Padding = max(pad_min_px, pad_frac * max bbox
side) on every side, which absorbs the 15-25 px parallax seen in case 1.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from vizexpert.parts.spec import PartSpec


@dataclass
class PartROI:
    stencil: int
    name: str
    visible: bool                       # still verifiable after warping
    reason: str                         # why NOT_VISIBLE, else ""
    symmetry: str                       # circular | hex | none
    bbox: tuple[int, int, int, int] | None = None      # x, y, w, h of the warped region (real image)
    mask: np.ndarray | None = None                     # bool crop of size bbox
    area: int = 0
    centroid: tuple[float, float] | None = None
    angle_deg: float | None = None                     # minAreaRect angle
    pad_px: int = 0
    roi: tuple[int, int, int, int] | None = None       # x0, y0, x1, y1 (exclusive), clipped to the image
    roi_clipped: bool = False

    @property
    def eq_diameter(self) -> float:
        return float(np.sqrt(4.0 * self.area / np.pi))

    def full_mask(self, shape: tuple[int, int]) -> np.ndarray:
        out = np.zeros(shape, bool)
        if self.mask is not None:
            x, y, w, h = self.bbox
            out[y:y + h, x:x + w] = self.mask
        return out

    def outline(self) -> list[np.ndarray]:
        """Contours of the expected region, in real-image coordinates."""
        if self.mask is None:
            return []
        cnts, _ = cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE,
                                   offset=(self.bbox[0], self.bbox[1]))
        return list(cnts)


def symmetry_class(stencil: int, name: str, cfg: dict) -> str:
    overrides = {int(k): v for k, v in (cfg.get("overrides") or {}).items()}
    if stencil in overrides:
        return overrides[stencil]
    for pattern, cls in cfg.get("patterns", []):
        if re.search(pattern, name, re.IGNORECASE):
            return cls
    return cfg.get("default", "none")


def _warp_part(spec: PartSpec, H: np.ndarray, shape: tuple[int, int]):
    """Warp only the part's bbox crop. Returns (bbox, mask) in real-image coords, or (None, None)."""
    x, y, w, h = spec.bbox
    corners = np.float64([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
    wc = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    ox, oy = np.floor(wc.min(0)).astype(int) - 2
    ex, ey = np.ceil(wc.max(0)).astype(int) + 2
    ox, oy = max(ox, 0), max(oy, 0)
    ex, ey = min(ex, shape[1]), min(ey, shape[0])
    if ex <= ox or ey <= oy:
        return None, None
    T_in = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], float)          # crop coords -> CAD coords
    T_out = np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1]], float)     # real coords -> output crop
    Hl = T_out @ H @ T_in
    m = cv2.warpPerspective(spec.mask.astype(np.uint8), Hl, (int(ex - ox), int(ey - oy)), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None, None
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return (int(ox + bx0), int(oy + by0), int(bx1 - bx0), int(by1 - by0)), m[by0:by1, bx0:bx1].astype(bool)


def project_parts(specs: list[PartSpec], H: np.ndarray, real_shape: tuple[int, int], cfg: dict,
                  min_visible_px: float) -> list[PartROI]:
    """Expected region + padded ROI in the real photo for every JSON part."""
    roi_cfg, sym_cfg = cfg.get("roi", {}), cfg.get("symmetry", {})
    pad_min, pad_frac = int(roi_cfg.get("pad_min_px", 40)), float(roi_cfg.get("pad_frac", 0.5))
    hh, ww = real_shape[:2]
    out: list[PartROI] = []
    for s in specs:
        sym = symmetry_class(s.stencil, s.name, sym_cfg)
        if not s.visible:
            out.append(PartROI(s.stencil, s.name, False, "below minimum visible area in the CAD view", sym))
            continue
        bbox, mask = _warp_part(s, H, real_shape)
        area = int(mask.sum()) if mask is not None else 0
        if mask is None or area < min_visible_px:
            out.append(PartROI(s.stencil, s.name, False, f"warped area {area}px below minimum / off-image", sym))
            continue
        x, y, w, h = bbox
        m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
        centroid = (x + m["m10"] / m["m00"], y + m["m01"] / m["m00"])
        pts = cv2.findNonZero(mask.astype(np.uint8))
        angle = float(cv2.minAreaRect(pts)[2])
        pad = max(pad_min, int(round(pad_frac * max(w, h))))
        r0 = (x - pad, y - pad, x + w + pad, y + h + pad)
        roi = (max(0, r0[0]), max(0, r0[1]), min(ww, r0[2]), min(hh, r0[3]))
        out.append(PartROI(s.stencil, s.name, True, "", sym, bbox, mask, area, centroid, angle, pad, roi,
                           roi != r0))
    return out
