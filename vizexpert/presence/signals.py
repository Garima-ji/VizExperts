"""Per-part presence signals, computed in the real photo inside each part's padded ROI.

S0  emptiness: does the part's region look like the bare parent surface (box / plate)
    around it? Compared on colour (Lab), gradient energy and edge density.
    + hole signature: a dark, round blob smaller than the part near its expected centre
    (an empty bolt hole). A hole is "occupied" by S0's measures, so it needs its own test.
S1  edge match: share of the part's CAD outline (all its edges, orientation-matched) that
    has a photo edge within 3 px, at the best small local offset (absorbs parallax).
S4  reference change (optional): how much the photo changed inside the part's region
    compared with a known-good reference photo of the same assembly.

All signals use only the part's own region and a ring of parent surface around it; the
reference photo is never needed for S0 / S1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from vizexpert.geometry.search import oriented_translation_search, outline_points
from vizexpert.parts.roi import PartROI
from vizexpert.registration import preprocess as pp
from vizexpert.registration.oriented import OrientedEdges
from vizexpert.registration.quality import anchor_labels
from vizexpert.viz.overlay import warp_labels


@dataclass
class PhotoContext:
    """Everything about one photo that the per-part signals share."""
    bgr: np.ndarray
    gray: np.ndarray                 # CLAHE grey
    lab: np.ndarray                  # CIE Lab (float32)
    grad: np.ndarray                 # gradient magnitude of the blurred grey
    edges: np.ndarray                # Canny (auto thresholds)
    oedges: OrientedEdges
    wlabels: np.ndarray              # CAD labels warped into the photo (nearest)
    parents: set[int]                # structural parts (box / plate) = "bare surface"
    H: np.ndarray
    sig_bgr: np.ndarray | None = None  # photo for S0 / S2 / S4 (v2: mildly pre-blurred); None = bgr

    @property
    def signal_bgr(self) -> np.ndarray:
        return self.bgr if self.sig_bgr is None else self.sig_bgr


def preblur(bgr: np.ndarray, sigma: float) -> np.ndarray:
    """Mild common pre-blur for the appearance signals (v2): evens out JPEG blocking, sensor
    noise and slight defocus, so that S0 / S2 / S4 compare content rather than image quality."""
    return cv2.GaussianBlur(bgr, (0, 0), sigma) if sigma and sigma > 0 else bgr


def build_context(real_bgr: np.ndarray, labels: np.ndarray, H: np.ndarray, reg_cfg: dict,
                  signal_blur: float = 0.0) -> PhotoContext:
    """`signal_blur` > 0 (v2): S0 colour / gradient / edge density, S2 crops and S4 use a pre-blurred
    copy; S1, the hole test and the Phase 4 locator keep the original photo's edges."""
    gray = pp.clahe(pp.to_gray(real_bgr), reg_cfg["clahe_clip"], reg_cfg["clahe_tile"])
    sig = preblur(real_bgr, signal_blur)
    sgray = gray if sig is real_bgr else pp.clahe(pp.to_gray(sig), reg_cfg["clahe_clip"], reg_cfg["clahe_tile"])
    lab = cv2.cvtColor(sig, cv2.COLOR_BGR2LAB).astype(np.float32)
    grad = pp.gradient_magnitude(sgray, 1.5)
    edges = pp.auto_canny(sgray, reg_cfg["edge_blur_sigma"], reg_cfg["edge_hi_percentile"])
    oedges = OrientedEdges(gray, reg_cfg["qa_oriented_scale"], reg_cfg["qa_orientation_bins"],
                           reg_cfg["edge_blur_sigma"], reg_cfg["edge_hi_percentile"])
    return PhotoContext(real_bgr, gray, lab, grad, edges, oedges, warp_labels(labels, H, real_bgr.shape[:2]),
                        anchor_labels(labels, reg_cfg["qa_anchor_min_frac"]), H,
                        None if sig is real_bgr else sig)


@dataclass
class PartSignals:
    stencil: int
    offset: tuple[int, int] = (0, 0)       # local (dx, dy) used to place the regions (from S1)
    s1: float = float("nan")              # edge match at the best offset, 0..1
    s1_zero: float = float("nan")         # edge match at zero offset
    s0: float = float("nan")              # emptiness 0..1 (1 = looks like bare surface)
    s0_valid: bool = False                # enough bare-surface ring to judge
    delta_e: float = float("nan")         # Lab colour distance core vs ring
    grad_ratio: float = float("nan")      # gradient energy core / ring
    edge_ratio: float = float("nan")      # edge density core / ring
    ring_px: int = 0
    hole: bool = False
    hole_detail: str = ""
    s2: float | None = None               # DINOv2 appearance match 0..1 (None = not computed)
    s4: float | None = None               # reference change 0..1 (None = no reference)
    structural: bool = False              # box / plate: present by registration, no S0 / hole
    extra: dict = field(default_factory=dict)


def _filled(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out.astype(bool)


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _within(mask: np.ndarray, r: float) -> np.ndarray:
    """Pixels within distance r of a mask: dilation by a disk, via a distance transform
    (cost independent of r; large-kernel cv2.dilate was the main runtime cost)."""
    if r <= 0:
        return mask.copy()
    d = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    return d <= r


def _part_points(roi: PartROI) -> tuple[np.ndarray, np.ndarray]:
    """All outline points of the part (outer + inner contours) with unit normals, real coords."""
    x, y, _, _ = roi.bbox
    m = roi.mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pts = outline_points(list(cnts), 800)
    pad = 6
    f = cv2.GaussianBlur(cv2.copyMakeBorder(m.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, 0),
                         (0, 0), 2.0)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    xi, yi = pts[:, 0].astype(int) + pad, pts[:, 1].astype(int) + pad
    n = np.stack([gx[yi, xi], gy[yi, xi]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    return pts + (x, y), n


def edge_match(roi: PartROI, ctx: PhotoContext, cfg: dict) -> tuple[float, float, tuple[int, int]]:
    """S1: best orientation-matched outline support within a small local window."""
    side = max(roi.bbox[2], roi.bbox[3])
    radius = int(min(roi.pad_px, cfg.get("local_search_max_px", 40),
                     max(cfg["local_search_min_px"], cfg["local_search_frac"] * side)))
    pts, nrm = _part_points(roi)
    s = oriented_translation_search(pts, nrm, ctx.oedges, radius, step=2)
    return s["support"], s["support_at_zero"], (s["dx"], s["dy"])


def _own_mask(roi: PartROI, offset: tuple[int, int]) -> np.ndarray:
    """The part's warped mask moved by the local offset, in ROI-crop coordinates."""
    x0, y0, x1, y1 = roi.roi
    h, w = y1 - y0, x1 - x0
    bx, by, bw, bh = roi.bbox
    dx, dy = offset
    own = np.zeros((h, w), bool)
    ox, oy = bx - x0 + dx, by - y0 + dy
    sx0, sy0 = max(0, ox), max(0, oy)
    sx1, sy1 = min(w, ox + bw), min(h, oy + bh)
    if sx1 > sx0 and sy1 > sy0:
        own[sy0:sy1, sx0:sx1] = roi.mask[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox]
    return own


def _regions(roi: PartROI, ctx: PhotoContext, offset: tuple[int, int], cfg: dict):
    """(core, filled, ring, others, own) boolean masks in ROI-crop coordinates."""
    x0, y0, x1, y1 = roi.roi
    h, w = y1 - y0, x1 - x0
    bw, bh = roi.bbox[2], roi.bbox[3]
    dx, dy = offset
    own = _own_mask(roi, offset)
    filled = _filled(own)
    side = max(bw, bh)
    core = cv2.erode(own.astype(np.uint8), _disk(cfg["core_erode_px"])).astype(bool)
    if core.sum() < 0.3 * own.sum():
        core = own
    wl = ctx.wlabels[y0:y1, x0:x1]
    parent = np.isin(wl, list(ctx.parents))
    others = (wl > 0) & ~parent & (wl != roi.stencil)
    others = _within(others, cfg["ring_exclude_px"]) & ~filled
    gap = int(max(cfg["ring_gap_min_px"], cfg["ring_gap_frac"] * side))
    width = int(max(cfg["ring_width_min_px"], cfg["ring_width_frac"] * side))
    d_filled = cv2.distanceTransform((~filled).astype(np.uint8), cv2.DIST_L2, 3)
    inner = d_filled <= gap
    outer = d_filled <= gap + width
    # the ring must lie on the parent surface, also after the local offset
    parent_shifted = np.zeros_like(parent)
    py0, py1 = max(0, dy), min(h, h + dy)
    px0, px1 = max(0, dx), min(w, w + dx)
    parent_shifted[py0:py1, px0:px1] = parent[py0 - dy:py1 - dy, px0 - dx:px1 - dx]
    ring = outer & ~inner & parent & parent_shifted & ~others
    return core, filled, ring, others, own


def emptiness(core: np.ndarray, ring: np.ndarray, roi: PartROI, ctx: PhotoContext, cfg: dict) -> dict:
    """S0 features: core vs bare-surface ring."""
    x0, y0, x1, y1 = roi.roi
    lab = ctx.lab[y0:y1, x0:x1]
    grad = ctx.grad[y0:y1, x0:x1]
    edges = ctx.edges[y0:y1, x0:x1] > 0
    out = {"ring_px": int(ring.sum()), "valid": bool(ring.sum() >= cfg["ring_min_px"] and core.sum() > 50)}
    if not out["valid"]:
        return out
    # L scaled to 0..100, a/b centred (OpenCV 8-bit Lab)
    lc = np.median(lab[core], axis=0)
    lr = np.median(lab[ring], axis=0)
    d = (lc - lr) * np.array([100 / 255, 1, 1])
    out["delta_e"] = float(np.linalg.norm(d))
    g_ring = float(np.mean(grad[ring])) + 1.0
    out["grad_ratio"] = float(np.mean(grad[core]) + 1.0) / g_ring
    e_ring = float(np.mean(edges[ring])) + 0.005
    out["edge_ratio"] = float(np.mean(edges[core]) + 0.005) / e_ring
    # 1 when the core matches the ring on all three; each term falls off past its scale
    t_col = np.exp(-out["delta_e"] / cfg["s0_color_scale"])
    t_grad = np.exp(-max(0.0, np.log(out["grad_ratio"])) / cfg["s0_ratio_scale"])
    t_edge = np.exp(-max(0.0, np.log(out["edge_ratio"])) / cfg["s0_ratio_scale"])
    out["s0"] = float(t_col * t_grad * t_edge)
    return out


def hole_signature(filled: np.ndarray, ring: np.ndarray, roi: PartROI, ctx: PhotoContext, cfg: dict) -> tuple[bool, str]:
    """A dark round blob, smaller than the part, near the part's centre: an empty hole."""
    x0, y0, x1, y1 = roi.roi
    g = cv2.GaussianBlur(ctx.gray[y0:y1, x0:x1], (0, 0), 2.0)
    if ring.sum() < cfg["ring_min_px"] or filled.sum() == 0:
        return False, "no ring"
    ring_med = float(np.median(g[ring]))
    ring_mad = float(np.median(np.abs(g[ring] - ring_med))) + 1.0
    thr = ring_med - max(cfg["hole_min_dark"], cfg["hole_dark_mads"] * ring_mad)
    search = _within(filled, 10)
    dark = ((g < thr) & search).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _disk(3))
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ys, xs = np.nonzero(filled)
    cx, cy = xs.mean(), ys.mean()
    d_ref = float(np.sqrt(4 * filled.sum() / np.pi))
    best = None
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 30:
            continue
        per = cv2.arcLength(c, True)
        circ = 4 * np.pi * a / max(per * per, 1e-9)
        (hx, hy), _ = cv2.minEnclosingCircle(c)
        d = float(np.sqrt(4 * a / np.pi))
        off = float(np.hypot(hx - cx, hy - cy))
        ok = (circ >= cfg["hole_min_circularity"] and cfg["hole_diam_range"][0] * d_ref <= d <= cfg["hole_diam_range"][1] * d_ref
              and off <= cfg["hole_max_offset_frac"] * d_ref)
        if best is None or (ok and not best[0]) or (ok == best[0] and a > best[1]):
            best = (ok, a, circ, d / d_ref, off / d_ref)
    if best is None:
        return False, "no dark blob"
    ok, _, circ, dr, of = best
    return bool(ok), f"circ={circ:.2f} d={dr:.2f}·d_part off={of:.2f}·d_part"


def reference_change(roi: PartROI, own: np.ndarray, ctx: PhotoContext, ref_bgr: np.ndarray, H_ref: np.ndarray,
                     cfg: dict) -> float:
    """S4: 1 - best normalised correlation (grey, blurred) between the test photo and the
    reference photo inside the part's OWN visible region (not parts on top of it); the
    reference is brought into the test photo's frame through the CAD (H_test @ H_ref^-1),
    then a small shift search absorbs the residual misalignment."""
    filled = own
    x0, y0, x1, y1 = roi.roi
    w, h = x1 - x0, y1 - y0
    M = ctx.H @ np.linalg.inv(H_ref)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    ref_crop = cv2.warpPerspective(ref_bgr, T @ M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.GaussianBlur(pp.to_gray(ref_crop).astype(np.float32), (0, 0), 1.5)
    b = cv2.GaussianBlur(pp.to_gray(ctx.signal_bgr[y0:y1, x0:x1]).astype(np.float32), (0, 0), 1.5)
    region = _within(filled, cfg["s4_dilate_px"])
    r = int(cfg["s4_search_px"])
    ys, xs = np.nonzero(region)
    ok = (ys >= r) & (ys < h - r) & (xs >= r) & (xs < w - r)
    ys, xs = ys[ok], xs[ok]
    if len(ys) < 50:
        return float("nan")
    n_max = int(cfg.get("s4_max_px", 40000))
    if len(ys) > n_max:                         # large parts (box): a fixed, evenly spread subsample
        keep = np.linspace(0, len(ys) - 1, n_max).astype(int)
        ys, xs = ys[keep], xs[keep]
    vb = b[ys, xs] - b[ys, xs].mean()
    best = -1.0
    for dy in range(-r, r + 1, 2):
        for dx in range(-r, r + 1, 2):
            va = a[ys + dy, xs + dx]
            va = va - va.mean()
            c = float((va * vb).sum() / (np.sqrt((va * va).sum() * (vb * vb).sum()) + 1e-6))
            best = max(best, c)
    return float(np.clip(1.0 - best, 0.0, 1.0))


def part_signals(roi: PartROI, ctx: PhotoContext, cfg: dict, ref: tuple[np.ndarray, np.ndarray] | None = None
                 ) -> PartSignals:
    s = PartSignals(roi.stencil, structural=roi.stencil in ctx.parents)
    s.s1, s.s1_zero, s.offset = edge_match(roi, ctx, cfg)
    if s.structural:                            # box / plate: no S0 / hole, only S4 needs a region
        own = _own_mask(roi, s.offset)
    else:
        core, filled, ring, _, own = _regions(roi, ctx, s.offset, cfg)
        e = emptiness(core, ring, roi, ctx, cfg)
        s.ring_px, s.s0_valid = e["ring_px"], e["valid"]
        if e["valid"]:
            s.s0, s.delta_e, s.grad_ratio, s.edge_ratio = e["s0"], e["delta_e"], e["grad_ratio"], e["edge_ratio"]
        s.hole, s.hole_detail = hole_signature(filled, ring, roi, ctx, cfg)
    if ref is not None:
        s.s4 = reference_change(roi, own, ctx, ref[0], ref[1], cfg)
    return s
