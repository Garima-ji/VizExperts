"""Synthetic defects and non-defect variations for Phase 6 (generated AFTER freezing).

Every sample is a deterministic function of (seed, index): one known-good base photo (case 1
or case 2 BG_00), one modification, and the expected final status of every part. No images are
stored; `make_sample(bases, seed, i)` regenerates any sample (resume, --limit, failure gallery).

Which case and which kind of sample: index i -> case 1 (even i) or case 2 (odd i), so both
cases get enough defects for the leave-one-case-out fit; the kind is drawn with TYPES weights.

Defects. "Stack" = a front-face part plus the parts resting on it (washer + its nut), or a
standalone front-face part (case 2 bolt heads). Side-view parts are never removed, moved or
scaled: their bodies cannot be cut out and refilled cleanly.
  remove        a whole stack, refilled with a patch of nearby bare parent surface
                (shading matched by a plane fit, feathered edge); not a nut alone (the bare washer + stud cannot be faked)
                                                                              -> MISSING
  shift_sub     a whole stack moved by 0.25-0.6 x the smallest SHIFTED threshold in it -> OK
  shift_above   ... by 1.4-2.0 x the largest threshold in it                -> SHIFTED
                (a nut never moves off its washer: a wrong hole moves the whole stack)
  scale         a whole stack (full visible part incl. the hex body) rescaled about its centre,
                s in [0.8, 1.2]                                -> WRONG_SIZE where |s-1| > tol
  scribble      random strokes over one part's visible face (any part)       -> ANOMALY
Non-defect variations (every part keeps its base status):
  rotate180     a hex part's front face turned by 180 deg about its own centre (np.rot90 twice:
                no resampling; the face outline maps onto itself, only its markings turn)
  lighting      global gain, gamma and a linear illumination gradient
  blur          Gaussian blur, sigma 0.8-2.0
  jpeg          JPEG re-encoding, quality 25-60
Parts within +-15 % of a threshold (shift) or +-0.03 of the size tolerance get the expected
status BORDERLINE and are left out of the scores.

Masks: `masks` = the part's located front face (what the CAD outline covers); `full` = the
whole visible stack (front faces + hex bodies seen in perspective), from GrabCut seeded with
the faces and kept within 20 % of the stack's size around them.

Local edits (remove, shift, scale, scribble, rotate180) reuse the base photo's registration
(registration is frozen and tested separately on perturbed photos, Phase 2); global variations
(lighting, blur, jpeg) are registered from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

OK_CLASS = {"OK", "PRESENT"}           # PRESENT = present, location not checked (side views)
TYPES = [("remove", 0.15), ("shift_sub", 0.08), ("shift_above", 0.15), ("scale", 0.20), ("scribble", 0.12),
         ("rotate180", 0.08), ("lighting", 0.08), ("blur", 0.07), ("jpeg", 0.07)]
GLOBAL = {"lighting", "blur", "jpeg"}
CASES = ("case1", "case2")             # stratified: i % 2


@dataclass
class Base:
    """Everything the generator needs about a known-good photo (from one frozen pipeline run)."""
    case: str
    image_path: str
    real: np.ndarray
    expected: dict[int, str]                 # base expected final status per visible part
    visible: list[int]
    structural: set[int]
    front: set[int]
    children: dict[int, list[int]]           # parts resting on each part
    masks: dict[int, tuple[tuple[int, int, int, int], np.ndarray]]   # located front face: (x, y, w, h), bool crop
    centers: dict[int, tuple[float, float]]  # centre of the part (convex hull of its face)
    thresholds: dict[int, float]
    tolerances: dict[int, float]
    rois: dict[int, tuple[int, int, int, int]]
    base_dxdy: dict[int, tuple[float, float]] = field(default_factory=dict)   # base residual (for shift error)
    registration: object = None
    symmetry: dict[int, str] = field(default_factory=dict)
    full: dict[int, tuple[tuple[int, int, int, int], np.ndarray]] = field(default_factory=dict)  # per stack root
    surface: np.ndarray | None = None        # parent label where the photo shows bare parent surface, else 0
    parent_map: np.ndarray | None = None     # parent label (box / plate) of every pixel, else 0


# ---------------------------------------------------------------- masks

def _put(shape, box_crop) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    (x, y, bw, bh), crop = box_crop
    m[y:y + bh, x:x + bw][crop] = 1
    return m


def _pack(m: np.ndarray):
    ys, xs = np.nonzero(m)
    x0, y0 = int(xs.min()), int(ys.min())
    return (x0, y0, int(xs.max() - x0 + 1), int(ys.max() - y0 + 1)), m[y0:ys.max() + 1, x0:xs.max() + 1].astype(bool)


def _full(base: Base, st: int, dilate: int = 0) -> np.ndarray:
    m = _put(base.real.shape, base.masks[st])
    if dilate:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return m


def _hull(m: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(m)
    out = np.zeros_like(m, np.uint8)
    if len(xs):
        cv2.fillConvexPoly(out, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
    return out


def _within(m: np.ndarray, r: float) -> np.ndarray:
    return cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5) <= r


def group_of(base: Base, st: int) -> list[int]:
    out, todo = [], [st]
    while todo:
        k = todo.pop()
        out.append(k)
        todo += [c for c in base.children.get(k, []) if c in base.visible]
    return out


def root_of(base: Base, st: int) -> int:
    """The bottom of the stack a part belongs to (a nut -> the washer it rests on)."""
    parent = {c: p for p, cs in base.children.items() for c in cs}
    while st in parent:
        st = parent[st]
    return st


def _group_mask(base: Base, parts: list[int], dilate: int = 0) -> np.ndarray:
    """The whole visible stack: the GrabCut mask of its root when known, else the convex hull of
    the faces (covers the washer under the nut: the washer's own face is only a crescent)."""
    root = root_of(base, parts[0])
    if root in base.full and set(parts) == set(group_of(base, root)):
        m = _put(base.real.shape, base.full[root])
    else:
        m = np.zeros(base.real.shape[:2], np.uint8)
        for k in parts:
            m |= _full(base, k)
        m = _hull(m)
    if dilate:
        m = _within(m, dilate).astype(np.uint8)
    return m


def stack_mask(base: Base, root: int, grow: float = 0.2) -> np.ndarray:
    """GrabCut segmentation of a stack (faces = sure foreground) kept within `grow` x its
    equivalent diameter around the faces' hull. Picks up hex bodies seen in perspective."""
    parts = group_of(base, root)
    h, w = base.real.shape[:2]
    face = np.zeros((h, w), np.uint8)
    for k in parts:
        face |= _full(base, k)
    hull = _hull(face)
    d = float(np.sqrt(4 * hull.sum() / np.pi))
    others = np.zeros_like(face)
    for k in base.visible:
        if k not in parts and k not in base.structural and k in base.masks:
            others |= _full(base, k)
    ys, xs = np.nonzero(hull)
    pad = int(0.6 * d)
    x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + pad), min(h, ys.max() + pad)
    gc = np.full((y1 - y0, x1 - x0), cv2.GC_BGD, np.uint8)
    dist = cv2.distanceTransform((1 - hull[y0:y1, x0:x1]).astype(np.uint8), cv2.DIST_L2, 5)
    gc[dist <= 0.5 * d] = cv2.GC_PR_BGD
    gc[dist <= 0.2 * d] = cv2.GC_PR_FGD
    core = cv2.erode(hull[y0:y1, x0:x1], np.ones((7, 7), np.uint8))
    gc[core > 0] = cv2.GC_FGD
    gc[(others[y0:y1, x0:x1] > 0) & (core == 0)] = cv2.GC_BGD
    cv2.setRNGSeed(0)
    cv2.grabCut(base.real[y0:y1, x0:x1], gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    _, lab = cv2.connectedComponents(fg)
    keep = np.isin(lab, np.unique(lab[core > 0])) & (lab > 0)
    out = np.zeros((h, w), np.uint8)
    out[y0:y1, x0:x1] = keep
    out = ((out > 0) & _within(hull, grow * d)).astype(np.uint8) | hull
    return _hull(out)


def complete_base(base: Base, wlabels: np.ndarray, parents: set[int]) -> Base:
    """Add full stack masks and the bare-surface map (needs the CAD labels warped into the photo)."""
    child = {c for cs in base.children.values() for c in cs}
    shape = base.real.shape
    anything = np.zeros(shape[:2], np.uint8)
    for k in base.visible:
        if k in base.structural or k not in base.masks:
            continue
        anything |= _full(base, k)
        if k in base.front and k not in child:
            base.full[k] = _pack(stack_mask(base, k))
    for k, bc in base.full.items():
        anything |= _put(shape, bc)
    # also every non-structural CAD region (side views, parts not visible enough to check, holes)
    other_parts = (wlabels > 0) & ~np.isin(wlabels, list(parents))
    busy = _within(anything | other_parts.astype(np.uint8), 15)
    surf = np.where(np.isin(wlabels, list(parents)) & ~busy, wlabels, 0).astype(np.uint8)
    base.surface = surf
    base.parent_map = np.where(np.isin(wlabels, list(parents)), wlabels, 0).astype(np.uint8)
    return base


# ---------------------------------------------------------------- image helpers

def _bbox(m: np.ndarray, margin: int, shape) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(m)
    h, w = shape[:2]
    return (max(0, xs.min() - margin), max(0, ys.min() - margin), min(w, xs.max() + margin + 1),
            min(h, ys.max() + margin + 1))


def inpaint(img: np.ndarray, m: np.ndarray, radius: int = 9) -> np.ndarray:
    """cv2.inpaint (Telea) on a crop around the mask: fallback when no bare surface patch fits."""
    out = img.copy()
    x0, y0, x1, y1 = _bbox(m, 3 * radius + 20, img.shape)
    out[y0:y1, x0:x1] = cv2.inpaint(img[y0:y1, x0:x1], m[y0:y1, x0:x1], radius, cv2.INPAINT_TELEA)
    return out


def fill_surface(base: Base, img: np.ndarray, hole: np.ndarray) -> tuple[np.ndarray, dict] | None:
    """Cover `hole` with a nearby patch of bare parent surface (same parent label, nothing on it).
    The patch's shading is matched to the hole's surroundings by a linear (plane) correction per
    channel, fitted on the ring around the hole; the edge is feathered. None if no patch fits."""
    if base.surface is None:
        return inpaint(img, hole), {"fill": "telea"}
    h, w = img.shape[:2]
    hd = _within(hole, 6)
    x0, y0, x1, y1 = _bbox(hd, 0, img.shape)
    size = max(x1 - x0, y1 - y0)
    ring = _within(hd, 0.3 * size) & ~hd
    labs = base.surface[ring]
    labs = labs[labs > 0]
    if len(labs) < 50:
        return None
    par = int(np.bincount(labs).argmax())
    ok_src = base.surface == par
    ry, rx = np.nonzero(ring & ok_src)
    hy, hx = np.nonzero(hd)
    if not len(ry):
        return None
    f = img.astype(np.float32)
    ref = f[ry, rx].mean(0)
    best = None
    for rad in (1.1, 1.4, 1.8, 2.3, 3.0):
        for ang in np.arange(0, 2 * np.pi, np.pi / 12):
            ox, oy = int(round(rad * size * np.cos(ang))), int(round(rad * size * np.sin(ang)))
            sy, sx = hy + oy, hx + ox
            if sy.min() < 0 or sx.min() < 0 or sy.max() >= h or sx.max() >= w or not ok_src[sy, sx].all():
                continue
            cost = float(np.linalg.norm(f[sy, sx].mean(0) - ref)) + 0.002 * rad * size
            if best is None or cost < best[0]:
                best = (cost, ox, oy)
    if best is None:
        return None
    _, ox, oy = best
    # plane correction: dst - src ~ a + b (x - xc) + c (y - yc) per channel, fitted on the band
    # right around the hole (same parent surface; includes the soft shadow the part cast there)
    pm = base.parent_map if base.parent_map is not None else base.surface
    ry, rx = np.nonzero(_within(hd, 16) & ~hd & (pm == par))
    ok = (ry + oy >= 0) & (ry + oy < h) & (rx + ox >= 0) & (rx + ox < w)
    ry, rx = ry[ok], rx[ok]
    ok = ok_src[ry + oy, rx + ox]
    ry, rx = ry[ok], rx[ok]
    if len(ry) < 50:
        return None
    xc, yc = hx.mean(), hy.mean()
    A = np.stack([np.ones(len(rx)), (rx - xc) / size, (ry - yc) / size], 1)
    coef, *_ = np.linalg.lstsq(A, f[ry, rx] - f[ry + oy, rx + ox], rcond=None)
    X0, Y0, X1, Y1 = _bbox(hd, 8, img.shape)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    if Y0 + oy < 0 or X0 + ox < 0 or Y1 + oy > h or X1 + ox > w:
        return None
    patch = f[Y0 + oy:Y1 + oy, X0 + ox:X1 + ox] + (coef[0] + np.multiply.outer((xx - xc) / size, coef[1])
                                                    + np.multiply.outer((yy - yc) / size, coef[2]))
    alpha = np.clip(cv2.GaussianBlur(hd[Y0:Y1, X0:X1].astype(np.float32), (0, 0), 4.0) * 1.6, 0, 1)
    alpha = np.maximum(alpha, hole[Y0:Y1, X0:X1].astype(np.float32))
    out = img.copy()
    out[Y0:Y1, X0:X1] = _blend(img[Y0:Y1, X0:X1], np.clip(patch, 0, 255).astype(np.uint8), alpha)
    return out, {"fill": "patch", "patch_offset": [ox, oy]}


def _blend(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[..., None].astype(np.float32)
    return np.clip(a * src.astype(np.float32) + (1 - a) * dst.astype(np.float32), 0, 255).astype(np.uint8)


def _shift_img(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    out[yd, xd] = a[ys, xs]
    return out


def _expect_shift(base: Base, parts: list[int], mag: float) -> dict[int, str]:
    out = {}
    for k in parts:
        thr = base.thresholds[k]
        out[k] = "SHIFTED" if mag > 1.15 * thr else ("OK" if mag < 0.85 * thr else "BORDERLINE")
    return out


def _expect_scale(base: Base, parts: list[int], s: float) -> dict[int, str]:
    out = {}
    for k in parts:
        tol = base.tolerances[k]
        d = abs(s - 1)
        out[k] = "WRONG_SIZE" if d > tol + 0.03 else ("OK" if d < tol - 0.03 else "BORDERLINE")
    return out


def _fits(base: Base, parts: list[int], dx: int, dy: int) -> bool:
    """The moved parts must stay inside their own padded ROI (the search window)."""
    for k in parts:
        (x, y, w, h), _ = base.masks[k]
        x0, y0, x1, y1 = base.rois[k]
        if not (x0 <= x + dx and x + w + dx <= x1 and y0 <= y + dy and y + h + dy <= y1):
            return False
    return True


def _stack_center(base: Base, root: int) -> tuple[float, float]:
    ys, xs = np.nonzero(_group_mask(base, group_of(base, root)))
    return float(xs.mean()), float(ys.mean())


# ---------- generators: (rng, base, target) -> (image, params, expected overrides) or None ----------

def g_remove(rng, base, t):
    parts = group_of(base, t)
    r = fill_surface(base, base.real, _group_mask(base, parts, 4))
    if r is None:
        return None
    img, info = r
    return img, {"parts": parts, **info}, {k: "MISSING" for k in parts}


def _move(base, parts, dx, dy):
    gm = _group_mask(base, parts)
    r = fill_surface(base, base.real, _within(gm, 8).astype(np.uint8))
    if r is None:
        return None
    bg, info = r
    alpha = cv2.GaussianBlur(_within(gm, 2).astype(np.float32), (0, 0), 1.5)
    return _blend(bg, _shift_img(base.real, dx, dy), _shift_img(alpha, dx, dy)), info


def _g_shift(rng, base, t, lo, hi):
    # a mislocated part moves with its whole stack (wrong hole position): a nut never leaves its washer
    parts = group_of(base, root_of(base, t))
    thrs = [base.thresholds[k] for k in parts]
    thr = min(thrs) if hi < 1 else max(thrs)      # sub: below every part's threshold; above: above every one
    for _ in range(30):
        mag = rng.uniform(lo, hi) * thr
        ang = rng.uniform(0, 2 * np.pi)
        dx, dy = int(round(mag * np.cos(ang))), int(round(mag * np.sin(ang)))
        if _fits(base, parts, dx, dy):
            mv = _move(base, parts, dx, dy)
            if mv is None:
                return None
            img, info = mv
            mag = float(np.hypot(dx, dy))
            return img, {"parts": parts, "dx": dx, "dy": dy, "shift_px": round(mag, 1), "ratio": round(mag / thr, 2),
                         **info}, _expect_shift(base, parts, mag)
    return None


def g_shift_sub(rng, base, t):
    return _g_shift(rng, base, t, 0.25, 0.6)


def g_shift_above(rng, base, t):
    return _g_shift(rng, base, t, 1.4, 2.0)


def g_scale(rng, base, t):
    parts = group_of(base, t)                      # t is a stack root (candidates)
    s = 1.0
    while abs(s - 1) < 0.02:
        s = float(rng.uniform(0.8, 1.2))
    s = round(s, 3)
    c = _stack_center(base, t)
    gm = _group_mask(base, parts)
    r = fill_surface(base, base.real, _within(gm, 8).astype(np.uint8))
    if r is None:
        return None
    bg, info = r
    M = cv2.getRotationMatrix2D(c, 0, s)
    h, w = gm.shape
    src = cv2.warpAffine(base.real, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    al = cv2.warpAffine(cv2.GaussianBlur(_within(gm, 2).astype(np.float32), (0, 0), 1.5), M, (w, h),
                        flags=cv2.INTER_LINEAR)
    return _blend(bg, src, al), {"parts": parts, "scale": s, **info}, _expect_scale(base, parts, s)


def g_scribble(rng, base, t):
    m = _full(base, t)
    area = int(m.sum())
    x0, y0, x1, y1 = _bbox(m, 0, m.shape)
    layer = base.real.copy()
    drawn = np.zeros_like(m)
    n = 0
    while n < 12 and (drawn & m).sum() < 0.12 * area:
        k = int(rng.integers(3, 6))
        pts = np.stack([rng.integers(x0, x1, k), rng.integers(y0, y1, k)], 1).astype(np.int32)
        col = tuple(int(v) for v in (rng.integers(10, 70, 3) if rng.random() < 0.5 else rng.integers(0, 256, 3)))
        th = int(rng.integers(3, 9))
        cv2.polylines(layer, [pts], False, col, th, cv2.LINE_AA)
        cv2.polylines(drawn, [pts], False, 1, th, cv2.LINE_AA)
        n += 1
    keep = cv2.dilate(m, np.ones((7, 7), np.uint8)).astype(bool)
    img = base.real.copy()
    img[keep] = layer[keep]
    return img, {"strokes": n, "coverage": round(float((drawn & m).sum()) / area, 2)}, {t: "ANOMALY"}


def g_rotate180(rng, base, t):
    """Turn a hex part's front face by 180 deg about its centre (np.rot90 twice: no resampling).
    A projected regular hexagon is centrally symmetric, so the face outline maps onto itself and
    the hex body stays consistent: a nut turned by half a revolution. 90 deg cannot be done
    without resampling or a face that no longer matches its own body."""
    m = _full(base, t)
    ys, xs = np.nonzero(m)
    cx, cy = int(round(xs.mean())), int(round(ys.mean()))
    R = int(np.ceil(np.hypot(xs - cx, ys - cy).max())) + 2
    h, w = m.shape
    if cx - R < 0 or cy - R < 0 or cx + R + 1 > w or cy + R + 1 > h:
        return None
    img = base.real.copy()
    sq = img[cy - R:cy + R + 1, cx - R:cx + R + 1]
    face = m[cy - R:cy + R + 1, cx - R:cx + R + 1].astype(bool)
    keep = face & np.rot90(face, 2)                      # where the face covers itself after the turn
    sq[keep] = np.rot90(sq, 2)[keep]
    return img, {"parts": [t], "k90": 2, "self_overlap": round(float(keep.sum() / face.sum()), 3)}, {}


def g_lighting(rng, base, t):
    g, gamma, grad = float(rng.uniform(0.75, 1.25)), float(rng.uniform(0.8, 1.25)), float(rng.uniform(-0.15, 0.15))
    h, w = base.real.shape[:2]
    a = rng.uniform(0, 2 * np.pi)
    ramp = ((np.cos(a) * (np.arange(w)[None, :] / w - 0.5) + np.sin(a) * (np.arange(h)[:, None] / h - 0.5)) * 2 * grad
            + 1.0).astype(np.float32)
    f = (base.real.astype(np.float32) / 255.0) ** gamma * g * ramp[..., None]
    return np.clip(f * 255, 0, 255).astype(np.uint8), {"gain": round(g, 2), "gamma": round(gamma, 2),
                                                        "gradient": round(grad, 2)}, {}


def g_blur(rng, base, t):
    s = float(rng.uniform(0.8, 2.0))
    return cv2.GaussianBlur(base.real, (0, 0), s), {"sigma": round(s, 2)}, {}


def g_jpeg(rng, base, t):
    q = int(rng.integers(25, 61))
    ok, buf = cv2.imencode(".jpg", base.real, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), {"quality": q}, {}


GEN = {"remove": g_remove, "shift_sub": g_shift_sub, "shift_above": g_shift_above, "scale": g_scale,
       "scribble": g_scribble, "rotate180": g_rotate180, "lighting": g_lighting, "blur": g_blur, "jpeg": g_jpeg}


def candidates(base: Base, kind: str) -> list[int]:
    ok = [k for k in base.visible if k not in base.structural and base.expected.get(k) in OK_CLASS]
    child = {c for cs in base.children.values() for c in cs}
    front_ok = [k for k in ok if k in base.front]
    if kind in ("shift_sub", "shift_above"):     # any front part: its whole stack moves
        return front_ok
    if kind in ("remove", "scale"):              # whole front stacks only
        return [k for k in front_ok if k not in child and all(c in ok for c in group_of(base, k))]
    if kind == "rotate180":                      # hex front faces
        return [k for k in front_ok if base.symmetry.get(k) == "hex"]
    return ok


def _pick(rng, items):
    names, w = zip(*items)
    w = np.asarray(w, float)
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def make_sample(bases: dict[str, Base], seed: int, i: int):
    """(image, spec). spec["expected"] covers every visible part of the base photo."""
    rng = np.random.default_rng([seed, i])
    case = CASES[i % len(CASES)]
    base = bases[case]
    for _ in range(50):
        kind = _pick(rng, TYPES)
        cand = candidates(base, kind)
        if not cand and kind not in GLOBAL:
            continue
        t = int(rng.choice(cand)) if cand else None
        out = GEN[kind](rng, base, t)
        if out is None:
            continue
        img, params, over = out
        expected = {**base.expected, **over}
        spec = {"index": i, "seed": seed, "case": case, "type": kind, "target": None if kind in GLOBAL else t,
                "params": params, "local": kind not in GLOBAL, "defect": bool(over),
                "expected": {str(k): v for k, v in expected.items()}}
        return img, spec
    raise RuntimeError(f"could not generate sample {i}")
