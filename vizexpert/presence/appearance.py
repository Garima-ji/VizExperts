"""S2: DINOv2 appearance signals (CAD-only; no reference photo needed).

For each verifiable part, a DINOv2 ViT-S/14 embedding is the mean of the patch features
that fall inside the part's own region (crop resized to 224 x 224, 16 x 16 patches).

  s2_cad   cosine(real part, CAD render of the part), with the CAD render warped into the
           photo's frame; normalised against the bare surface around the part:
           (cos(real, cad) - cos(ring, cad)) / (1 - cos(ring, cad)).
  s2_peer  how much the part looks like its "peers" in the same photo: the other parts whose
           CAD renders look alike (cosine of CAD embeddings >= peer_min_cad_sim, so same
           type AND same view; a side-view nut is not a peer of a front-view nut). Score =
           mean of the upper half of the cosines to the peers' real embeddings (robust to a
           defective peer; needs >= peer_min_count peers). Parts already MISSING are nobody's
           peer, and parts resting on a part are painted out of its crop before embedding.

The CAD render and the photo differ a lot in colour and texture, so s2_cad is weak on
its own; s2_peer catches a part that differs from the other parts of its kind.
"""

from __future__ import annotations

import cv2
import numpy as np

from vizexpert.parts.roi import PartROI
from vizexpert.presence.signals import PhotoContext, _disk

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def resolve_device(pref: str = "auto") -> str:
    import torch
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    return "cpu"


class DinoV2Appearance:
    def __init__(self, cfg: dict, device: str = "auto"):
        import torch
        self.torch = torch
        self.cfg = cfg
        self.device = resolve_device(device)
        self.model = torch.hub.load("facebookresearch/dinov2", cfg.get("s2_model", "dinov2_vits14"))
        self.model.eval().to(self.device)
        torch.set_num_threads(max(1, int(cfg.get("s2_threads", 0)) or torch.get_num_threads()))
        self.size = 224
        self.grid = self.size // 14

    # ---- embeddings ----
    def _prep(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(crop_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((rgb - MEAN) / STD).transpose(2, 0, 1)

    def embed(self, crops: list[np.ndarray], masks: list[np.ndarray]) -> np.ndarray:
        """Masked mean patch embedding per crop (L2-normalised). Rows of NaN when a mask is empty."""
        out = np.full((len(crops), self.model.embed_dim), np.nan, np.float32)
        if not crops:
            return out
        torch = self.torch
        x = torch.from_numpy(np.stack([self._prep(c) for c in crops])).to(self.device)
        feats = []
        with torch.inference_mode():
            for i in range(0, len(x), 16):
                feats.append(self.model.forward_features(x[i:i + 16])["x_norm_patchtokens"].cpu().numpy())
        feats = np.concatenate(feats)                              # N x 256 x D
        for i, m in enumerate(masks):
            g = cv2.resize(m.astype(np.float32), (self.grid, self.grid), interpolation=cv2.INTER_AREA).ravel()
            w = g >= 0.5
            if not w.any():
                w = g >= max(g.max() * 0.5, 1e-6)
            if not w.any():
                continue
            v = feats[i][w].mean(0)
            out[i] = v / (np.linalg.norm(v) + 1e-9)
        return out

    # ---- per photo ----
    def score_photo(self, rois: list[PartROI], ctx: PhotoContext, cad_bgr: np.ndarray, signals: dict,
                    exclude_peers: set[int] = frozenset(), rests_on: dict[int, int] | None = None) -> dict:
        """{stencil: {"s2_cad", "s2_peer", "peers", "cad_raw", "bare"}} for every visible part.

        `exclude_peers`: parts already decided MISSING; they are nobody's peer.
        `rests_on`: {child: parent}; a child's region (at the child's own local offset) is
        removed from its parent's region, so e.g. a washer is judged on the washer only.
        """
        cfg = self.cfg
        children: dict[int, list[PartROI]] = {}
        by_st = {r.stencil: r for r in rois}
        for c, par in (rests_on or {}).items():
            children.setdefault(par, []).append(by_st[c])
        h, w = ctx.bgr.shape[:2]
        photo = ctx.signal_bgr
        cad_in_photo = cv2.warpPerspective(cad_bgr, ctx.H, (w, h), flags=cv2.INTER_LINEAR)
        vis = [r for r in rois if r.visible]
        real_c, real_m, cad_c, cad_m, ring_c, ring_m = [], [], [], [], [], []
        for r in vis:
            dx, dy = signals[r.stencil].offset if r.stencil in signals else (0, 0)
            x, y, bw, bh = r.bbox
            m = int(max(6, cfg["s2_crop_margin"] * max(bw, bh)))
            box = (x - m, y - m, x + bw + m, y + bh + m)
            # real: part region moved by the local offset found by S1
            crop = _crop(photo, box, (dx, dy))
            rm = _mask_in_box(r, box)
            cut = np.zeros_like(rm)
            for ch in children.get(r.stencil, []):
                cdx, cdy = signals[ch.stencil].offset if ch.stencil in signals else (0, 0)
                cm = _mask_in_box(ch, box, (cdx - dx, cdy - dy))
                if cfg.get("s2_child_sweep", False):
                    # v2: the child is a prism standing on the part. Its base sits where the part is
                    # (crop frame: no shift), its top face where S1 found it; the side faces seen in
                    # perspective fill the hull of both. Cutting only the top face left the nut's
                    # sides in the washer's crop (washer 5 / part 6: the largest parallax)
                    cm = _hull_mask(cm | _mask_in_box(ch, box, (0, 0)))
                cut |= cv2.dilate(cm.astype(np.uint8), _disk(int(cfg["s2_child_margin_px"]))).astype(bool)
            rm &= ~cut
            if cut.any() and rm.any():
                # ViT patch features see the whole crop (attention), so masking the child out of
                # the mean is not enough: paint it over with the part's own median colour.
                crop[cut] = np.median(crop[rm], axis=0).astype(np.uint8)
            real_c.append(crop)
            real_m.append(rm)
            # CAD render warped into the photo, at the expected (unshifted) position
            cad_c.append(_crop(cad_in_photo, box, (0, 0)))
            cad_m.append(_mask_in_box(r, box))
            # bare surface ring around the part (parent labels only), in a larger box
            ring_box, ring_mask = _ring(r, ctx, (dx, dy), cfg)
            ring_c.append(_crop(photo, ring_box, (0, 0)))
            ring_m.append(ring_mask)
        e_real = self.embed(real_c, real_m)
        e_cad = self.embed(cad_c, cad_m)
        e_ring = self.embed(ring_c, ring_m)
        out = {}
        cad_sim = e_cad @ e_cad.T
        for i, r in enumerate(vis):
            raw = float(e_real[i] @ e_cad[i])
            bare = float(e_ring[i] @ e_cad[i]) if np.isfinite(e_ring[i]).all() else np.nan
            s2_cad = (raw - bare) / max(1e-6, 1 - bare) if np.isfinite(bare) else np.nan
            peers = [j for j in range(len(vis)) if j != i and np.isfinite(cad_sim[i, j])
                     and cad_sim[i, j] >= cfg["peer_min_cad_sim"] and vis[j].stencil not in ctx.parents
                     and vis[i].stencil not in ctx.parents and vis[j].stencil not in exclude_peers
                     and np.isfinite(e_real[j]).all()]
            sims = [float(e_real[i] @ e_real[j]) for j in peers]
            # mean of the upper half of the peer similarities: robust to up to half the peers
            # being defective themselves, while a part unlike all its peers still scores low
            if len(sims) >= cfg["peer_min_count"]:
                top = sorted(sims, reverse=True)[:int(np.ceil(len(sims) / 2))]
                s2_peer = float(np.mean(top))
            else:
                s2_peer = np.nan
            out[r.stencil] = {"s2_cad": float(s2_cad), "s2_peer": s2_peer, "cad_raw": raw, "bare": bare,
                              "peers": [vis[j].stencil for j in peers], "peer_sims": [round(s, 3) for s in sims]}
        return out


def _hull_mask(m: np.ndarray) -> np.ndarray:
    pts = cv2.findNonZero(m.astype(np.uint8))
    out = np.zeros(m.shape, np.uint8)
    if pts is not None:
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out.astype(bool)


def _crop(img: np.ndarray, box, shift) -> np.ndarray:
    x0, y0, x1, y1 = box
    dx, dy = shift
    h, w = img.shape[:2]
    X0, Y0, X1, Y1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
    out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, X0), max(0, Y0), min(w, X1), min(h, Y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = img[sy0:sy1, sx0:sx1]
    return out


def _mask_in_box(r: PartROI, box, shift=(0, 0)) -> np.ndarray:
    """Part mask placed in a box's frame (optionally shifted), clipped to the box."""
    x0, y0, x1, y1 = box
    m = np.zeros((y1 - y0, x1 - x0), bool)
    x, y, bw, bh = r.bbox
    ox, oy = x - x0 + shift[0], y - y0 + shift[1]
    sx0, sy0, sx1, sy1 = max(0, ox), max(0, oy), min(x1 - x0, ox + bw), min(y1 - y0, oy + bh)
    if sx1 > sx0 and sy1 > sy0:
        m[sy0:sy1, sx0:sx1] = r.mask[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox]
    return m


def _ring(r: PartROI, ctx: PhotoContext, shift, cfg: dict):
    """Bare parent surface around the part: box twice the part size, mask = parent labels
    outside the (dilated) part and other parts."""
    x, y, bw, bh = r.bbox
    side = max(bw, bh)
    cx, cy = x + bw // 2 + shift[0], y + bh // 2 + shift[1]
    box = (cx - side, cy - side, cx + side, cy + side)
    x0, y0, x1, y1 = box
    H, W = ctx.wlabels.shape
    wl = np.zeros((y1 - y0, x1 - x0), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        wl[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = ctx.wlabels[sy0:sy1, sx0:sx1]
    parent = np.isin(wl, list(ctx.parents))
    others = cv2.dilate(((wl > 0) & ~parent).astype(np.uint8), _disk(int(cfg["ring_exclude_px"]) + 10)).astype(bool)
    return box, parent & ~others
