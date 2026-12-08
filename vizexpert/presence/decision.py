"""Phase 3 decision: MISSING / ANOMALY / PRESENT / UNCERTAIN per verifiable part.

Order (first rule that fires wins):
  0. structural part (box / plate)                      -> PRESENT (registration passed)
  1. S0 emptiness >= t_empty                            -> MISSING  (looks like bare surface)
  2. hole signature AND S1 < hole_max_match            -> MISSING  (empty bolt hole)
  3. fused match = min over available signals of clip((S - lo) / (hi - lo), 0, 1), with
     S1 (t_lo, t_hi) and S2 peer appearance (s2_lo, s2_hi); `anomaly_signals` picks them
     (frozen v2: S2 only; a part without peers is then PRESENT):
       fused >= 1 (every signal at or above its hi)     -> PRESENT
       fused <= 0 (some signal at or below its lo)      -> ANOMALY
       otherwise                                        -> UNCERTAIN
  4. S4 (reference photo given): PRESENT or UNCERTAIN with change >= t_change -> ANOMALY
     (escalation only: S4 never produces MISSING, PRESENT or OK, and never touches MISSING)
  5. consistency: a part PRESENT while the part it rests on is MISSING -> UNCERTAIN

Taking the minimum means one signal that clearly says "this does not look right" is
enough; S2 is used only when the part has enough peers (else S1 decides alone).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from vizexpert.parts.roi import PartROI
from vizexpert.presence.signals import PartSignals

PRESENT, MISSING, ANOMALY, UNCERTAIN, NOT_VISIBLE = "PRESENT", "MISSING", "ANOMALY", "UNCERTAIN", "NOT_VISIBLE"


@dataclass
class PartDecision:
    stencil: int
    name: str
    status: str
    reason: str
    fused: float | None = None
    signals: PartSignals | None = None
    rests_on: int | None = None
    trace: list[str] = field(default_factory=list)


def _norm(v: float, lo: float, hi: float) -> float:
    return float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.0, 1.0))


def fused_match(s: PartSignals, cfg: dict) -> float:
    """min over the appearance signals in `anomaly_signals` (v1: S1 and S2; v2: S2 only, S1 then
    serves only the hole rule). NaN when none is available (v2: a part without peers)."""
    use = cfg.get("anomaly_signals", ["s1", "s2"])
    m = []
    if "s1" in use:
        m.append(_norm(s.s1, cfg["t_lo"], cfg["t_hi"]))
    if "s2" in use and s.s2 is not None and np.isfinite(s.s2):
        m.append(_norm(s.s2, cfg["s2_lo"], cfg["s2_hi"]))
    return float(min(m)) if m else float("nan")


def decide(s: PartSignals, cfg: dict) -> tuple[str, str, float]:
    """CAD-only decision (rules 0-3)."""
    fused = fused_match(s, cfg)
    s2txt = f", S2 {s.s2:.2f}" if s.s2 is not None and np.isfinite(s.s2) else ""
    if s.structural:
        return PRESENT, "structural part (box / plate): present when registration passes", fused
    if s.s0_valid and s.s0 >= cfg["t_empty"]:
        return MISSING, f"region looks like bare surface (S0 {s.s0:.2f} >= {cfg['t_empty']})", fused
    if s.hole and s.s1 < cfg["hole_max_match"]:
        return MISSING, f"empty hole ({s.hole_detail}) and low edge match (S1 {s.s1:.2f})", fused
    if not np.isfinite(fused):
        return PRESENT, "occupied (not bare surface, no hole); no appearance check: fewer than 2 peers", fused
    if fused >= 1.0:
        return PRESENT, f"matches (S1 {s.s1:.2f}{s2txt})", fused
    if fused <= 0.0:
        return ANOMALY, f"occupied but does not match (S1 {s.s1:.2f}{s2txt})", fused
    return UNCERTAIN, f"borderline match (S1 {s.s1:.2f}{s2txt}, fused {fused:.2f})", fused


def rests_on_map(rois: list[PartROI], structural: set[int], min_overlap: float = 0.5) -> dict[int, int]:
    """Part A rests on part B when most of A's footprint (convex hull) lies inside B's
    footprint and B's is larger (e.g. a nut on its washer). Structural parts are excluded."""
    filled = {}
    for r in rois:
        if not r.visible or r.stencil in structural:
            continue
        # footprint = convex hull: a washer whose visible part is an open "C" around its nut
        # (the nut overlaps the rim) still covers the nut
        m = r.mask.astype(np.uint8)
        f = np.zeros_like(m)
        pts = cv2.findNonZero(m)
        if pts is not None:
            cv2.fillConvexPoly(f, cv2.convexHull(pts), 1)
        filled[r.stencil] = (r.bbox, f.astype(bool))
    out = {}
    for a, (ba, fa) in filled.items():
        best = None
        for b, (bb, fb) in filled.items():
            if a == b or fb.sum() <= fa.sum():
                continue
            ax, ay, aw, ah = ba
            bx, by, bw, bh = bb
            x0, y0, x1, y1 = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
            if x1 <= x0 or y1 <= y0:
                continue
            inter = (fa[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & fb[y0 - by:y1 - by, x0 - bx:x1 - bx]).sum()
            frac = inter / max(fa.sum(), 1)
            if frac >= min_overlap and (best is None or frac > best[0]):
                best = (frac, b)
        if best:
            out[a] = best[1]
    return out


def assess(rois: list[PartROI], signals: dict[int, PartSignals], cfg: dict, use_reference: bool) -> list[PartDecision]:
    """Decisions for every part (NOT_VISIBLE included). `use_reference` enables S4 escalation."""
    out: dict[int, PartDecision] = {}
    structural = {k for k, s in signals.items() if s.structural}
    rests = rests_on_map(rois, structural)
    for r in rois:
        if not r.visible:
            out[r.stencil] = PartDecision(r.stencil, r.name, NOT_VISIBLE, r.reason)
            continue
        s = signals[r.stencil]
        status, reason, fused = decide(s, cfg)
        d = PartDecision(r.stencil, r.name, status, reason, fused, s, rests.get(r.stencil), [f"cad: {status}"])
        if use_reference and s.s4 is not None and np.isfinite(s.s4) and status in (PRESENT, UNCERTAIN) \
                and s.s4 >= cfg["t_change"]:
            d.status = ANOMALY
            d.reason = f"changed vs reference photo (S4 {s.s4:.2f} >= {cfg['t_change']}); CAD check: {reason}"
            d.trace.append(f"S4 escalation: {status} -> ANOMALY")
        out[r.stencil] = d
    for a, b in rests.items():
        if out[a].status == PRESENT and out[b].status == MISSING:
            out[a].status = UNCERTAIN
            out[a].reason = f"present, but the part it rests on ({b}) is MISSING: review"
            out[a].trace.append("consistency: PRESENT -> UNCERTAIN")
    return [out[r.stencil] for r in rois]
