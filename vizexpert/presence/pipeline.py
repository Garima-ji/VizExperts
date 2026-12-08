"""Phase 3 entry point: signals + decisions for one registered photo."""

from __future__ import annotations

import numpy as np

from vizexpert.parts.roi import PartROI
from vizexpert.presence.decision import MISSING, PartDecision, assess, decide, rests_on_map
from vizexpert.presence.signals import build_context, part_signals, preblur


def presence(real_bgr: np.ndarray, labels: np.ndarray, H: np.ndarray, rois: list[PartROI], cfg: dict,
             reference: tuple[np.ndarray, np.ndarray] | None = None, s2_model=None,
             cad_bgr: np.ndarray | None = None) -> dict:
    """Run S0 / S1 / (S2) / (S4) and decide every part, in CAD-only and (if a reference
    photo + its H are given) with-reference mode. Signals are computed once.

    Returns {"cad_only": [PartDecision], "with_reference": [PartDecision] | None,
             "ctx": PhotoContext} (the context is reused by Phase 4).
    """
    pcfg = cfg["presence"]
    blur = float(pcfg.get("signal_preblur_sigma", 0.0))
    ctx = build_context(real_bgr, labels, H, cfg["registration"], blur)
    if reference is not None and blur > 0:
        reference = (preblur(reference[0], blur), reference[1])     # S4 compares like with like
    signals = {}
    for r in rois:
        if r.visible:
            signals[r.stencil] = part_signals(r, ctx, pcfg, reference)
    if s2_model is not None and cad_bgr is not None:
        # parts already MISSING by S0 / hole are nobody's peer (they would drag peers down)
        missing = {k for k, s in signals.items() if decide(s, pcfg)[0] == MISSING}
        structural = {k for k, s in signals.items() if s.structural}
        app = s2_model.score_photo(rois, ctx, cad_bgr, signals, missing, rests_on_map(rois, structural))
        for k, a in app.items():
            s = signals[k]
            s.s2 = a["s2_peer"] if np.isfinite(a["s2_peer"]) else None
            s.extra.update({"s2_cad": a["s2_cad"], "s2_peers": a["peers"], "s2_peer_sims": a["peer_sims"]})
    return {"cad_only": assess(rois, signals, pcfg, use_reference=False),
            "with_reference": assess(rois, signals, pcfg, use_reference=True) if reference is not None else None,
            "ctx": ctx}


def decisions_table(decisions: list[PartDecision]) -> list[dict]:
    rows = []
    for d in decisions:
        s = d.signals
        num = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)
        rows.append({"stencil": d.stencil, "name": d.name, "status": d.status, "reason": d.reason,
                     "fused": num(d.fused) if d.fused is not None else None,
                     "s0": num(s.s0) if s and s.s0_valid else None, "hole": bool(s.hole) if s else None,
                     "s1": num(s.s1) if s else None, "s2": num(s.s2) if s and s.s2 is not None else None,
                     "s2_cad": num(s.extra.get("s2_cad")) if s and "s2_cad" in s.extra else None,
                     "s4": num(s.s4) if s and s.s4 is not None else None,
                     "offset_px": list(s.offset) if s else None, "rests_on": d.rests_on})
    return rows
