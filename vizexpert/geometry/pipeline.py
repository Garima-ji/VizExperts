"""Phase 4 per photo: locate every present part, fit the front-face parallax, judge location / size."""

from __future__ import annotations

from vizexpert.geometry.locate import PartLocation, locate_part
from vizexpert.geometry.measure import fit_parallax, judge, mm_per_px
from vizexpert.parts.roi import PartROI
from vizexpert.presence.decision import rests_on_map
from vizexpert.presence.signals import PhotoContext

LOCATABLE = {"PRESENT", "ANOMALY", "UNCERTAIN"}      # MISSING parts are not searched for


def locate_all(ctx: PhotoContext, rois: list[PartROI], cfg: dict, phase3: dict[int, str] | None = None
               ) -> dict[int, PartLocation]:
    """Pass 1 locates every part around its CAD position. Pass 2 re-searches front-face parts
    around the parallax field fitted on pass 1, and a part resting on another (a nut on its
    washer) around where its parent was found. The ROI-wide ("far") search is cached; a far
    pose still wins when it is clearly better (`shift_evidence_px`)."""
    rests = rests_on_map(rois, ctx.parents)
    kids: dict[int, set[int]] = {}
    for child, parent in rests.items():
        kids.setdefault(parent, set()).add(child)
    todo = [r for r in rois if r.visible and r.stencil not in ctx.parents
            and (phase3 is None or phase3.get(r.stencil) in LOCATABLE)]
    cache: dict = {}

    def one(r, prior=(0.0, 0.0)):
        return locate_part(r, ctx.gray, ctx.wlabels, ctx.parents, kids.get(r.stencil, set()), cfg["locate"],
                           cfg["registration"], prior, cache)

    out = {r.stencil: loc for r in todo if (loc := one(r)) is not None}
    front = list((cfg.get("front_face") or {}).get("stencils") or [])
    st = cfg["status"]
    good = {k: v for k, v in out.items() if (phase3 is None or phase3.get(k) == "PRESENT")
            and v.match_conf >= st["conf_min"] and not v.scale_at_limit}
    model = fit_parallax(good, front, st)
    if model.kind != "none":
        # parents (washers) first, around the parallax prediction; a part resting on another
        # (a nut on its washer) is then searched around where its parent was found
        order = sorted((r for r in todo if r.stencil in front), key=lambda r: r.stencil in rests)
        for r in order:
            par = rests.get(r.stencil)
            if par in out and par in front and out[par].match_conf >= st["conf_min"] and not out[par].scale_at_limit:
                prior = (out[par].dx, out[par].dy)
            else:
                prior = model.predict(*r.centroid)
            loc = one(r, prior)
            if loc is not None:
                out[r.stencil] = loc
    return out


def location(rois: list[PartROI], locs: dict[int, PartLocation], phase3: dict[int, str], rmse: float, cfg: dict,
             structural: set[int], mmpp: float | None = None) -> dict:
    """Judge every visible part given its Phase 3 status. The parallax field is fitted on front-face
    parts that Phase 3 called PRESENT and whose match is trustworthy; `mmpp` overrides the scale
    measured in this photo (e.g. from the case's reference photo)."""
    st = cfg["status"]
    front = list((cfg.get("front_face") or {}).get("stencils") or [])
    good = {k: v for k, v in locs.items() if phase3.get(k) == "PRESENT" and v.match_conf >= st["conf_min"]
            and not v.scale_at_limit}
    model = fit_parallax(good, front, st)
    by = {r.stencil: r for r in rois}
    sc = cfg.get("scale") or {}
    m, meas = mm_per_px(by, good, list(sc.get("reference_stencils") or []), float(sc.get("across_flats_mm") or 0))
    use_mm = mmpp if mmpp is not None else m
    results = []
    for r in rois:
        if not r.visible or r.stencil not in phase3:
            continue
        loc = locs.get(r.stencil) if phase3[r.stencil] in LOCATABLE else None
        results.append(judge(r, phase3[r.stencil], loc, r.stencil in front, model, rmse, use_mm, st,
                             r.stencil in structural))
    return {"results": results, "model": model, "mm_per_px": m, "af_px": meas, "mm_per_px_used": use_mm}
