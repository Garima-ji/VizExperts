"""End-to-end pipeline for one photo: registration -> part regions -> presence (Phase 3) ->
location & size (Phase 4). Used by the CLI (run.py), the notebook and the app.

    pipe = Pipeline(cfg)                     # loads DINOv2 once (if enabled and installed)
    res = pipe.run(case, "photo.png", reference="good.png")
    write_report(res, "outputs/run/photo")   # vizexpert.report.writer
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vizexpert.geometry.measure import LocationResult
from vizexpert.geometry.pipeline import locate_all, location
from vizexpert.io.loader import CaseData, read_image
from vizexpert.parts.roi import PartROI, project_parts
from vizexpert.parts.spec import VisibilityResult, compute_part_specs
from vizexpert.presence.decision import PartDecision
from vizexpert.presence.pipeline import presence
from vizexpert.registration.rotation import upright_view
from vizexpert.registration.cache import register_cached
from vizexpert.registration.register import GATE_FAIL, RegistrationResult

CAD_ONLY, WITH_REFERENCE = "cad_only", "with_reference"


@dataclass
class PipelineResult:
    case: CaseData
    cfg: dict
    image_path: Path
    real_bgr: np.ndarray
    reference_path: Path | None
    registration: RegistrationResult
    registration_cached: bool
    visibility: VisibilityResult
    rois: list[PartROI] = field(default_factory=list)
    presence: dict[str, list[PartDecision] | None] = field(default_factory=dict)
    location: dict[str, dict] = field(default_factory=dict)          # mode -> location() output
    locations: dict = field(default_factory=dict)                     # stencil -> PartLocation
    timings: dict[str, float] = field(default_factory=dict)
    s2_used: bool = False
    ctx: object | None = None                                        # PhotoContext the signals / locator used
    analysis_H: np.ndarray | None = None                             # CAD -> real_bgr (upright frame)

    @property
    def ok(self) -> bool:
        return self.registration.gate != GATE_FAIL

    @property
    def mode(self) -> str:
        """The mode whose statuses are reported: with the reference photo when one was given."""
        return WITH_REFERENCE if self.presence.get(WITH_REFERENCE) is not None else CAD_ONLY

    def results(self, mode: str | None = None) -> list[LocationResult]:
        return self.location[mode or self.mode]["results"] if self.ok else []


def load_s2(pcfg: dict):
    """DINOv2 peer-appearance scorer, or None if disabled / torch not installed."""
    if not pcfg.get("s2_enabled", True):
        return None
    try:
        from vizexpert.presence.appearance import DinoV2Appearance
        return DinoV2Appearance(pcfg)
    except ImportError:
        return None


class Pipeline:
    def __init__(self, cfg: dict, s2_model="auto", cache_dir: str | Path | None = None):
        self.cfg = cfg
        self.s2 = load_s2(cfg["presence"]) if s2_model == "auto" else s2_model
        self.cache_dir = cache_dir

    def register(self, case: CaseData, real_bgr: np.ndarray) -> tuple[RegistrationResult, bool]:
        return register_cached(case.cad_bgr, case.labels, real_bgr, self.cfg["registration"], self.cache_dir)

    def run(self, case: CaseData, image: str | Path | np.ndarray, reference: str | Path | None = None,
            registration: RegistrationResult | None = None, name: str | None = None) -> PipelineResult:
        """`image`: a path or an already-loaded BGR array (then `name` labels it). `registration`:
        reuse a known result instead of registering (used by the synthetic evaluation for local
        edits of a photo whose registration is known)."""
        cfg = self.cfg
        t = {}
        t0 = time.perf_counter()
        if isinstance(image, np.ndarray):
            real, image = image, Path(name or "image.png")
        else:
            real, _ = read_image(image)
        vis = compute_part_specs(case.labels, case.parts, cfg["visibility"])
        reg, cached = (registration, True) if registration is not None else self.register(case, real)
        t["registration"] = time.perf_counter() - t0
        # a photo taken with the camera rotated is analysed turned upright (the frame the frozen
        # detector was built on); identity for upright photos
        real, H = upright_view(real, reg)
        res = PipelineResult(case, cfg, Path(image), real, Path(reference) if reference else None, reg, cached, vis,
                             s2_used=self.s2 is not None, analysis_H=H)
        if not res.ok:
            t["total"] = time.perf_counter() - t0
            res.timings = t
            return res
        res.rois = project_parts(vis.parts, H, real.shape[:2], cfg, vis.threshold_px)
        ref = None
        if reference:
            t1 = time.perf_counter()
            ref_bgr, _ = read_image(reference)
            ref_reg, _ = self.register(case, ref_bgr)
            if ref_reg.gate != GATE_FAIL:
                ref = upright_view(ref_bgr, ref_reg)
            t["reference_registration"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        pres = presence(real, case.labels, H, res.rois, cfg, ref, self.s2, case.cad_bgr)
        res.presence = {CAD_ONLY: pres["cad_only"], WITH_REFERENCE: pres["with_reference"]}
        t["presence"] = time.perf_counter() - t2
        t3 = time.perf_counter()
        ctx = pres["ctx"]
        res.ctx = ctx
        p3_cad = {d.stencil: d.status for d in pres["cad_only"]}
        res.locations = locate_all(ctx, res.rois, cfg, p3_cad)
        for mode, decs in res.presence.items():
            if decs is None:
                continue
            p3 = {d.stencil: d.status for d in decs if d.status != "NOT_VISIBLE"}
            res.location[mode] = location(res.rois, res.locations, p3, reg.edge_rmse, cfg, ctx.parents)
        t["location"] = time.perf_counter() - t3
        t["total"] = time.perf_counter() - t0
        res.timings = t
        return res
