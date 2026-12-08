"""CAD -> real registration: coarse-to-fine candidates, selection, QA gate.

Flow
1. Coarse: ECC on gradient-magnitude images, masked to the CAD assembly, started both
   from identity (views are near-aligned) and from a coarse silhouette search over
   rotation x scale x translation (for photos far from identity).
2. Fine: SIFT guided by the coarse estimate (photo keypoints searched only near each
   CAD keypoint's predicted position) on two domain-invariant views (CLAHE gray, blurred
   edges) and on both pooled; MAGSAC homography per view.
3. The best guided candidate is refined again by ECC.
4. Every candidate must pass the sanity limits; the lowest **anchor edge RMSE** wins.

QA metrics
- edge_rmse (gate + SHIFTED rule): trimmed RMS distance from the warped outlines of the
  *anchor* parts (box, plate: >= qa_anchor_min_frac of the assembly) to real Canny edges.
  Small parts are excluded because their deviation from CAD is what Phase 4 measures.
- edge_rmse_all_parts: same over every part outline (informational).
- n_matches / n_inliers / inlier_rmse: pooled guided-SIFT correspondences, how many agree
  with the FINAL H within consistency_px, and their RMSE. INFORMATION ONLY: never used
  by the gate or the SHIFTED threshold (edge_rmse is "the RMSE" everywhere).
Gate: edge_rmse < pass -> PASS; <= fail -> WARN; else, or no sane candidate -> REGISTRATION_FAILED.
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from vizexpert.registration import homography as hg
from vizexpert.registration import preprocess as pp
from vizexpert.registration.coarse import coarse_candidates
from vizexpert.registration.keypoints import guided_sift_matches
from vizexpert.registration.oriented import OrientedEdges, boundary_normals, icp_refine, oriented_qa
from vizexpert.registration.quality import (anchor_labels, edge_distance_map, edge_rmse, label_boundary_points,
                                            reprojection_rmse)

GATE_PASS, GATE_WARN, GATE_FAIL = "PASS", "WARN", "REGISTRATION_FAILED"


@dataclass
class Candidate:
    name: str
    H: np.ndarray | None = None
    n_matches: int = 0
    n_inliers: int = 0
    inlier_rmse: float | None = None
    edge_rmse: float | None = None             # oriented, anchor outline (the gate metric)
    edge_coverage: float | None = None
    edge_rmse_plain: float | None = None       # non-oriented, anchor outline (info)
    edge_rmse_all_parts: float | None = None   # non-oriented, every part outline (info)
    sanity_ok: bool = False
    sanity_msgs: list[str] = field(default_factory=list)
    sanity_stats: dict = field(default_factory=dict)
    ecc_cc: float | None = None
    error: str | None = None
    _pa: np.ndarray | None = field(default=None, repr=False)     # inliers, full-res CAD coords
    _pb: np.ndarray | None = field(default=None, repr=False)     # inliers, full-res real coords


@dataclass
class RegistrationResult:
    H: np.ndarray                          # 3x3, CAD -> real, full resolution
    method: str
    gate: str
    n_matches: int
    n_inliers: int
    inlier_rmse: float | None
    edge_rmse: float
    edge_coverage: float | None
    edge_rmse_plain: float | None
    edge_rmse_all_parts: float | None
    sanity_ok: bool
    messages: list[str]
    candidates: list[Candidate]
    anchors: list[int]
    seconds: float
    inlier_pts_cad: np.ndarray | None = None
    inlier_pts_real: np.ndarray | None = None
    # in-plane rotation support (rotation.py; registration.rotation_search). None / "off" when not used
    rotation_deg: float | None = None      # global in-plane rotation of the photo vs the CAD (deg, CCW)
    rotation_path: str = "off"             # identity | rot90xK | warp | failed | off
    rotation_info: dict | None = None      # hypotheses and their scores

    @property
    def ok(self) -> bool:
        return self.gate != GATE_FAIL

    def to_dict(self) -> dict:
        def cand(c: Candidate) -> dict:
            d = {k: v for k, v in asdict(c).items() if not k.startswith("_")}
            d["H"] = None if c.H is None else np.round(c.H, 8).tolist()
            return d
        return {
            "method": self.method, "gate": self.gate, "n_matches": self.n_matches,
            "n_inliers": self.n_inliers, "inlier_rmse_px": self.inlier_rmse, "edge_rmse_px": self.edge_rmse,
            "edge_coverage": self.edge_coverage, "edge_rmse_plain_px": self.edge_rmse_plain,
            "edge_rmse_all_parts_px": self.edge_rmse_all_parts, "anchor_stencils": self.anchors,
            "sanity_ok": self.sanity_ok, "messages": self.messages, "seconds": round(self.seconds, 2),
            "H": np.round(self.H, 8).tolist(), "candidates": [cand(c) for c in self.candidates],
            "rotation_deg": self.rotation_deg, "rotation_path": self.rotation_path, "rotation_info": self.rotation_info,
        }


def gate_for(edge: float, sane: bool, cfg: dict, coverage: float | None = None) -> str:
    """PASS: rmse < pass AND coverage >= cov_pass. WARN: rmse <= fail AND coverage >= cov_warn.
    Otherwise (or failed sanity limits) REGISTRATION_FAILED. coverage=None skips the coverage test."""
    if not sane or not np.isfinite(edge) or edge > cfg["gate_fail_rmse_px"]:
        return GATE_FAIL
    if coverage is not None and coverage < cfg.get("gate_warn_min_coverage", 0.0):
        return GATE_FAIL
    if edge < cfg["gate_pass_rmse_px"] and (coverage is None or coverage >= cfg.get("gate_pass_min_coverage", 0.0)):
        return GATE_PASS
    return GATE_WARN


def register(cad_bgr: np.ndarray, labels: np.ndarray, real_bgr: np.ndarray, cfg: dict) -> RegistrationResult:
    t0 = time.perf_counter()
    s = float(cfg["work_scale"])
    h, w = real_bgr.shape[:2]
    diag = float(np.hypot(w, h))

    cad_g = pp.clahe(pp.to_gray(cad_bgr), cfg["clahe_clip"], cfg["clahe_tile"])
    real_g = pp.clahe(pp.to_gray(real_bgr), cfg["clahe_clip"], cfg["clahe_tile"])

    # Masks: CAD assembly (dilated); real ROI = CAD silhouette bbox + margin (near-aligned views).
    asm = (labels > 0).astype(np.uint8) * 255
    k = int(cfg["cad_mask_dilate_px"])
    cad_mask = cv2.dilate(asm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    ys, xs = np.nonzero(asm)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    real_mask = np.zeros((h, w), np.uint8)
    m = float(cfg["real_roi_margin"])
    mx, my = m * (x1 - x0), m * (y1 - y0)
    real_mask[max(0, int(y0 - my)):int(y1 + my) + 1, max(0, int(x0 - mx)):int(x1 + mx) + 1] = 255

    # QA support: anchor outline points + normals, orientation-binned photo edges (half res),
    # and the plain distance map for the informational metrics.
    anchors = anchor_labels(labels, cfg["qa_anchor_min_frac"])
    anchor_pts = label_boundary_points(labels, cfg["qa_sample_step"], only_labels=anchors)
    anchor_nrm = boundary_normals(labels, anchor_pts, anchors)
    all_pts = label_boundary_points(labels, cfg["qa_sample_step"])
    oedges = OrientedEdges(real_g, cfg["qa_oriented_scale"], cfg["qa_orientation_bins"], cfg["edge_blur_sigma"],
                           cfg["edge_hi_percentile"])
    dist = edge_distance_map(pp.auto_canny(real_g, cfg["edge_blur_sigma"], cfg["edge_hi_percentile"]))
    trim = cfg["qa_trim_percentile"]

    def evaluate(c: Candidate) -> Candidate:
        if c.H is None:
            return c
        c.sanity_ok, c.sanity_msgs, c.sanity_stats = hg.check_sanity(
            c.H, quad, diag, cfg["max_scale_change"], cfg["max_rotation_deg"], cfg["max_shift_frac"])
        qa = oriented_qa(c.H, anchor_pts, anchor_nrm, oedges, cfg["qa_cap_px"], trim)
        c.edge_rmse, c.edge_coverage = qa.rmse, qa.coverage
        c.edge_rmse_plain = edge_rmse(c.H, anchor_pts, dist, trim)
        c.edge_rmse_all_parts = edge_rmse(c.H, all_pts, dist, trim)
        if c._pa is not None and len(c._pa):
            c.inlier_rmse = reprojection_rmse(c.H, c._pa, c._pb)
        return c

    def ecc_from(H0: np.ndarray, name: str, base: Candidate | None = None) -> Candidate:
        c = Candidate(name, n_matches=base.n_matches if base else 0, n_inliers=base.n_inliers if base else 0)
        try:
            c.H, c.ecc_cc = hg.ecc_refine(H0, cad_g, real_g, cad_mask, cfg["ecc_scales"], cfg["ecc_iterations"],
                                          cfg["ecc_eps"], cfg["ecc_blur_sigma"])
            if base is not None:
                c._pa, c._pb = base._pa, base._pb
        except cv2.error as exc:
            c.error = f"ECC failed: {str(exc).strip().splitlines()[-1][:120]}"
        return evaluate(c)

    def sane(cs):
        return [c for c in cs if c.H is not None and c.sanity_ok and c.edge_rmse is not None
                and np.isfinite(c.edge_rmse)]

    def rank(c: Candidate):
        """Best first: highest coverage, then lowest residual."""
        return (-round(c.edge_coverage, 3), c.edge_rmse)

    # Speed only: independent steps (the two coarse ECC chains, the two guided-SIFT views) run
    # in parallel threads (OpenCV releases the GIL). Each step and the candidate order are
    # unchanged, so the result is identical to running them one after the other.
    pool = ThreadPoolExecutor(max_workers=2)
    candidates: list[Candidate] = [evaluate(Candidate("identity", H=np.eye(3)))]

    # 1. coarse: ECC from identity, and ECC from a coarse silhouette search (large offsets)
    slots: list = []
    if cfg.get("ecc_enabled", True):
        slots.append(pool.submit(ecc_from, np.eye(3), "ecc"))
    if cfg.get("coarse_enabled", True):
        for i, cs in enumerate(coarse_candidates(cad_g, real_g, cad_mask, cfg)):
            name = "coarse-silhouette" if i == 0 else f"coarse-silhouette-{i + 1}"
            cc = evaluate(Candidate(name, H=cs["H"]))
            cc.ecc_cc = cs["score"]
            slots.append(cc)
            if i == 0 and cfg.get("ecc_enabled", True):
                slots.append(pool.submit(ecc_from, cs["H"], "coarse-silhouette+ecc"))
    candidates += [x.result() if isinstance(x, Future) else x for x in slots]
    coarse = min(sane(candidates), key=rank, default=candidates[0])

    # 2. fine: guided SIFT around the coarse estimate (work scale)
    S = np.diag([s, s, 1.0])
    H_prior_w = hg.normalize(S @ coarse.H @ np.linalg.inv(S))
    cad_w, real_w = pp.resize(cad_g, s), pp.resize(real_g, s)
    cad_mw, real_mw = pp.resize(cad_mask, s, nearest=True), pp.resize(real_mask, s, nearest=True)
    views = {
        "gray": (cad_w, real_w),
        "edges": (pp.edge_image_for_matching(cad_w, cfg["edge_blur_sigma"] * s, cfg["edge_hi_percentile"], cad_mw),
                  pp.edge_image_for_matching(real_w, cfg["edge_blur_sigma"] * s, cfg["edge_hi_percentile"], real_mw)),
    }
    futs = {name: pool.submit(guided_sift_matches, a, b, cad_mw, real_mw, H_prior_w, cfg["guided_radius_px"],
                              cfg["sift_nfeatures"], cfg["guided_ratio"])
            for name, (a, b) in views.items()}
    matches = {name: f.result() for name, f in futs.items()}
    pool.shutdown()
    matches["pooled"] = (np.vstack([matches["gray"][0], matches["edges"][0]]),
                         np.vstack([matches["gray"][1], matches["edges"][1]]))
    guided: list[Candidate] = []
    for name, (pa, pb) in matches.items():
        c = Candidate(f"guided-sift-{name}", n_matches=len(pa))
        Hw, inl = hg.fit_homography(pa, pb, cfg["ransac_thresh_px"])
        if Hw is None:
            c.error = f"too few matches for a homography ({len(pa)})"
        elif inl.sum() < cfg["min_inliers"]:
            c.n_inliers, c.error = int(inl.sum()), f"only {int(inl.sum())} inliers"
        else:
            c.H, c.n_inliers = hg.rescale_homography(Hw, s), int(inl.sum())
            c._pa, c._pb = pa[inl] / s, pb[inl] / s
        guided.append(evaluate(c))
    candidates += guided

    # 3. ECC refinement of the best guided candidate
    best_guided = min(sane(guided), key=rank, default=None)
    if cfg.get("ecc_enabled", True) and best_guided is not None:
        candidates.append(ecc_from(best_guided.H, best_guided.name + "+ecc", best_guided))

    # 4. edge-ICP refinement (orientation-matched anchor outline) of the best few candidates
    if cfg.get("icp_enabled", True):
        top = sorted(sane(candidates), key=rank)[:cfg["icp_top_k"]]
        top += [c for c in sane(candidates) if c.name.startswith("coarse-silhouette-") and c not in top]
        for base in top:
            c = Candidate(base.name + "+icp", n_matches=base.n_matches, n_inliers=base.n_inliers)
            c.H = icp_refine(base.H, anchor_pts, anchor_nrm, oedges, tuple(cfg["icp_radii_px"]))
            c._pa, c._pb = base._pa, base._pb
            candidates.append(evaluate(c))

        # 4b. ICP restarts from jittered starts around the best ICP result (escapes local minima,
        # e.g. a box outline locked ~20 px off along one axis). Repeated while it keeps improving.
        jp, js = float(cfg.get("icp_jitter_px", 15)), float(cfg.get("icp_jitter_scale", 0.012))
        rounds = int(cfg.get("icp_jitter_rounds", 2))
        jitters = [(jp, 0, 1, 1), (-jp, 0, 1, 1), (0, jp, 1, 1), (0, -jp, 1, 1),
                   (0, 0, 1 + js, 1), (0, 0, 1 - js, 1), (0, 0, 1, 1 + js), (0, 0, 1, 1 - js)]
        for _ in range(rounds if jp > 0 or js > 0 else 0):
            icp_ok = [c for c in sane(candidates) if c.name.endswith("+icp")]
            if not icp_ok:
                break
            base = min(icp_ok, key=rank)
            cx, cy = hg.warp_points(base.H, anchor_pts).mean(0)
            improved = False
            for dx, dy, sx, sy in jitters:
                T = np.array([[sx, 0, cx * (1 - sx) + dx], [0, sy, cy * (1 - sy) + dy], [0, 0, 1.0]])
                c = Candidate(base.name.removesuffix("+icp") + "+jitter+icp", n_matches=base.n_matches,
                              n_inliers=base.n_inliers)
                c.H = icp_refine(T @ base.H, anchor_pts, anchor_nrm, oedges, tuple(cfg["icp_radii_px"]))
                c._pa, c._pb = base._pa, base._pb
                c = evaluate(c)
                if c.H is not None and c.sanity_ok and rank(c) < rank(base):
                    candidates.append(c)
                    improved = True
            if not improved:
                break

    # 5. select
    messages: list[str] = []
    ok = sane(candidates)
    if ok:
        best = min(ok, key=rank)
    else:
        best = candidates[0]
        messages.append("no candidate passed the sanity limits; identity used")
    gate = gate_for(best.edge_rmse if best.edge_rmse is not None else np.inf, best.sanity_ok, cfg, best.edge_coverage)
    if gate == GATE_WARN:
        messages.append(f"edge RMSE {best.edge_rmse:.2f}px / coverage {best.edge_coverage:.2f} below PASS "
                        f"(< {cfg['gate_pass_rmse_px']}px and >= {cfg.get('gate_pass_min_coverage', 0)}): "
                        f"pass with warning")
    if gate == GATE_FAIL:
        messages.append("registration failed: per-part statuses will not be produced")
    messages += best.sanity_msgs

    # Inliers w.r.t. the FINAL H: pooled guided-SIFT correspondences that agree with it within
    # consistency_px. An independent check of the chosen H, whichever method produced it.
    pa_all, pb_all = matches["pooled"][0] / s, matches["pooled"][1] / s
    n_m = len(pa_all)
    if n_m:
        err = np.linalg.norm(hg.warp_points(best.H, pa_all) - pb_all, axis=1)
        keep = err <= cfg["consistency_px"]
        pa_rep, pb_rep, n_i = pa_all[keep], pb_all[keep], int(keep.sum())
        inl_rmse = float(np.sqrt(np.mean(err[keep] ** 2))) if n_i else None
    else:
        pa_rep = pb_rep = None
        n_i, inl_rmse = 0, None

    return RegistrationResult(
        H=best.H, method=best.name, gate=gate, n_matches=n_m, n_inliers=n_i, inlier_rmse=inl_rmse,
        edge_rmse=float(best.edge_rmse), edge_coverage=best.edge_coverage, edge_rmse_plain=best.edge_rmse_plain,
        edge_rmse_all_parts=best.edge_rmse_all_parts,
        sanity_ok=best.sanity_ok, messages=messages, candidates=candidates, anchors=sorted(anchors),
        seconds=time.perf_counter() - t0, inlier_pts_cad=pa_rep, inlier_pts_real=pb_rep,
    )
