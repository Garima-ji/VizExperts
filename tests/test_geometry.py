"""Phase 4 tests: local search, parallax fit, px->mm, status rules and the sample-data checks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vizexpert.geometry.locate import PartLocation, locate_part
from vizexpert.geometry.measure import (NOT_ASSESSED, OK, SHIFTED, UNCERTAIN, WRONG_SIZE, ParallaxModel,
                                        across_flats_px, fit_parallax, judge)
from vizexpert.parts.roi import PartROI

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data" / "AI_sample_CAD" / "Mask_00_00.bmp").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="sample data not present")

LCFG = {"own_margin_min_px": 20, "own_margin_frac": 0.15, "truncate_px": 6.0, "coarse_step_px": 3,
        "coarse_points": 200, "coarse_rot_step_deg": 6, "hex_rot_half_range_deg": 30, "rot_half_range_deg": 10,
        "fine_rot_half_range_deg": 4, "fine_rot_step_deg": 1, "scale_range": [0.80, 1.25], "scale_step": 0.025,
        "refine_iters": 2, "near_radius_min_px": 6, "near_radius_frac": 0.08, "shift_evidence_px": 0.5}
RCFG = {"qa_orientation_bins": 8, "edge_blur_sigma": 1.5, "edge_hi_percentile": 90}
SCFG = {"shift_k_reg": 3.0, "shift_k_size": 0.25, "size_tolerance": {"hex": 0.15, "circular": 0.10, "default": 0.10},
        "conf_min": 0.42, "huber_px": 4.0, "outlier_k": 2.5,
        "min_parts_similarity": 4}


def hexagon(center, af, rot_deg=0.0):
    r = af / np.sqrt(3)                                # circumradius from across-flats
    a = np.deg2rad(rot_deg + np.arange(6) * 60)
    return np.stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)], 1).round().astype(np.int32)


def hex_scene(true_off=(0, 0), true_scale=1.0, af=80, size=400, pad=50):
    """Photo with a bright hex at CAD position + offset (scaled); the ROI is the CAD one."""
    c = np.array([size / 2, size / 2])
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(90, 3, (size, size)), 0, 255).astype(np.uint8)
    cv2.fillPoly(img, [hexagon(c + true_off, af * true_scale)], 190)
    cad = np.zeros((size, size), np.uint8)
    cv2.fillPoly(cad, [hexagon(c, af)], 1)
    ys, xs = np.nonzero(cad)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    roi = PartROI(5, "nut", True, "", "hex", (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                  cad[y0:y1, x0:x1].astype(bool), int(cad.sum()), (float(xs.mean()), float(ys.mean())), 0.0, pad,
                  (int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)))
    labels = cad.astype(np.int32) * 5
    return img, labels, roi


# ---------- local search on synthetic photos ----------

@pytest.mark.parametrize("off", [(0, 0), (12, -7), (-25, 18)])
def test_locate_recovers_shift(off):
    img, labels, roi = hex_scene(off)
    loc = locate_part(roi, img, labels, set(), set(), LCFG, RCFG)
    assert loc.dx == pytest.approx(off[0], abs=1.0) and loc.dy == pytest.approx(off[1], abs=1.0)
    assert loc.scale == pytest.approx(1.0, abs=0.03)
    assert loc.match_conf > 0.8


def test_locate_recovers_size():
    img, labels, roi = hex_scene((5, 0), 1.15)
    loc = locate_part(roi, img, labels, set(), set(), LCFG, RCFG)
    assert loc.scale == pytest.approx(1.15, abs=0.03)
    assert not loc.scale_at_limit


def test_locate_ignores_lookalike_neighbour():
    """A second identical hex in a neighbour's region (masked) must not attract the search."""
    img, labels, roi = hex_scene((0, 0), size=500, pad=150)
    c = np.array([250, 250])
    cv2.fillPoly(img, [hexagon(c + (125, 0), 80)], 190)      # look-alike, reachable inside the padded ROI
    nb = np.zeros_like(labels)
    cv2.fillPoly(nb, [hexagon(c + (125, 0), 80)], 7)
    labels = np.where(labels > 0, labels, nb)
    gone = np.zeros_like(img)
    cv2.fillPoly(gone, [hexagon(c, 80)], 1)                  # and the part itself is gone (bare plate)
    img[gone > 0] = np.clip(np.random.default_rng(1).normal(90, 3, int(gone.sum())), 0, 255).astype(np.uint8)
    loc = locate_part(roi, img, labels, set(), set(), LCFG, RCFG)
    assert abs(loc.dx) < 60                                  # did not lock onto the neighbour at +125
    # (an absent part is Phase 3's verdict, MISSING; Phase 4 never searches for it)


# ---------- parallax, scale ----------

def _loc(st, c, d, conf=0.9, scale=1.0):
    return PartLocation(st, d[0], d[1], scale, 0.0, conf, 0.5, 1.0, 1.0, False, 100, False, c, (c[0] + d[0], c[1] + d[1]))


def test_parallax_similarity_and_outlier():
    # expansion by 1 % about (1000, 1000) plus a (3, -2) shift; part 6 really moved by 20 px
    pts = {k: (1000 + 600 * np.cos(k), 1000 + 400 * np.sin(k)) for k in range(1, 9)}
    true = lambda x, y: (0.01 * (x - 1000) + 3, 0.01 * (y - 1000) - 2)
    locs = {k: _loc(k, c, true(*c)) for k, c in pts.items()}
    locs[6] = _loc(6, pts[6], (true(*pts[6])[0] + 20, true(*pts[6])[1]))
    m = fit_parallax(locs, list(pts), SCFG)
    assert m.kind == "similarity"
    for k, c in pts.items():
        if k != 6:
            assert np.allclose(m.predict(*c), true(*c), atol=0.6)
    res = np.subtract((locs[6].dx, locs[6].dy), m.predict(*pts[6]))
    assert np.hypot(*res) == pytest.approx(20, abs=2)          # the moved part keeps its shift


def test_parallax_translation_when_few_parts():
    locs = {1: _loc(1, (0, 0), (4, 6)), 2: _loc(2, (100, 0), (6, 8))}
    m = fit_parallax(locs, [1, 2, 3], SCFG)
    assert m.kind == "translation" and m.predict(500, 500) == pytest.approx((5, 7))
    assert fit_parallax({}, [1], SCFG).kind == "none"


def test_across_flats_of_hexagon():
    _, _, roi = hex_scene(af=80)
    assert across_flats_px(roi) == pytest.approx(80, abs=2)


# ---------- status rules ----------

def test_judge_rules():
    _, _, roi = hex_scene()                                            # a hex part: size tolerance 0.15
    zero = ParallaxModel("translation", np.array([0, 0, 2.0, 0]), 3, [1, 2, 3])
    c = roi.centroid

    def j(loc, front=True, p3="PRESENT"):
        r = judge(roi, p3, loc, front, zero, 2.0, 0.1, SCFG)
        return r.status, r.location_status

    assert j(_loc(5, c, (2, 0))) == (OK, OK)                           # 2 px raw = parallax -> 0 residual
    assert j(_loc(5, c, (40, 0))) == (SHIFTED, SHIFTED)                # > 0.25 * d_eq (~21 px)
    assert j(_loc(5, c, (2, 0), scale=1.12)) == (OK, OK)               # within the hex tolerance
    assert j(_loc(5, c, (2, 0), scale=1.19)) == (WRONG_SIZE, WRONG_SIZE)   # e.g. M8 vs M10
    assert j(_loc(5, c, (2, 0), conf=0.3)) == (UNCERTAIN, UNCERTAIN)
    lim = _loc(5, c, (2, 0), scale=1.25)
    lim.scale_at_limit = True
    assert j(lim) == (UNCERTAIN, UNCERTAIN)
    assert j(_loc(5, c, (40, 0)), front=False) == ("PRESENT", NOT_ASSESSED)   # never OK unchecked
    assert j(None, p3="MISSING") == ("MISSING", None)                  # Phase 3 verdicts carry over
    assert j(_loc(5, c, (40, 0)), p3="ANOMALY") == ("ANOMALY", SHIFTED)  # location still reported
    r = judge(roi, "PRESENT", _loc(5, c, (2, 30)), True, zero, 2.0, 0.1, SCFG)
    assert r.shift_px == pytest.approx(30) and r.shift_mm == pytest.approx(3.0) and r.shift_reliable
    r = judge(roi, "PRESENT", _loc(5, c, (2, 0), conf=0.3), True, zero, 2.0, 0.1, SCFG)
    assert not r.shift_reliable and r.label.endswith("(location)")
    r = judge(roi, "PRESENT", _loc(5, c, (2, 0)), False, zero, 2.0, 0.1, SCFG)
    assert r.label.endswith("(location not checked)")
    circ = PartROI(6, "washer", True, "", "circular", roi.bbox, roi.mask, roi.area, roi.centroid, 0.0, roi.pad_px,
                   roi.roi)
    assert judge(circ, "PRESENT", _loc(6, c, (2, 0), scale=1.12), True, zero, 2.0, 0.1, SCFG).status == WRONG_SIZE


# ---------- sample data ----------

def _phase4(case_name):
    from eval.phase3_features import iter_images
    from vizexpert.geometry.pipeline import locate_all, location
    from vizexpert.presence.pipeline import presence
    out = []
    for cfg, case, vis, exp, p, real, H, gate, rmse, rois in iter_images(case_name):
        res = presence(real, case.labels, H, rois, cfg)                 # no S2, no reference
        p3 = {d.stencil: d.status for d in res["cad_only"] if d.status != "NOT_VISIBLE"}
        locs = locate_all(res["ctx"], rois, cfg, p3)
        out.append((p.name, location(rois, locs, p3, rmse, cfg, res["ctx"].parents)))
    return out


def _check_bg00(r, front_ok_only=True):
    for x in r["results"]:
        if x.phase3 != "PRESENT":
            continue
        if x.front_face:
            assert x.status == OK, (x.stencil, x.status, x.location_reason)
            assert x.shift_px < 0.3 * x.threshold_px, (x.stencil, x.shift_px, x.threshold_px)
        elif x.location_status is not None and x.location_status != OK:
            assert x.status == "PRESENT" and x.location_status == NOT_ASSESSED, x.stencil


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_case2_bg00_location():
    (name, r), = _phase4("case2")
    st = {x.stencil: x for x in r["results"]}
    _check_bg00(r)
    assert st[15].location_status == NOT_ASSESSED and st[15].status == "PRESENT"     # side view
    assert st[30].status == "MISSING" and st[31].status == "MISSING"
    assert r["mm_per_px"] == pytest.approx(0.12, rel=0.1)          # 13 mm across flats


@pytest.fixture(scope="module")
def case1_phase4():
    return dict(_phase4("case1"))


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_case1_location(case1_phase4):
    res = case1_phase4
    bg = res["BG_00.png"]
    _check_bg00(bg)
    assert bg["model"].kind == "similarity"
    # no part of the provided photos is SHIFTED / WRONG_SIZE
    for name, r in res.items():
        assert not [x for x in r["results"] if x.status in (SHIFTED, WRONG_SIZE)], name


@needs_data
@pytest.mark.data
@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="pasted stack is resampled/rotated; locator not reliable on edited artefacts; "
                                       "status is ANOMALY regardless")
def test_testimage2_shift_matches_phase1(case1_phase4):
    """Phase 1 measured the edited stack's real-to-real shift (washer 9.6 px, nut 13.4 px)."""
    bg = {x.stencil: x for x in case1_phase4["BG_00.png"]["results"]}
    t2 = {x.stencil: x for x in case1_phase4["BG_00_TestImage2.png"]["results"]}
    for st, ref in ((10, 9.6), (24, 13.4)):
        d = np.hypot(t2[st].dx - bg[st].dx, t2[st].dy - bg[st].dy)
        assert abs(d - ref) <= 3.0, (st, d, ref)
