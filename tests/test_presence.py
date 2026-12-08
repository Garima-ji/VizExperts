"""Phase 3 tests: presence signals, decision rules and the sample-data acceptance checks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vizexpert.parts.roi import PartROI
from vizexpert.presence.decision import ANOMALY, MISSING, PRESENT, UNCERTAIN, assess, decide
from vizexpert.presence.signals import PartSignals, PhotoContext, emptiness, hole_signature

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data" / "AI_sample_CAD" / "Mask_00_00.bmp").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="sample data not present")

PCFG = {"t_empty": 0.5, "hole_max_match": 0.5, "t_hi": 0.10, "t_lo": 0.05, "t_change": 0.35, "s2_hi": 0.65,
        "s2_lo": 0.57, "ring_min_px": 300, "s0_color_scale": 8.0, "s0_ratio_scale": 0.5, "hole_min_dark": 12,
        "hole_dark_mads": 3.0, "hole_min_circularity": 0.7, "hole_diam_range": [0.25, 0.8],
        "hole_max_offset_frac": 0.3}


# ---------- decision rules (pure) ----------

def sig(**kw) -> PartSignals:
    s = PartSignals(kw.pop("stencil", 5), s1=kw.pop("s1", 0.3), s0=kw.pop("s0", 0.0), s0_valid=kw.pop("valid", True))
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_rules_order():
    assert decide(sig(s0=0.8, s1=0.6), PCFG)[0] == MISSING                 # emptiness wins
    assert decide(sig(s0=0.1, hole=True, s1=0.3), PCFG)[0] == MISSING      # hole + low match
    assert decide(sig(s0=0.1, hole=True, s1=0.7), PCFG)[0] == PRESENT      # hole flag but strong match
    assert decide(sig(s1=0.3), PCFG)[0] == PRESENT
    assert decide(sig(s1=0.07), PCFG)[0] == UNCERTAIN
    assert decide(sig(s1=0.02), PCFG)[0] == ANOMALY
    assert decide(sig(s0=0.9, valid=False, s1=0.3), PCFG)[0] == PRESENT   # no ring -> S0 ignored
    assert decide(sig(s0=0.9, s1=0.0, structural=True), PCFG)[0] == PRESENT


def test_fused_is_weakest_normalised_signal():
    assert decide(sig(s1=0.3, s2=None), PCFG)[2] == pytest.approx(1.0)        # S1 alone
    assert decide(sig(s1=0.3, s2=0.61), PCFG)[0:3:2] == (UNCERTAIN, pytest.approx(0.5))
    assert decide(sig(s1=0.3, s2=0.40), PCFG)[0] == ANOMALY                   # S2 alone can say "different"
    assert decide(sig(s1=0.02, s2=0.90), PCFG)[0] == ANOMALY                  # ... and so can S1
    assert decide(sig(s1=0.3, s2=0.70), PCFG)[0] == PRESENT


def _rois():
    a = np.zeros((40, 40), bool)
    cv2.circle(a.view(np.uint8), (20, 20), 18, 1, -1)
    b = np.zeros((20, 20), bool)
    cv2.circle(b.view(np.uint8), (10, 10), 8, 1, -1)
    washer = PartROI(1, "washer", True, "", "circular", (100, 100, 40, 40), a, int(a.sum()), (120, 120), 0, 40,
                     (60, 60, 180, 180))
    nut = PartROI(2, "nut", True, "", "hex", (110, 110, 20, 20), b, int(b.sum()), (120, 120), 0, 40, (70, 70, 170, 170))
    return [washer, nut]


def test_s4_escalation_only():
    rois = _rois()
    sigs = {1: sig(stencil=1, s1=0.3, s4=0.9), 2: sig(stencil=2, s0=0.9, s1=0.0, s4=0.9)}
    cad = {d.stencil: d.status for d in assess(rois, sigs, PCFG, use_reference=False)}
    ref = {d.stencil: d.status for d in assess(rois, sigs, PCFG, use_reference=True)}
    assert cad == {1: PRESENT, 2: MISSING}
    assert ref == {1: ANOMALY, 2: MISSING}            # never MISSING -> anything, never -> PRESENT
    # UNCERTAIN (S1 in its band) + big change -> ANOMALY; no change -> unchanged
    sigs = {1: sig(stencil=1, s1=0.07, s4=0.9), 2: sig(stencil=2, s1=0.07, s4=0.0)}
    ref = {d.stencil: d.status for d in assess(rois, sigs, PCFG, use_reference=True)}
    assert ref == {1: ANOMALY, 2: UNCERTAIN}


def test_part_present_on_missing_part_is_uncertain():
    rois = _rois()
    sigs = {1: sig(stencil=1, s0=0.9, s1=0.0), 2: sig(stencil=2, s1=0.4)}
    out = {d.stencil: d for d in assess(rois, sigs, PCFG, use_reference=False)}
    assert out[1].status == MISSING and out[2].rests_on == 1 and out[2].status == UNCERTAIN


# ---------- signals on synthetic photos ----------

def _ctx(img_bgr: np.ndarray) -> PhotoContext:
    from vizexpert.registration import preprocess as pp
    gray = pp.to_gray(img_bgr)
    return PhotoContext(img_bgr, gray, cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32),
                        pp.gradient_magnitude(gray, 1.5), pp.auto_canny(gray, 1.5, 90), None,
                        np.zeros(gray.shape, np.uint8), set(), np.eye(3))


def _plate(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((200, 200, 3), (110, 105, 100), np.uint8)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def _masks():
    core = np.zeros((200, 200), bool)
    cv2.circle(core.view(np.uint8), (100, 100), 40, 1, -1)
    ring = np.zeros((200, 200), bool)
    cv2.circle(ring.view(np.uint8), (100, 100), 85, 1, -1)
    big = np.zeros((200, 200), bool)
    cv2.circle(big.view(np.uint8), (100, 100), 55, 1, -1)
    return core, ring & ~big


def _roi():
    m = np.zeros((80, 80), bool)
    cv2.circle(m.view(np.uint8), (40, 40), 40, 1, -1)
    return PartROI(9, "bolt", True, "", "hex", (60, 60, 80, 80), m, int(m.sum()), (100, 100), 0, 60, (0, 0, 200, 200))


def test_emptiness_bare_vs_part():
    core, ring = _masks()
    bare = _plate()
    e_bare = emptiness(core, ring, _roi(), _ctx(bare), PCFG)
    part = bare.copy()
    cv2.circle(part, (100, 100), 38, (200, 200, 205), -1)                 # bright metal disc ...
    for k in range(-30, 31, 10):
        cv2.line(part, (100 + k, 70), (100 + k, 130), (90, 90, 90), 2)       # ... with structure
    e_part = emptiness(core, ring, _roi(), _ctx(part), PCFG)
    assert e_bare["valid"] and e_bare["s0"] > 0.8
    assert e_part["s0"] < 0.1


def test_hole_signature():
    _, ring = _masks()
    filled = np.zeros((200, 200), bool)
    cv2.circle(filled.view(np.uint8), (100, 100), 40, 1, -1)
    img = _plate()
    assert not hole_signature(filled, ring, _roi(), _ctx(img), PCFG)[0]
    cv2.circle(img, (102, 98), 24, (55, 55, 55), -1)                        # dark hole, 0.6 x part
    assert hole_signature(filled, ring, _roi(), _ctx(img), PCFG)[0]
    img2 = _plate()
    cv2.circle(img2, (100, 100), 38, (55, 55, 55), -1)                      # too large to be a hole
    assert not hole_signature(filled, ring, _roi(), _ctx(img2), PCFG)[0]


# ---------- sample data acceptance ----------

@pytest.fixture(scope="module")
def rows_fast(tmp_path_factory):
    """Phase 3 on all 5 photos WITHOUT S2 (no DINOv2): S0, hole, S1, S4. Uses the cached
    registration results in outputs/cache when present (registration is tested separately)."""
    from eval.phase3_presence import run
    return run(tmp_path_factory.mktemp("phase3_fast"), s2_model=None, images=False, verbose=False)["rows"]


@pytest.fixture(scope="module")
def rows_s2(tmp_path_factory):
    """Phase 3 on all 5 photos with S2 (DINOv2): the full configuration."""
    pytest.importorskip("torch")
    from eval.phase3_presence import run
    return run(tmp_path_factory.mktemp("phase3_s2"), images=False, verbose=False)["rows"]


def _status(rows, case, image, mode, stencil):
    return next(r["status"] for r in rows if (r["case"], r["image"], r["mode"], r["stencil"]) ==
                (case, image, mode, stencil))


def _no_false_alarms(rows, mode):
    return [(r["case"], r["stencil"], r["status"]) for r in rows
            if r["image"] == "BG_00.png" and r["mode"] == mode and r["expected"] == "PRESENT" and r["status"] != PRESENT]


# ---- default run (no DINOv2) ----

@needs_data
@pytest.mark.data
def test_case2_empty_holes_are_missing(rows_fast):
    assert _status(rows_fast, "case2", "BG_00.png", "cad_only", 30) == MISSING
    assert _status(rows_fast, "case2", "BG_00.png", "cad_only", 31) == MISSING


@needs_data
@pytest.mark.data
@pytest.mark.parametrize("mode", ["cad_only", "with_reference"])
def test_no_false_alarms_on_good_photos(rows_fast, mode):
    assert not _no_false_alarms(rows_fast, mode)


@needs_data
@pytest.mark.data
@pytest.mark.parametrize("mode", ["cad_only", "with_reference"])
def test_testimage_parts_missing(rows_fast, mode):
    assert _status(rows_fast, "case1", "BG_00_TestImage.png", mode, 10) == MISSING
    assert _status(rows_fast, "case1", "BG_00_TestImage.png", mode, 24) == MISSING


@needs_data
@pytest.mark.data
def test_with_reference_flags_edited_parts(rows_fast):
    rows = rows_fast
    assert _status(rows, "case1", "BG_00_TestImage3.png", "with_reference", 25) == ANOMALY
    assert _status(rows, "case1", "BG_00_TestImage3.png", "with_reference", 7) == PRESENT
    assert _status(rows, "case1", "BG_00_TestImage2.png", "with_reference", 10) == ANOMALY
    assert _status(rows, "case1", "BG_00_TestImage2.png", "with_reference", 24) == ANOMALY


# ---- slow (DINOv2) ----

@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_full_acceptance_with_s2(rows_s2):
    from eval.phase3_presence import acceptance
    failed = [c for c in acceptance(rows_s2) if not c["pass"]]
    assert not failed, failed


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_cad_only_testimage3_scribbled_nut_anomaly(rows_s2):
    assert _status(rows_s2, "case1", "BG_00_TestImage3.png", "cad_only", 25) == ANOMALY
    assert _status(rows_s2, "case1", "BG_00_TestImage3.png", "cad_only", 7) == PRESENT


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_cad_only_testimage2_accepts_present_or_anomaly(rows_s2):
    for st in (10, 24):
        assert _status(rows_s2, "case1", "BG_00_TestImage2.png", "cad_only", st) in (PRESENT, ANOMALY)
