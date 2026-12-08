"""Phase 2 tests: ROI projection, padding rule, symmetry classes, containment on sample data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from vizexpert.config import load_config
from vizexpert.geometry.search import chamfer_translation_search, outline_points
from vizexpert.io.loader import PartEntry, load_case, read_image
from vizexpert.parts.roi import project_parts, symmetry_class
from vizexpert.parts.spec import compute_part_specs
from vizexpert.registration import register
from vizexpert.registration.quality import edge_distance_map

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data" / "AI_sample_CAD" / "Mask_00_00.bmp").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="sample data not present")
CFG = {"roi": {"pad_min_px": 40, "pad_frac": 0.5},
       "symmetry": {"patterns": [["washer", "circular"], ["nut", "hex"], ["bolt", "hex"]], "default": "none",
                    "overrides": {}}}


def _specs():
    lab = np.zeros((400, 600), np.uint8)
    lab[100:300, 100:500] = 1          # big plate 400x200
    lab[150:210, 150:210] = 2          # 60x60 "nut"
    lab[5:9, 5:9] = 3                  # tiny (not visible)
    parts = [PartEntry(1, "Box"), PartEntry(2, "hex nut A"), PartEntry(3, "small_washer")]
    return lab, compute_part_specs(lab, parts, {"min_visible_px": 100, "min_visible_frac": 0.0})


def test_identity_projection_and_padding_rule():
    lab, vis = _specs()
    rois = {r.stencil: r for r in project_parts(vis.parts, np.eye(3), lab.shape, CFG, vis.threshold_px)}
    nut = rois[2]
    assert nut.visible and nut.bbox == (150, 150, 60, 60) and nut.area == 3600
    assert nut.pad_px == 40                                   # max(40, 0.5*60=30)
    assert nut.roi == (110, 110, 250, 250)
    assert abs(nut.centroid[0] - 179.5) < 1e-6 and abs(nut.centroid[1] - 179.5) < 1e-6
    box = rois[1]
    assert box.pad_px == 200                                  # max(40, 0.5*400)
    assert box.roi == (0, 0, 600, 400) and box.roi_clipped
    assert not rois[3].visible and "minimum" in rois[3].reason


def test_translation_moves_region_and_roi():
    lab, vis = _specs()
    H = np.array([[1, 0, 25.0], [0, 1, -10.0], [0, 0, 1]])
    nut = {r.stencil: r for r in project_parts(vis.parts, H, lab.shape, CFG, vis.threshold_px)}[2]
    assert nut.bbox == (175, 140, 60, 60) and nut.roi == (135, 100, 275, 240)
    assert nut.full_mask(lab.shape).sum() == 3600


def test_part_warped_off_image_is_not_visible():
    lab, vis = _specs()
    H = np.array([[1, 0, 5000.0], [0, 1, 0], [0, 0, 1]])
    rois = project_parts(vis.parts, H, lab.shape, CFG, vis.threshold_px)
    assert not any(r.visible for r in rois)


def test_symmetry_classes():
    sym = CFG["symmetry"]
    assert symmetry_class(6, "large_washer_5", sym) == "circular"
    assert symmetry_class(25, "hex nut style 1 gradeab_iso-7_BRep_1.017", sym) == "hex"
    assert symmetry_class(30, "Bolts_M8_2", sym) == "hex"
    assert symmetry_class(2, "box", sym) == "none"
    assert symmetry_class(2, "box", {**sym, "overrides": {2: "hex"}}) == "hex"


def test_chamfer_search_finds_offset():
    edges = np.zeros((300, 300), np.uint8)
    import cv2
    cv2.rectangle(edges, (120, 90), (180, 150), 255, 1)
    dist = edge_distance_map(edges)
    sq = np.zeros((300, 300), np.uint8)
    cv2.rectangle(sq, (100, 100), (160, 160), 255, 1)
    cnts, _ = cv2.findContours(sq, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    s = chamfer_translation_search(outline_points(list(cnts)), dist, radius=40, step=2)
    assert (s["dx"], s["dy"]) == (20, -10) and s["score"] < 0.5 and not s["at_edge"]


@needs_data
@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("case_name", ["case1", "case2"])
def test_real_parts_inside_padded_rois(case_name):
    """Phase 2 acceptance: every verifiable (not expected-missing) part is inside its ROI."""
    from eval.phase2_rois import containment, photo_edges
    from vizexpert.registration import preprocess as pp

    cfg = load_config(ROOT / "configs" / f"{case_name}.yaml")
    case = load_case(cfg)
    vis = compute_part_specs(case.labels, case.parts, cfg["visibility"])
    real, _ = read_image(cfg["data"]["real_images"][0])
    reg = register(case.cad_bgr, case.labels, real, cfg["registration"])
    rois = project_parts(vis.parts, reg.H, real.shape[:2], cfg, vis.threshold_px)
    assert sum(r.visible for r in rois) == len(vis.visible)
    with open(cfg["data"]["expected"], encoding="utf-8") as f:
        exp = yaml.safe_load(f)
    non_ok = exp["images"]["BG_00.png"]["non_ok"]
    missing = {int(k) for k, v in non_ok.items() if v == "MISSING"}
    reviewed = {int(k) for k in (exp.get("roi_manual_review") or {})}
    rc = cfg["registration"]
    gray = pp.clahe(pp.to_gray(real), rc["clahe_clip"], rc["clahe_tile"])
    rows = containment(rois, photo_edges(real, rc), gray, missing)
    # Parts the automatic locator can place must be inside; the rest were reviewed by eye.
    bad = [(r["stencil"], r["verdict"]) for r in rows
           if r["verdict"] not in ("inside", "n/a (expected MISSING)") and r["stencil"] not in reviewed]
    assert not bad, bad
    # A reviewed part that the locator now places inside should be dropped from the review list.
    stale = [r["stencil"] for r in rows if r["stencil"] in reviewed and r["verdict"] == "inside"]
    assert not stale, f"no longer needs manual review: {stale}"
