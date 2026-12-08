"""Phase 0 tests: mask decoding, JSON key resolution, visibility rule.

Unit tests use small synthetic inputs. Tests marked `data` run on the sample data
in data/AI_sample_CAD and check the numbers in IMPLEMENTATION_PLAN.md section 2.3.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from vizexpert.config import load_config
from vizexpert.io.loader import (MaskFormatError, PartEntry, PartsJsonError, load_case, load_mask,
                                 load_parts_json, resolve_json_key)
from vizexpert.parts.spec import compute_part_specs, render_preview, visibility_threshold

ROOT = Path(__file__).resolve().parents[1]
CASE1 = ROOT / "configs" / "case1.yaml"
CASE2 = ROOT / "configs" / "case2.yaml"
HAVE_DATA = (ROOT / "data" / "AI_sample_CAD" / "Mask_00_00.bmp").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="sample data not present")


# ---------------------------------------------------------------- JSON key resolution

def test_json_key_exact_match():
    assert resolve_json_key({"Mask_00_00.bmp": [], "other.bmp": []}, "Mask_00_00.bmp") == "Mask_00_00.bmp"


def test_json_key_single_key_fallback():
    # Case 2: key "0000_00.bmp" does not match the mask filename.
    assert resolve_json_key({"0000_00.bmp": []}, "Mask_00_00.bmp") == "0000_00.bmp"


def test_json_key_case_insensitive():
    assert resolve_json_key({"mask_00_00.BMP": [], "x": []}, "Mask_00_00.bmp") == "mask_00_00.BMP"


def test_json_key_ambiguous_raises():
    with pytest.raises(PartsJsonError):
        resolve_json_key({"a.bmp": [], "b.bmp": []}, "Mask_00_00.bmp")


def test_parts_json_duplicate_stencil_raises(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"m.bmp": [{"Name": "a", "StencilValue": 1}, {"Name": "b", "StencilValue": 1}]}))
    with pytest.raises(PartsJsonError):
        load_parts_json(p, "m.bmp")


def test_parts_json_parses(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"0000_00.bmp": [{"NodeId": 0, "Name": "Box", "StencilValue": 32}]}))
    parts, key = load_parts_json(p, "Mask_00_00.bmp")
    assert key == "0000_00.bmp" and parts == [PartEntry(32, "Box", 0)]


# ---------------------------------------------------------------- mask decoding

def _write_bmp(path: Path, bgr: np.ndarray) -> None:
    ok, buf = cv2.imencode(".bmp", bgr)
    assert ok
    buf.tofile(str(path))


def test_mask_red_channel_is_label(tmp_path):
    img = np.zeros((10, 12, 3), np.uint8)
    img[2:5, 3:7, 2] = 7                      # red channel (BGR index 2)
    _write_bmp(tmp_path / "m.bmp", img)
    labels = load_mask(tmp_path / "m.bmp")
    assert labels.shape == (10, 12) and labels.dtype == np.uint8
    assert np.count_nonzero(labels == 7) == 12 and labels.max() == 7


def test_mask_nonzero_green_blue_rejected(tmp_path):
    img = np.zeros((4, 4, 3), np.uint8)
    img[0, 0, 1] = 5
    _write_bmp(tmp_path / "m.bmp", img)
    with pytest.raises(MaskFormatError):
        load_mask(tmp_path / "m.bmp")
    assert load_mask(tmp_path / "m.bmp", strict_channels=False).max() == 0


# ---------------------------------------------------------------- visibility rule

def test_visibility_uses_largest_component_not_total():
    labels = np.zeros((200, 200), np.uint8)
    labels[10:60, 10:60] = 1                  # part 1: one 2,500 px blob -> visible
    labels[100:200:4, 100:200:4] = 2          # part 2: 625 isolated pixels (fragments) -> not visible
    labels[100:200:4, 102] = 2                # more fragments so total > threshold
    labels[150:152, 0:40] = 2
    parts = [PartEntry(1, "blob"), PartEntry(2, "fragments"), PartEntry(3, "hidden")]
    res = compute_part_specs(labels, parts, {"min_visible_px": 400, "min_visible_frac": 0.0})
    by = {p.stencil: p for p in res.parts}
    assert by[2].total_px > 400 and by[2].largest_cc_px < 400
    assert by[1].visible and not by[2].visible and not by[3].visible
    assert by[1].largest_cc_px == 2500 and by[1].bbox == (10, 10, 50, 50)
    assert by[1].full_mask(labels.shape).sum() == 2500
    assert by[3].total_px == 0


def test_visibility_threshold_frac_dominates():
    assert visibility_threshold(10_000_000, {"min_visible_px": 2000, "min_visible_frac": 0.0005}) == 5000
    assert visibility_threshold(1_000_000, {"min_visible_px": 2000, "min_visible_frac": 0.0005}) == 2000


def test_unknown_mask_labels_reported():
    labels = np.zeros((10, 10), np.uint8)
    labels[0, 0] = 9
    res = compute_part_specs(labels, [PartEntry(1, "a")], {"min_visible_px": 1})
    assert res.unknown_labels == {9: 1}


# ---------------------------------------------------------------- real data (plan section 2.3)

@pytest.fixture(scope="module")
def case1():
    cfg = load_config(CASE1)
    case = load_case(cfg)
    return cfg, case, compute_part_specs(case.labels, case.parts, cfg["visibility"])


@pytest.fixture(scope="module")
def case2():
    cfg = load_config(CASE2)
    case = load_case(cfg)
    return cfg, case, compute_part_specs(case.labels, case.parts, cfg["visibility"])


def _expected_visible(cfg) -> set[int]:
    with open(cfg["data"]["expected"], encoding="utf-8") as f:
        return set(yaml.safe_load(f)["visible_stencils"])


@needs_data
@pytest.mark.data
def test_case1_loads(case1):
    _, case, res = case1
    assert case.labels.shape == (3024, 4032)
    assert case.json_key == "Mask_00_00.bmp" and len(case.parts) == 32
    assert res.assembly_area == 2_916_341 and res.threshold_px == 2000
    assert res.unknown_labels == {}


@needs_data
@pytest.mark.data
def test_case2_json_key_mismatch_handled(case2):
    _, case, res = case2
    assert case.labels.shape == (2176, 2902)
    assert case.json_key == "0000_00.bmp" and len(case.parts) == 32
    assert res.assembly_area == 2_292_258 and res.threshold_px == 2000


@needs_data
@pytest.mark.data
def test_case1_visible_set(case1):
    cfg, _, res = case1
    visible = {p.stencil for p in res.visible}
    assert visible == _expected_visible(cfg)
    assert len(visible) == 14


@needs_data
@pytest.mark.data
def test_case2_visible_set(case2):
    cfg, _, res = case2
    visible = {p.stencil for p in res.visible}
    assert visible == _expected_visible(cfg)
    assert len(visible) == 8


@needs_data
@pytest.mark.data
def test_borderline_parts_decided_by_rule(case1, case2):
    """Decision 3: .003 and both M10 bolts are checked; side_cover is NOT_VISIBLE."""
    c1 = {p.stencil: p for p in case1[2].parts}
    c2 = {p.stencil: p for p in case2[2].parts}
    assert c1[27].visible and c1[27].largest_cc_px == 3107          # hex nut .003, edge-on
    assert not c1[1].visible and c1[1].largest_cc_px == 181         # side_cover: 4,333 px total, 925 fragments
    assert c1[1].total_px == 4333 and c1[1].n_components == 925
    assert c2[15].visible and c2[15].largest_cc_px == 4079          # Bolts_M10_5
    assert c2[19].visible and c2[19].largest_cc_px == 4715          # Bolts_M10_1


@needs_data
@pytest.mark.data
def test_fully_hidden_parts_have_zero_pixels(case1, case2):
    c1 = {p.stencil: p for p in case1[2].parts}
    c2 = {p.stencil: p for p in case2[2].parts}
    for s in (29, 30, 31):                                         # hex nuts .001, .002, .027
        assert c1[s].total_px == 0 and not c1[s].visible
    for s in (1, 3, 6, 10, 12, 13, 18, 20, 26, 27):
        assert c2[s].total_px == 0 and not c2[s].visible


@needs_data
@pytest.mark.data
def test_visibility_margin_is_wide(case1, case2):
    """Any threshold between ~200 and ~3,000 px gives the same split (plan 2.3)."""
    for _, _, res in (case1, case2):
        vis = min(p.largest_cc_px for p in res.visible)
        hidden = max(p.largest_cc_px for p in res.parts if not p.visible)
        assert vis >= 3000 and hidden <= 200


@needs_data
@pytest.mark.data
def test_case2_plate_bolts_are_verifiable(case2):
    """The four plate bolts (incl. the two missing ones, 30/31) must be checked, not hidden."""
    c2 = {p.stencil: p for p in case2[2].parts}
    for s in (28, 29, 30, 31):
        assert c2[s].visible and c2[s].n_components >= 1 and c2[s].largest_cc_px > 11_000


@needs_data
@pytest.mark.data
def test_preview_renders(case2):
    _, case, res = case2
    img = render_preview(case.labels, res, max_width=600)
    assert img.shape[1] == 600 and img.dtype == np.uint8
