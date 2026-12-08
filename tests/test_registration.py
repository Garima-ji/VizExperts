"""Phase 1 tests: registration components, gate, and results on the sample data."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from eval.measure_testimage2 import displacement, fit_circle_radial, rigid_fit
from vizexpert.config import load_config
from vizexpert.io.loader import load_case, read_image
from vizexpert.registration import register
from vizexpert.registration.homography import check_sanity, warp_points
from vizexpert.registration.quality import (anchor_labels, edge_distance_map, edge_rmse, label_boundary_points)
from vizexpert.registration.register import GATE_FAIL, GATE_PASS, GATE_WARN, gate_for

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data" / "AI_sample_CAD" / "Mask_00_00.bmp").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="sample data not present")
REG_CFG = load_config(ROOT / "configs" / "case1.yaml")["registration"]


# ---------------------------------------------------------------- synthetic scene

def _scene(h=600, w=800):
    """Label image: a 'box' (1) with two 'nuts' (2, 3) and a slot (0) cut out."""
    lab = np.zeros((h, w), np.uint8)
    cv2.rectangle(lab, (200, 120), (600, 480), 1, -1)
    cv2.rectangle(lab, (380, 160), (400, 300), 0, -1)
    cv2.circle(lab, (280, 220), 40, 2, -1)
    cv2.circle(lab, (520, 400), 35, 3, -1)
    return lab


def _render(lab, palette, bg):
    img = np.empty(lab.shape + (3,), np.uint8)
    img[:] = bg
    for v, col in palette.items():
        img[lab == v] = col
    return img


def _known_H():
    c, s = np.cos(np.radians(0.6)), np.sin(np.radians(0.6))
    return np.array([[1.01 * c, -1.01 * s, 9.0], [1.01 * s, 1.01 * c, -6.0], [2e-6, 1e-6, 1.0]])


def _synthetic_pair():
    lab = _scene()
    cad = _render(lab, {1: (150, 120, 40), 2: (40, 40, 40), 3: (40, 40, 40)}, (0, 0, 0))      # teal box, dark nuts
    rng = np.random.default_rng(0)
    tex = rng.integers(120, 220, lab.shape, dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (0, 0), 3)
    real_lab = cv2.warpPerspective(lab, _known_H(), lab.shape[::-1], flags=cv2.INTER_NEAREST)
    real = _render(real_lab, {1: (110, 110, 110), 2: (210, 210, 210), 3: (210, 210, 210)}, (0, 0, 0))
    real[real_lab == 0] = np.stack([tex] * 3, -1)[real_lab == 0]                               # textured background
    real = cv2.add(real, rng.integers(0, 12, real.shape, dtype=np.uint8))
    return cad, lab, real


def test_registration_recovers_known_homography():
    cad, lab, real = _synthetic_pair()
    r = register(cad, lab, real, REG_CFG)
    corners = np.array([[200, 120], [600, 120], [600, 480], [200, 480]], float)
    err = np.linalg.norm(warp_points(r.H, corners) - warp_points(_known_H(), corners), axis=1).max()
    assert err < 2.0, f"corner error {err:.2f}px via {r.method}"
    assert r.gate == GATE_PASS and r.edge_rmse < 2.0


def test_edge_rmse_zero_when_aligned_and_grows_with_offset():
    lab = _scene()
    edges = np.zeros(lab.shape, np.uint8)
    pts = label_boundary_points(lab, 1)
    edges[pts[:, 1].astype(int), pts[:, 0].astype(int)] = 255
    dist = edge_distance_map(edges)
    assert edge_rmse(np.eye(3), pts, dist) < 0.5
    T = np.array([[1, 0, 6.0], [0, 1, 0], [0, 0, 1]])
    assert edge_rmse(T, pts, dist) > 3.0


def test_anchor_boundaries_exclude_small_parts():
    lab = _scene()
    anchors = anchor_labels(lab, 0.05)
    assert anchors == {1}
    pts = label_boundary_points(lab, 1, only_labels=anchors)
    vals = {(int(lab[int(y), int(x)])) for x, y in pts}
    assert 2 not in vals and 3 not in vals                       # nut outlines are not anchor boundaries
    assert len(pts) < len(label_boundary_points(lab, 1))


def test_sanity_rejects_large_rotation_and_scale():
    quad = np.array([[200, 120], [600, 120], [600, 480], [200, 480]], float)
    ok, _, _ = check_sanity(np.eye(3), quad, 1000, 0.15, 10, 0.1)
    assert ok
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    ok, msgs, _ = check_sanity(rot, quad, 1000, 0.15, 10, 1.0)
    assert not ok and any("rotation" in m for m in msgs)
    ok, msgs, _ = check_sanity(np.diag([1.4, 1.4, 1.0]), quad, 1000, 0.15, 10, 1.0)
    assert not ok and any("scale" in m for m in msgs)


def test_gate_tiers():
    cfg = {"gate_pass_rmse_px": 5.0, "gate_fail_rmse_px": 10.0}
    assert gate_for(4.9, True, cfg) == GATE_PASS
    assert gate_for(7.0, True, cfg) == GATE_WARN
    assert gate_for(10.0, True, cfg) == GATE_WARN
    assert gate_for(10.5, True, cfg) == GATE_FAIL
    assert gate_for(2.0, False, cfg) == GATE_FAIL                  # failed sanity limits
    assert gate_for(float("inf"), True, cfg) == GATE_FAIL


# ---------------------------------------------------------------- TestImage2 measurement tools

def test_rigid_fit_recovers_rotation_about_offset_centre():
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 255, (500, 500), dtype=np.uint8), (0, 0), 2)
    cv2.circle(img, (250, 250), 100, 230, 6)
    cv2.putText(img, "AB", (200, 270), cv2.FONT_HERSHEY_SIMPLEX, 2, 30, 5)
    M = cv2.getRotationMatrix2D((256.0, 247.0), -70.0, 1.0)        # 70 deg clockwise about a nearby point
    M[:, 2] += (2.0, 3.0)
    test = cv2.warpAffine(img, M, (500, 500), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    fit = rigid_fit(img, test, (250, 250), radius=110, search=30)
    assert abs(fit["angle_cw_deg"] - 70.0) < 0.5 and fit["score"] > 0.95
    true_d = M @ np.array([250, 250, 1.0]) - np.array([250, 250])
    assert np.allclose(displacement(fit["M"], (250, 250)), true_d, atol=1.5)


def test_fit_circle_radial():
    img = np.full((400, 400), 90, np.uint8)
    cv2.circle(img, (205, 190), 120, 220, -1)
    c = fit_circle_radial(img, (195, 200), 90, 160)
    assert abs(c["cx"] - 205) < 1.5 and abs(c["cy"] - 190) < 1.5 and abs(c["r"] - 120) < 1.5


# ---------------------------------------------------------------- sample data (Phase 1 acceptance)

@pytest.fixture(scope="module")
def case1_regs():
    cfg = load_config(ROOT / "configs" / "case1.yaml")
    case = load_case(cfg)
    out = {}
    for p in cfg["data"]["real_images"]:
        real, _ = read_image(p)
        out[Path(p).stem] = register(case.cad_bgr, case.labels, real, cfg["registration"])
    return case, out


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_case1_all_photos_pass_gate(case1_regs):
    _, regs = case1_regs
    for stem, r in regs.items():
        assert r.gate == GATE_PASS, f"{stem}: {r.gate} edge={r.edge_rmse:.2f}"
        assert r.sanity_ok


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_case1_photos_give_same_H(case1_regs):
    case, regs = case1_regs
    ys, xs = np.nonzero(case.labels)
    quad = np.array([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]], float)
    ref = warp_points(regs["BG_00"].H, quad)
    for stem, r in regs.items():
        assert np.linalg.norm(warp_points(r.H, quad) - ref, axis=1).max() < 2.0, stem


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_case2_passes_gate():
    cfg = load_config(ROOT / "configs" / "case2.yaml")
    case = load_case(cfg)
    real, _ = read_image(cfg["data"]["real_images"][0])
    r = register(case.cad_bgr, case.labels, real, cfg["registration"])
    assert r.gate == GATE_PASS and r.edge_rmse < 5.0
    assert set(r.anchors) == {2, 32}                               # box + plate
