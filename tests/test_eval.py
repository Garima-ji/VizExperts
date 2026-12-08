"""Phase 6: frozen settings, synthetic generator, metric helpers (all fast, no photos needed)."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from eval.evaluate import auc, best_threshold, norm
from eval.synth_defects import Base, candidates, complete_base, fill_surface, group_of, make_sample, root_of
from vizexpert.config import FrozenConfigError, load_config, load_frozen

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_frozen_v3_matches_live_config(case):
    """The live config = frozen v3 (final detector) + the in-plane rotation search (registration only)."""
    fz, live = load_frozen(CFG / f"{case}.yaml", CFG / "frozen_v3.yaml"), load_config(CFG / f"{case}.yaml")
    assert fz["frozen"]["version"] == "v3"
    reg_live = {k: v for k, v in live["registration"].items() if not k.startswith("rotation_")}
    assert reg_live == fz["registration"]
    for k, v in live.items():
        if k not in ("data", "config_path", "case_name", "registration"):
            assert fz[k] == v, k


def test_v3_is_v2_without_change_5():
    v2, v3 = load_frozen(CFG / "case1.yaml", CFG / "frozen_v2.yaml"), load_frozen(CFG / "case1.yaml", CFG / "frozen_v3.yaml")
    assert _diff(v2, v3) - {"frozen.version", "frozen.sha256", "frozen.file"} == {"locate.hex_coarse_rot_step_deg"}


def _diff(a, b, path=""):
    out = set()
    for k in set(a) | set(b):
        if isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
            out |= _diff(a[k], b[k], f"{path}{k}.")
        elif a.get(k) != b.get(k):
            out.add(f"{path}{k}")
    return out


def test_v1_v2_differ_only_by_the_approved_changes():
    v1, v2 = load_frozen(CFG / "case1.yaml"), load_frozen(CFG / "case1.yaml", CFG / "frozen_v2.yaml")
    assert v1["status"]["size_tolerance"]["hex"] == 0.15 and v1["status"]["conf_min"] == 0.42
    assert v1["presence"]["s2_lo"] == 0.57
    assert _diff(v1, v2) - {"frozen.version", "frozen.sha256", "frozen.file"} == {
        "status.precedence",                                              # 1
        "presence.s2_lo", "presence.s2_hi",                               # 2
        "presence.anomaly_signals",                                       # 3
        "presence.signal_preblur_sigma", "presence.s2_child_sweep",       # 4
        "locate.hex_coarse_rot_step_deg"}                                  # 5


def test_frozen_tampering_refused(tmp_path):
    for f in ("frozen_v1.yaml", "frozen_v1.lock.json"):
        shutil.copy(CFG / f, tmp_path / f)
    fz = tmp_path / "frozen_v1.yaml"
    load_frozen(CFG / "case1.yaml", fz)                       # an unmodified copy loads
    fz.write_bytes(fz.read_bytes().replace(b"conf_min: 0.42", b"conf_min: 0.30"))
    with pytest.raises(FrozenConfigError):
        load_frozen(CFG / "case1.yaml", fz)


def test_frozen_hash_ignores_line_endings(tmp_path):
    for f in ("frozen_v1.yaml", "frozen_v1.lock.json"):
        shutil.copy(CFG / f, tmp_path / f)
    fz = tmp_path / "frozen_v1.yaml"
    fz.write_bytes(fz.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))   # git CRLF checkout
    load_frozen(CFG / "case1.yaml", fz)


def _toy_base() -> Base:
    """A washer (1) with a nut (2) on it and a standalone washer (3) on a grey plate."""
    h, w = 700, 1000
    img = np.full((h, w, 3), 110, np.uint8)
    img += np.random.default_rng(0).integers(0, 8, (h, w, 3), dtype=np.uint8)
    masks, centers = {}, {}
    for st, (cx, cy, r, col) in {1: (250, 350, 60, 180), 2: (250, 350, 32, 210), 3: (650, 350, 50, 180)}.items():
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (cx, cy), r, 1, -1)
        img[m.astype(bool)] = col
        x0, y0 = cx - r, cy - r
        masks[st] = ((x0, y0, 2 * r + 1, 2 * r + 1), m[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1].astype(bool))
        centers[st] = (cx, cy)
    b = Base("case1", "toy.png", img, {1: "OK", 2: "OK", 3: "OK"}, [1, 2, 3], set(), {1, 2, 3}, {1: [2]},
             masks, centers, {1: 12.0, 2: 20.0, 3: 12.0}, {1: 0.10, 2: 0.15, 3: 0.10},
             {1: (140, 240, 360, 460), 2: (160, 260, 340, 440), 3: (550, 250, 750, 450)},
             symmetry={1: "circular", 2: "hex", 3: "circular"})
    wl = np.full((h, w), 9, np.uint8)                          # 9 = the plate (parent)
    for st in (1, 3):
        wl[_unpack(masks[st], (h, w))] = st
    wl[_unpack(masks[2], (h, w))] = 2
    return complete_base(b, wl, {9})


def _unpack(bc, shape):
    m = np.zeros(shape, bool)
    (x, y, bw, bh), crop = bc
    m[y:y + bh, x:x + bw] = crop
    return m


def test_stack_helpers():
    b = _toy_base()
    assert root_of(b, 2) == 1 and root_of(b, 3) == 3
    assert sorted(group_of(b, 1)) == [1, 2]


def test_make_sample_deterministic_and_labelled():
    bases = {"case1": _toy_base(), "case2": _toy_base()}
    seen = set()
    for i in range(40):
        a, sa = make_sample(bases, 7, i)
        b, sb = make_sample(bases, 7, i)
        assert sa == sb and np.array_equal(a, b)                       # regenerable from (seed, index)
        seen.add(sa["type"])
        exp = sa["expected"]
        if sa["type"] == "remove":
            assert all(exp[str(k)] == "MISSING" for k in sa["params"]["parts"])
            assert sa["target"] != 2                                    # never a nut alone
        if sa["type"] == "rotate180":
            assert sa["target"] == 2 and not sa["defect"]               # hex faces only, non-defect
        if sa["type"] in ("shift_sub", "shift_above"):
            parts = sa["params"]["parts"]
            if 2 in parts or 1 in parts:
                assert sorted(parts) == [1, 2]                         # the whole stack moves
            want = "OK" if sa["type"] == "shift_sub" else "SHIFTED"
            assert all(exp[str(k)] == want for k in parts)
        if not sa["defect"]:
            assert all(v == "OK" for v in exp.values())
    assert {"remove", "shift_above", "scale", "scribble"} <= seen


def test_fill_surface_leaves_bare_plate():
    b = _toy_base()
    hole = np.zeros(b.real.shape[:2], np.uint8)
    hole[_unpack(b.full[3], hole.shape)] = 1
    out, info = fill_surface(b, b.real, hole)
    assert info["fill"] == "patch"
    plate = b.real[5:60, 5:60].reshape(-1, 3).mean(0)
    assert np.abs(out[hole > 0].reshape(-1, 3).mean(0) - plate).max() < 6      # the washer is gone
    assert candidates(b, "remove") == [1, 3] and candidates(b, "rotate180") == [2]


def test_metric_helpers():
    assert auc([3, 4, 5], [0, 1, 2]) == 1.0 and auc([0, 1], [0, 1]) == 0.5
    t, ba = best_threshold(np.array([3.0, 4, 5]), np.array([0.0, 1, 2]))
    assert ba == 1.0 and 2 < t <= 3
    assert norm("PRESENT") == "OK" and norm("SHIFTED") == "SHIFTED"
