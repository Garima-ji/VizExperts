"""Phase 5 tests: report schema, registration cache, CLI end to end."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from vizexpert.report import schema
from vizexpert.report.writer import CSV_COLUMNS, MM_NOTE

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data" / "AI_sample_CAD" / "Mask_00_00.bmp").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="sample data not present")


def _part(**kw):
    p = {"stencil": 5, "name": "nut", "visible": True, "largest_cc_px": 5000, "symmetry": "hex", "front_face": True,
         "status": "OK", "presence_status": "PRESENT", "location_status": "OK", "status_cad_only": None,
         "label": "5 OK", "reason": "", "location_reason": "", "rests_on": None, "expected_bbox": [1, 2, 3, 4],
         "signals": {k: None for k in ("emptiness", "hole", "cad_match", "score_dino", "score_dino_vs_cad",
                                       "score_ref", "fused")},
         "location": {**{k: None for k in ("dx", "dy", "raw_dx", "raw_dy", "shift_px", "shift_mm",
                                           "shift_threshold_px", "scale", "size_tolerance", "angle_err_deg",
                                           "match_conf", "d_eq_px")}, "shift_reliable": False}}
    p.update(kw)
    return p


def _doc():
    return {"schema_version": schema.SCHEMA_VERSION,
            "metadata": {"tool": "vizexpert", "created": "x", "case_name": "c", "image": "a.png", "image_size": [1, 2],
                         "cad": "c", "mask": "m", "parts_json": "j", "json_key": "k", "reference": None,
                         "mode": "cad_only", "s2_dinov2": False, "runtime_s": {}},
            "config": {}, "registration": {"gate": "PASS", "method": "m", "edge_rmse_px": 1.0, "edge_coverage": 0.5,
                                           "messages": [],
                                           "H": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], "seconds": 1.0,
                                           "from_cache": False, "rotation_deg": 0.0, "rotation_path": "identity"},
            "scale": {"mm_per_px": 0.1, "approximate": True, "note": MM_NOTE, "across_flats_mm": 16,
                      "reference_stencils": [5], "measured_across_flats_px": {}},
            "parallax": {"model": "none", "params": [], "fitted_on": []},
            "summary": {"verdict": "ALL_OK", "counts": {"OK": 1}, "n_parts": 1, "n_checked": 1, "defects": [],
                        "review": []},
            "parts": [_part()], "debug": {}}


def test_schema_accepts_valid_report():
    schema.validate(_doc())


@pytest.mark.parametrize("mutate", [
    lambda d: d["parts"][0].update(status="FINE"),                     # unknown status
    lambda d: d["parts"][0].pop("location_status"),                    # missing field
    lambda d: d["parts"][0]["location"].update(extra=1),               # unexpected field
    lambda d: d["scale"].update(approximate=False),                    # mm must be flagged approximate
    lambda d: d["registration"].update(gate="MAYBE"),
    lambda d: d["parts"][0].update(stencil=0),
])
def test_schema_rejects(mutate):
    d = copy.deepcopy(_doc())
    mutate(d)
    with pytest.raises(ValueError):
        schema.validate(d)


def test_registration_cache_roundtrip(tmp_path, monkeypatch):
    from vizexpert.registration import cache
    from vizexpert.registration.register import RegistrationResult
    calls = []

    def fake_register(cad, labels, real, cfg):
        calls.append(1)
        return RegistrationResult(np.eye(3) * 2, "m", "PASS", 3, 2, 0.5, 1.5, 0.6, 1.6, 2.0, True, ["x"], [], [1], 9.0)

    monkeypatch.setattr(cache, "register", fake_register)
    a = np.zeros((4, 4, 3), np.uint8)
    lab = np.zeros((4, 4), np.uint8)
    r1, hit1 = cache.register_cached(a, lab, a, {"k": 1}, tmp_path)
    r2, hit2 = cache.register_cached(a, lab, a, {"k": 1}, tmp_path)
    assert (hit1, hit2) == (False, True) and len(calls) == 1
    assert np.array_equal(r1.H, r2.H) and r2.gate == "PASS" and r2.edge_rmse == 1.5
    b = a.copy()
    b[0, 0] = 1
    assert cache.cache_key(a, lab, a, {"k": 1}) != cache.cache_key(a, lab, b, {"k": 1})   # photo changed
    assert cache.cache_key(a, lab, a, {"k": 1}) != cache.cache_key(a, lab, a, {"k": 2})   # settings changed
    cache.register_cached(a, lab, b, {"k": 1}, tmp_path)
    assert len(calls) == 2


@needs_data
@pytest.mark.data
@pytest.mark.slow
def test_cli_case2_end_to_end(tmp_path):
    import run
    code = run.main(["--config", str(ROOT / "configs" / "case2.yaml"), "--batch", "--no-s2", "--out", str(tmp_path)])
    assert code == 1                                                   # the two empty holes are defects
    d = tmp_path / "case2" / "BG_00"
    doc = json.loads((d / "report.json").read_text(encoding="utf-8"))
    schema.validate(doc)
    st = {p["stencil"]: p for p in doc["parts"]}
    assert st[30]["status"] == "MISSING" and st[31]["status"] == "MISSING"
    assert st[28]["status"] == "OK" and st[29]["status"] == "OK"
    assert st[15]["status"] == "PRESENT" and st[15]["location_status"] == "NOT_ASSESSED"
    assert doc["summary"]["verdict"] == "DEFECTS_FOUND" and doc["scale"]["approximate"] is True
    assert doc["summary"]["counts"]["PRESENT_LOCATION_NOT_CHECKED"] == 2 and "PRESENT" not in doc["summary"]["counts"]
    assert "n_inliers" not in doc["registration"] and "n_inliers" in doc["debug"]["registration"]
    # no absolute user paths anywhere in the report
    text = json.dumps(doc)
    assert str(ROOT) not in text and str(ROOT).replace("\\", "\\\\") not in text and "Users" not in text
    assert doc["metadata"]["image"] == "data/AI_sample_CAD/TestCase2/BG_00.png"
    assert sum(p["status"] == "NOT_VISIBLE" for p in doc["parts"]) == 24
    lines = (d / "report.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == f"# {MM_NOTE}"
    assert next(csv.reader([lines[1]])) == CSV_COLUMNS
    for f in ("overlay.png", "panel.png", "tiles.png"):
        assert (d / f).exists()
    assert (tmp_path / "case2" / "batch_summary.csv").exists()
