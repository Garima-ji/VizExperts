"""PipelineResult -> report.json, report.csv and the figures.

report.json: metadata, config, registration QA, scale (+ caveat), parallax model, summary and
one record per JSON part (NOT_VISIBLE parts included). Validated against
vizexpert.report.schema before it is written.
report.csv: the same per-part records, flattened (first line: the mm caveat, '#'-prefixed).
"""

from __future__ import annotations

import csv
import io
import datetime as _dt
import json
from pathlib import Path

import numpy as np

from vizexpert.report.schema import SCHEMA_VERSION, validate

MM_NOTE = "mm values are approximate and valid only for parts on the front-face plane (perspective)"
DEFECTS = ("MISSING", "ANOMALY", "SHIFTED", "WRONG_SIZE")

CSV_COLUMNS = ["image", "mode", "stencil", "name", "visible", "largest_cc_px", "symmetry", "front_face", "status",
               "presence_status", "location_status", "status_cad_only", "emptiness", "hole", "cad_match",
               "score_dino", "score_ref", "fused", "dx", "dy", "shift_px", "shift_mm", "shift_threshold_px",
               "shift_reliable", "scale", "size_tolerance", "angle_err_deg", "match_conf", "reason",
               "location_reason"]


def _n(v, nd=3):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if np.isfinite(v) else None


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.generic):
        return o.item()
    return o


ROOT = Path(__file__).resolve().parents[2]


def rel_path(path) -> str | None:
    """Path relative to the project root when inside it, else just the file name: never an
    absolute user path in a report."""
    if path is None:
        return None
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def _strip_paths(o):
    if isinstance(o, dict):
        return {k: _strip_paths(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_strip_paths(v) for v in o]
    if isinstance(o, Path) or (isinstance(o, str) and (":\\" in o or ":/" in o or o.startswith("/"))
                               and Path(o).suffix):
        return rel_path(o)
    return o


def summary(res) -> dict:
    if not res.ok:
        return {"verdict": "REGISTRATION_FAILED", "counts": {}, "n_parts": len(res.case.parts), "n_checked": 0,
                "defects": [], "review": []}
    rs = res.results()
    counts: dict[str, int] = {}
    for r in rs:
        k = "PRESENT_LOCATION_NOT_CHECKED" if r.status == "PRESENT" else r.status
        counts[k] = counts.get(k, 0) + 1
    nv = sum(1 for r in res.rois if not r.visible)
    if nv:
        counts["NOT_VISIBLE"] = nv
    defects = [f"{r.stencil} {r.name}: {r.status}" for r in rs if r.status in DEFECTS]
    review = [f"{r.stencil} {r.name}: {r.status}" for r in rs if r.status == "UNCERTAIN"]
    verdict = "DEFECTS_FOUND" if defects else ("REVIEW" if review else "ALL_OK")
    return {"verdict": verdict, "counts": counts, "n_parts": len(res.rois), "n_checked": len(rs),
            "defects": defects, "review": review}


def part_records(res) -> list[dict]:
    specs = {p.stencil: p for p in res.visibility.parts}
    if not res.ok:
        return [_record_unchecked(p, "registration failed: no part statuses") for p in res.visibility.parts]
    mode = res.mode
    decs = {d.stencil: d for d in res.presence[mode]}
    cad = {d.stencil: d for d in res.presence["cad_only"]}
    locs = {r.stencil: r for r in res.results()}
    cad_locs = {r.stencil: r for r in res.results("cad_only")}
    out = []
    for roi in res.rois:
        sp = specs[roi.stencil]
        d = decs.get(roi.stencil)
        lr = locs.get(roi.stencil)
        s = d.signals if d is not None else None
        rec = {
            "stencil": roi.stencil, "name": roi.name, "visible": bool(roi.visible),
            "largest_cc_px": int(sp.largest_cc_px), "symmetry": roi.symmetry,
            "front_face": bool(lr.front_face) if lr else False,
            "status": lr.status if lr else (d.status if d else "NOT_VISIBLE"),
            "presence_status": d.status if d else "NOT_VISIBLE",
            "location_status": lr.location_status if lr else None,
            "status_cad_only": (cad_locs[roi.stencil].status if roi.stencil in cad_locs else cad[roi.stencil].status)
            if mode == "with_reference" and roi.stencil in cad else None,
            "label": lr.label if lr else f"{roi.stencil} {d.status if d else 'NOT_VISIBLE'}",
            "reason": (lr.reason if lr and lr.phase3 == "PRESENT" else (d.reason if d else roi.reason)) or roi.reason,
            "location_reason": lr.location_reason if lr else "",
            "rests_on": d.rests_on if d else None,
            "expected_bbox": [int(v) for v in roi.bbox] if roi.bbox else None,
            "signals": {
                "emptiness": _n(s.s0) if s is not None and s.s0_valid and not s.structural else None,
                "hole": bool(s.hole) if s is not None and not s.structural else None,
                "cad_match": _n(s.s1) if s is not None and not s.structural else None,
                "score_dino": _n(s.s2) if s is not None and s.s2 is not None else None,
                "score_dino_vs_cad": _n(s.extra.get("s2_cad")) if s is not None else None,
                "score_ref": _n(s.s4) if s is not None and s.s4 is not None else None,
                "fused": _n(d.fused) if d is not None and d.fused is not None and s is not None
                and not s.structural else None,
            },
            "location": {
                "dx": _n(lr.dx, 1) if lr else None, "dy": _n(lr.dy, 1) if lr else None,
                "raw_dx": _n(lr.raw_dx, 1) if lr else None, "raw_dy": _n(lr.raw_dy, 1) if lr else None,
                "shift_px": _n(lr.shift_px, 1) if lr else None, "shift_mm": _n(lr.shift_mm, 2) if lr else None,
                "shift_threshold_px": _n(lr.threshold_px, 1) if lr else None,
                "shift_reliable": bool(lr.shift_reliable) if lr else False,
                "scale": _n(lr.scale, 3) if lr else None, "size_tolerance": _n(lr.size_tolerance, 2) if lr else None,
                "angle_err_deg": _n(lr.angle_deg, 1) if lr else None,
                "match_conf": _n(lr.match_conf, 2) if lr else None,
                "d_eq_px": _n(lr.d_eq_px, 1) if lr else None,
            },
        }
        out.append(rec)
    return out


def _record_unchecked(p, reason: str) -> dict:
    return {"stencil": p.stencil, "name": p.name, "visible": bool(p.visible), "largest_cc_px": int(p.largest_cc_px),
            "symmetry": "", "front_face": False, "status": "NOT_CHECKED", "presence_status": "NOT_CHECKED",
            "location_status": None, "status_cad_only": None, "label": f"{p.stencil} NOT_CHECKED",
            "reason": reason, "location_reason": "", "rests_on": None, "expected_bbox": None,
            "signals": {k: None for k in ("emptiness", "hole", "cad_match", "score_dino", "score_dino_vs_cad",
                                          "score_ref", "fused")},
            "location": {**{k: None for k in ("dx", "dy", "raw_dx", "raw_dy", "shift_px", "shift_mm",
                                              "shift_threshold_px", "scale", "size_tolerance", "angle_err_deg",
                                              "match_conf", "d_eq_px")}, "shift_reliable": False}}


def build_report(res) -> dict:
    reg = res.registration
    loc = res.location.get(res.mode) if res.ok else None
    sc = res.cfg.get("scale") or {}
    model = loc["model"] if loc else None
    doc = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "tool": "vizexpert", "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "case_name": res.case.name, "image": rel_path(res.image_path), "image_size": list(res.real_bgr.shape[:2]),
            "cad": rel_path(res.case.paths["cad"]), "mask": rel_path(res.case.paths["mask"]),
            "parts_json": rel_path(res.case.paths["parts_json"]), "json_key": res.case.json_key,
            "reference": rel_path(res.reference_path), "mode": res.mode,
            "s2_dinov2": bool(res.s2_used),
            "runtime_s": {k: round(v, 1) for k, v in res.timings.items()},
        },
        "config": _strip_paths(_jsonable({k: v for k, v in res.cfg.items() if k != "data"})),
        "registration": {
            "gate": reg.gate, "method": reg.method, "edge_rmse_px": _n(reg.edge_rmse, 2),
            "edge_coverage": _n(reg.edge_coverage, 3),
            # H maps CAD to the analysed image (image_size): the photo itself, or the photo turned
            # upright when the camera was rotated (rotation_path rot90x*/warp)
            "messages": list(reg.messages) + ([f"analysed turned upright ({reg.rotation_path}): image_size, H and "
                                               f"part coordinates refer to the upright photo"]
                                              if reg.rotation_path not in ("off", "identity", "failed", None) else []),
            "H": [[float(v) for v in row] for row in (res.analysis_H if res.analysis_H is not None else reg.H)],
            "seconds": round(float(reg.seconds), 1), "from_cache": bool(res.registration_cached),
            # global in-plane rotation of the photo vs the CAD (camera rotated); part angles are relative
            # to the registered frame, i.e. this rotation is already subtracted from them
            "rotation_deg": _n(reg.rotation_deg, 2), "rotation_path": reg.rotation_path,
        },
        "scale": {
            "mm_per_px": _n(loc["mm_per_px_used"], 5) if loc else None, "approximate": True,
            "note": MM_NOTE, "across_flats_mm": _n(sc.get("across_flats_mm"), 2),
            "reference_stencils": [int(v) for v in sc.get("reference_stencils") or []],
            "measured_across_flats_px": {str(k): round(float(v), 1) for k, v in (loc["af_px"] if loc else {}).items()},
        },
        "parallax": {
            "model": model.kind if model else "none",
            "params": [float(v) for v in model.params] if model else [],
            "fitted_on": [int(v) for v in model.used] if model else [],
        },
        "summary": summary(res),
        "parts": part_records(res),
        # information only: never used by the gate, the statuses or the summary
        "debug": {"registration": {"n_matches": int(reg.n_matches), "n_inliers": int(reg.n_inliers),
                                   "inlier_rmse_px": _n(reg.inlier_rmse, 2),
                                   "note": "guided-SIFT correspondences consistent with the final H; "
                                           "information only, not used by the gate or any status"}},
    }
    validate(doc)
    return doc


def csv_rows(doc: dict) -> list[dict]:
    rows = []
    for p in doc["parts"]:
        rows.append({"image": Path(doc["metadata"]["image"]).name, "mode": doc["metadata"]["mode"],
                     **{k: p[k] for k in ("stencil", "name", "visible", "largest_cc_px", "symmetry", "front_face",
                                          "status", "presence_status", "location_status", "status_cad_only",
                                          "reason", "location_reason")},
                     **{k: p["signals"][k] for k in ("emptiness", "hole", "cad_match", "score_dino", "score_ref",
                                                      "fused")},
                     **{k: p["location"][k] for k in ("dx", "dy", "shift_px", "shift_mm", "shift_threshold_px",
                                                       "shift_reliable", "scale", "size_tolerance", "angle_err_deg",
                                                       "match_conf")}})
    return rows


def csv_text(rows: list[dict]) -> str:
    """report.csv content (the mm caveat as a comment line, then the table)."""
    buf = io.StringIO(newline="")
    buf.write(f"# {MM_NOTE}\n")
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    w.writeheader()
    w.writerows({k: r.get(k) for k in CSV_COLUMNS} for r in rows)
    return buf.getvalue()


def json_text(doc: dict) -> str:
    """report.json content."""
    return json.dumps(doc, indent=1)


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(csv_text(rows))


def write_report(res, out_dir: str | Path, figures: bool = True) -> dict:
    """Write report.json, report.csv and (optionally) overlay.png, panel.png, tiles.png.
    Returns {"report": doc, "paths": {...}}."""
    from vizexpert.viz.overlay import save_png
    from vizexpert.viz.result import panel, result_overlay, zoom_tiles
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = build_report(res)
    paths = {"report_json": out_dir / "report.json", "report_csv": out_dir / "report.csv"}
    paths["report_json"].write_text(json_text(doc), encoding="utf-8")
    write_csv(csv_rows(doc), paths["report_csv"])
    if figures:
        ov = result_overlay(res)
        paths["overlay"] = save_png(out_dir / "overlay.png", ov)
        paths["panel"] = save_png(out_dir / "panel.png", panel(res, ov))
        tiles = zoom_tiles(res)
        if tiles is not None:
            paths["tiles"] = save_png(out_dir / "tiles.png", tiles)
    return {"report": doc, "paths": paths}
