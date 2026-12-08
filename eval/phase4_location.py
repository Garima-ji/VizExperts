"""Phase 4 report: location & size for all 5 sample photos (on top of the Phase 3 decisions).

    python -m eval.phase4_location [--out outputs/phase4] [--fresh-registration] [--no-s2]

Per part: raw and parallax-corrected dx/dy, shift (px, mm), threshold, scale, angle (mod
the symmetry period), match_conf and the final status in CAD-only and with-reference mode.
Also: the parallax model per photo, the BG_00 residual shift, mm_per_px from the hex
across-flats and the implied part sizes, the TestImage2 shift vs the Phase 1 real-to-real
measurement, and the runtime per image (registration / presence / location).

`--fresh-registration` ignores the H cache so the runtime includes registration.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from eval.phase3_features import CACHE, iter_images, registered
from eval.phase3_presence import load_s2
from vizexpert.geometry.measure import across_flats_px
from vizexpert.geometry.pipeline import locate_all, location
from vizexpert.presence.pipeline import presence
from vizexpert.viz.overlay import downscale, put_label, save_png, status_legend, status_overlay

ROOT = Path(__file__).resolve().parents[1]


def _f(v, nd=1):
    return None if v is None else round(float(v), nd)


def run(out_dir: Path, s2_model="auto", images: bool = True, verbose: bool = True,
        fresh_registration: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, photos, timing = [], [], []
    if fresh_registration:
        for f in CACHE.glob("*_H.json"):
            f.unlink()
    t_model = 0.0
    for case_name in ("case1", "case2"):
        ref = None
        t0 = time.perf_counter()
        for cfg, case, vis, exp, p, real, H, gate, rmse, rois in iter_images(case_name):
            t_reg = time.perf_counter() - t0                 # registration (+ ROI projection; ~0 when cached)
            if cfg["data"].get("reference") and ref is None:
                rr, rH, _, _ = registered(case_name, cfg, case, Path(cfg["data"]["reference"]))
                ref = (rr, rH)
            if s2_model == "auto":
                tm = time.perf_counter()
                s2_model = load_s2(cfg["presence"])
                t_model = time.perf_counter() - tm
            t1 = time.perf_counter()
            res = presence(real, case.labels, H, rois, cfg, ref, s2_model, case.cad_bgr)
            t_pres = time.perf_counter() - t1
            t2 = time.perf_counter()
            ctx = res["ctx"]
            p3_cad = {d.stencil: d.status for d in res["cad_only"]}
            locs = locate_all(ctx, rois, cfg, p3_cad)
            per_mode = {}
            for mode in ("cad_only", "with_reference"):
                if res[mode] is None:
                    continue
                phase3 = {d.stencil: d.status for d in res[mode] if d.status != "NOT_VISIBLE"}
                per_mode[mode] = location(rois, locs, phase3, rmse, cfg, ctx.parents)
            t_loc = time.perf_counter() - t2
            timing.append({"case": case_name, "image": p.name, "registration_s": _f(t_reg),
                           "presence_s": _f(t_pres), "location_s": _f(t_loc),
                           "total_s": _f(t_reg + t_pres + t_loc)})
            main = per_mode["cad_only"]
            m = main["model"]
            photos.append({"case": case_name, "image": p.name, "reg_rmse": _f(rmse, 2),
                           "parallax": {"kind": m.kind, "n_parts": m.n_parts, "fitted_on": m.used,
                                        "params": [round(float(v), 5) for v in m.params]},
                           "mm_per_px": _f(main["mm_per_px"], 4),
                           "af_px": {int(k): _f(v) for k, v in main["af_px"].items()}})
            by_mode = {mode: {r.stencil: r for r in v["results"]} for mode, v in per_mode.items()}
            exp_img = exp["images"][p.name]
            non_ok = {int(k): v for k, v in exp_img["non_ok"].items()}
            for r in main["results"]:
                ref_r = by_mode.get("with_reference", {}).get(r.stencil)
                loc = locs.get(r.stencil)
                rows.append({"case": case_name, "image": p.name, "stencil": r.stencil, "name": r.name,
                             "symmetry": r.symmetry, "front_face": r.front_face, "raw_dx": _f(r.raw_dx), "raw_dy": _f(r.raw_dy),
                             "dx": _f(r.dx), "dy": _f(r.dy), "shift_px": _f(r.shift_px),
                             "shift_mm": _f(r.shift_mm, 2), "threshold_px": _f(r.threshold_px),
                             "scale": _f(r.scale, 3), "angle_deg": _f(r.angle_deg),
                             "match_conf": _f(r.match_conf, 2), "far_vs_near": None if loc is None else
                             _f(loc.alt_score - loc.score, 2),
                             "shift_reliable": r.shift_reliable, "size_tolerance": r.size_tolerance,
                             "phase3_cad": r.phase3, "location_status": r.location_status,
                             "status_cad": r.status, "reason_cad": r.reason,
                             "phase3_ref": None if ref_r is None else ref_r.phase3,
                             "status_ref": None if ref_r is None else ref_r.status,
                             "reason_ref": None if ref_r is None else ref_r.reason,
                             "expected": non_ok.get(r.stencil, "OK")})
            if images:
                for mode, v in per_mode.items():
                    ov = status_overlay(real, rois, v["results"])
                    for r in v["results"]:
                        if r.raw_dx is None or not r.shift_reliable:
                            continue
                        loc = locs[r.stencil]
                        a = tuple(int(round(c)) for c in loc.expected_center)
                        b = (int(round(a[0] + 4 * r.dx)), int(round(a[1] + 4 * r.dy)))   # residual x4
                        cv2.arrowedLine(ov, a, b, (255, 255, 255), 5, tipLength=0.25)
                    ov = downscale(ov, 1600)
                    put_label(ov, f"{case_name}/{p.name}  {mode.replace('_', '-')}  location & size "
                                  f"(arrows: residual shift x4)", (12, 30), 0.65)
                    status_legend(ov, ("OK", "PRESENT", "SHIFTED", "WRONG_SIZE", "MISSING", "ANOMALY", "UNCERTAIN"))
                    save_png(out_dir / f"{case_name}_{p.stem}_{mode}.png", ov)
            t0 = time.perf_counter()
    summary = summarize(rows, photos)
    keys = list(rows[0].keys())
    with open(out_dir / "location_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "location_table.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    out = {"photos": photos, "timing": timing, "dinov2_load_s": _f(t_model), "summary": summary}
    (out_dir / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if verbose:
        print_report(rows, out)
    return {"rows": rows, **out}


def summarize(rows: list[dict], photos: list[dict]) -> dict:
    from vizexpert.config import load_config
    out = {"bg00_residual": {}, "sizes": {}, "testimage2": {}, "checks": []}

    def check(name, ok, detail):
        out["checks"].append({"check": name, "pass": bool(ok), "detail": detail})

    for case in ("case1", "case2"):
        ff = [r for r in rows if r["case"] == case and r["image"] == "BG_00.png" and r["front_face"]
              and r["shift_px"] is not None and r["phase3_cad"] == "PRESENT"]
        sh = [r["shift_px"] for r in ff]
        raw = [float(np.hypot(r["raw_dx"], r["raw_dy"])) for r in ff]
        out["bg00_residual"][case] = {"parts": len(ff), "raw_median_px": _f(np.median(raw)) if raw else None,
                                      "raw_max_px": _f(max(raw)) if raw else None,
                                      "residual_median_px": _f(np.median(sh)) if sh else None,
                                      "residual_max_px": _f(max(sh)) if sh else None}
        ratio = [(r["stencil"], round(r["shift_px"] / r["threshold_px"], 2)) for r in ff]
        out["bg00_residual"][case]["max_residual_over_threshold"] = max((v for _, v in ratio), default=None)
        check(f"{case} BG_00 front-face residual < 0.3 x the part's SHIFTED threshold",
              all(v < 0.3 for _, v in ratio), f"max ratio {max((v for _, v in ratio), default=0):.2f} "
                                              f"({len(ratio)} parts)")
        bad = [(r["stencil"], r["status_cad"]) for r in rows if r["case"] == case and r["image"] == "BG_00.png"
               and r["phase3_cad"] == "PRESENT" and r["front_face"] and r["status_cad"] != "OK"]
        check(f"{case} BG_00: every present front-face part OK (CAD-only)", not bad, f"{bad or 'none'}")
        side = [(r["stencil"], r["status_cad"], r["location_status"]) for r in rows if r["case"] == case
                and r["phase3_cad"] == "PRESENT" and not r["front_face"] and r["location_status"] is not None
                and (r["status_cad"], r["location_status"]) != ("PRESENT", "NOT_ASSESSED")
                and r["symmetry"] and r["location_status"] != "OK"]
        check(f"{case}: side-view parts reported PRESENT / location NOT_ASSESSED", not side, f"{side or 'all'}")
        sc = [(r["stencil"], r["scale"], r["size_tolerance"]) for r in ff
              if r["scale"] is not None and abs(r["scale"] - 1) > r["size_tolerance"] / 2]
        check(f"{case} BG_00: front-face scale within half the size tolerance", not sc, f"{sc or 'all within'}")
        # implied sizes from this case's mm/px (median over its photos)
        cfg = load_config(ROOT / "configs" / f"{case}.yaml")
        mm = [ph["mm_per_px"] for ph in photos if ph["case"] == case and ph["mm_per_px"]]
        mmpp = float(np.median(mm)) if mm else None
        out["sizes"][case] = {"mm_per_px_per_photo": {ph["image"]: ph["mm_per_px"] for ph in photos
                                                       if ph["case"] == case},
                              "mm_per_px": _f(mmpp, 4), "across_flats_mm_assumed": cfg["scale"]["across_flats_mm"]}
    out["precision"] = precision(rows)
    # implied sizes on BG_00 (needs the ROIs: recomputed below by the caller-independent helper)
    out["sizes_parts"] = implied_sizes(rows, out["sizes"])
    exp = {10: 9.6, 24: 13.4}
    for st, ref in exp.items():
        for mode in ("cad",):
            r = next((r for r in rows if r["case"] == "case1" and r["image"] == "BG_00_TestImage2.png"
                      and r["stencil"] == st), None)
            b = next((r for r in rows if r["case"] == "case1" and r["image"] == "BG_00.png" and r["stencil"] == st), None)
            if r is None or b is None or r["dx"] is None or b["dx"] is None:
                check(f"TestImage2 #{st} shift vs Phase 1 ({ref} px)", False, "not located")
                continue
            rel = float(np.hypot(r["dx"] - b["dx"], r["dy"] - b["dy"]))
            out["testimage2"][st] = {"shift_vs_bg00_px": _f(rel), "residual_px": r["shift_px"], "phase1_px": ref,
                                     "threshold_px": r["threshold_px"]}
            check(f"[known xfail: pasted, resampled stack] TestImage2 #{st} shift vs BG_00 agrees with "
                  f"Phase 1 ({ref} px) within 3 px",
                  abs(rel - ref) <= 3.0, f"{rel:.1f} px")
    return out


EDITED = {("BG_00_TestImage.png", 10), ("BG_00_TestImage.png", 24), ("BG_00_TestImage2.png", 10),
          ("BG_00_TestImage2.png", 24), ("BG_00_TestImage3.png", 25)}


def precision(rows: list[dict]) -> dict:
    """Locator precision: spread of the corrected shift of the same unchanged front-face parts over
    the 4 case 1 photos, and the noise floor (largest residual of an unchanged part), per class.

    The 4 photos are BG_00 and three local edits of it (same camera pose), so this measures how
    much the locator and the parallax fit move when nothing changed at that part: a lower bound
    on the variation between independent photos."""
    by: dict[int, list[dict]] = {}
    for r in rows:
        if r["case"] == "case1" and r["front_face"] and r["dx"] is not None and r["shift_reliable"] \
                and (r["image"], r["stencil"]) not in EDITED:
            by.setdefault(r["stencil"], []).append(r)
    per_part, cls = {}, {}
    for st, rs in sorted(by.items()):
        if len(rs) < 2:
            continue
        dx, dy = np.array([r["dx"] for r in rs]), np.array([r["dy"] for r in rs])
        spread = float(np.sqrt(dx.var() + dy.var()))
        per_part[st] = {"name": rs[0]["name"][:20], "photos": len(rs), "std_px": _f(spread),
                        "range_px": _f(float(np.hypot(np.ptp(dx), np.ptp(dy)))),
                        "max_residual_px": _f(max(r["shift_px"] for r in rs))}
        c = cls.setdefault(rs[0]["symmetry"], {"std": [], "resid": [], "thr": []})
        c["std"].append(spread)
        c["resid"] += [r["shift_px"] for r in rs]
        c["thr"] += [r["threshold_px"] for r in rs]
    mmpp = np.median([r["shift_mm"] / r["shift_px"] for r in rows if r["case"] == "case1" and r["shift_mm"]
                      and r["shift_px"]])
    out = {"per_part": per_part, "per_class": {}}
    for k, c in cls.items():
        floor = float(max(c["resid"]))
        out["per_class"][k] = {"median_std_px": _f(np.median(c["std"])), "max_std_px": _f(max(c["std"])),
                               "noise_floor_px": _f(floor),
                               "min_detectable_shift_px": _f(floor), "min_detectable_shift_mm": _f(floor * mmpp, 2),
                               "shifted_threshold_px": [_f(min(c["thr"])), _f(max(c["thr"]))]}
    return out


def implied_sizes(rows: list[dict], sizes: dict) -> dict:
    """Nut / bolt-head across-flats and washer diameters in mm on BG_00 (front face only)."""
    from eval.phase3_features import iter_images as it
    out = {}
    for case in ("case1", "case2"):
        mmpp = sizes[case]["mm_per_px"]
        if not mmpp:
            continue
        for cfg, case_obj, vis, exp, p, real, H, gate, rmse, rois in it(case):
            if p.name != "BG_00.png":
                continue
            by = {r.stencil: r for r in rois}
            for r in rows:
                if r["case"] != case or r["image"] != "BG_00.png" or not r["front_face"] or r["scale"] is None:
                    continue
                roi = by[r["stencil"]]
                if roi.symmetry == "hex":
                    v = across_flats_px(roi) * r["scale"] * mmpp
                    out[f"{case}#{r['stencil']} {r['name'][:20]}"] = {"across_flats_mm": round(v, 1)}
                else:
                    pts = cv2.findNonZero(roi.mask.astype(np.uint8))
                    (_, _), rad = cv2.minEnclosingCircle(pts)
                    out[f"{case}#{r['stencil']} {r['name'][:20]}"] = {"outer_diameter_mm":
                                                                      round(2 * rad * r["scale"] * mmpp, 1)}
            break
    return out


def print_report(rows, out):
    f = lambda v, w=6: " " * (w - 1) + "-" if v is None else f"{v:{w}}"
    cur = None
    for r in rows:
        if (r["case"], r["image"]) != cur:
            cur = (r["case"], r["image"])
            ph = next(p for p in out["photos"] if (p["case"], p["image"]) == cur)
            print(f"\n{cur[0]}/{cur[1]}  reg rmse {ph['reg_rmse']}  parallax {ph['parallax']['kind']} "
                  f"(n={ph['parallax']['n_parts']})  mm/px {ph['mm_per_px']}")
            print(f"  {'st':>3s} {'name':18s} ff {'dx':>6s} {'dy':>6s} {'shift':>6s} {'mm':>6s} {'thr':>6s} "
                  f"{'scale':>6s} {'angle':>6s} {'conf':>5s}  {'location':12s} {'cad-only':10s} {'with-ref':10s} expected")
        print(f"  {r['stencil']:3d} {r['name'][:18]:18s} {'y' if r['front_face'] else ' '}  {f(r['dx'])} {f(r['dy'])} "
              f"{f(r['shift_px'])} {f(r['shift_mm'])} {f(r['threshold_px'])} {f(r['scale'])} {f(r['angle_deg'])} "
              f"{f(r['match_conf'], 5)}  {str(r['location_status'] or '-'):12s} {r['status_cad']:10s} "
              f"{str(r['status_ref'] or '-'):10s} {r['expected']}")
    s = out["summary"]
    print("\nBG_00 front-face shift (raw -> after parallax correction):")
    for k, v in s["bg00_residual"].items():
        print(f"  {k}: {v}")
    print("\nScale:")
    for k, v in s["sizes"].items():
        print(f"  {k}: {v}")
    for k, v in s["sizes_parts"].items():
        print(f"  {k}: {v}")
    print("\nTestImage2 vs Phase 1:", s["testimage2"])
    print("\nLocator precision (unchanged case 1 front-face parts over the 4 photos):")
    for k, v in s["precision"]["per_part"].items():
        print(f"  {k}: {v}")
    for k, v in s["precision"]["per_class"].items():
        print(f"  {k}: {v}")
    print("\nRuntime per image (s):")
    for t in out["timing"]:
        print(f"  {t}")
    print(f"  DINOv2 load (once): {out['dinov2_load_s']} s")
    print("\nChecks:")
    for c in s["checks"]:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']}: {c['detail']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "phase4"))
    ap.add_argument("--fresh-registration", action="store_true")
    ap.add_argument("--no-s2", action="store_true")
    a = ap.parse_args()
    run(Path(a.out), s2_model=None if a.no_s2 else "auto", fresh_registration=a.fresh_registration)


if __name__ == "__main__":
    main()
