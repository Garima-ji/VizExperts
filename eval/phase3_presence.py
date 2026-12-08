"""Phase 3 report: presence decisions for all 5 sample photos, CAD-only and with-reference.

    python -m eval.phase3_presence [--out outputs/phase3]

Writes per image a status overlay per mode, presence_table.csv / .json (every part, every
signal, decision, expected status, match), margins.json (how far each signal's threshold is
from the nearest OK and defect part) and acceptance.json.

Expected status mapping for Phase 3: OK -> PRESENT, MISSING -> MISSING, ANOMALY -> ANOMALY.
UNCERTAIN never matches (it is "review", counted as not-OK). In CAD-only mode an image may
also accept extra statuses per part (`cad_only_also_accepts`, decision 19, TestImage2).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


from eval.phase3_features import iter_images, registered
from vizexpert.presence.pipeline import decisions_table, presence
from vizexpert.viz.overlay import downscale, put_label, save_png, status_legend, status_overlay

ROOT = Path(__file__).resolve().parents[1]
P3 = {"OK": "PRESENT", "MISSING": "MISSING", "ANOMALY": "ANOMALY"}


def accepted(exp_img: dict, stencil: int, mode: str) -> set[str]:
    non_ok = {int(k): v for k, v in exp_img["non_ok"].items()}
    acc = {P3[non_ok.get(stencil, "OK")]}
    if mode == "cad_only":
        extra = {int(k): v for k, v in (exp_img.get("cad_only_also_accepts") or {}).items()}
        acc |= {P3.get(v, v) for v in extra.get(stencil, [])}
    return acc


def load_s2(pcfg: dict):
    """DINOv2 scorer, or None if disabled / torch not installed."""
    if not pcfg.get("s2_enabled", True):
        return None
    try:
        from vizexpert.presence.appearance import DinoV2Appearance
        return DinoV2Appearance(pcfg)
    except ImportError as exc:
        print(f"S2 disabled: {exc}")
        return None


def run(out_dir: Path, s2_model="auto", images: bool = True, verbose: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_name in ("case1", "case2"):
        ref = None
        for cfg, case, vis, exp, p, real, H, gate, rmse, rois in iter_images(case_name):
            if cfg["data"].get("reference") and ref is None:
                rr, rH, _, _ = registered(case_name, cfg, case, Path(cfg["data"]["reference"]))
                ref = (rr, rH)
            if s2_model == "auto":
                s2_model = load_s2(cfg["presence"])
            res = presence(real, case.labels, H, rois, cfg, ref, s2_model, case.cad_bgr)
            exp_img = exp["images"][p.name]
            for mode in ("cad_only", "with_reference"):
                decs = res[mode]
                if decs is None:
                    continue
                if images:
                    ov = downscale(status_overlay(real, rois, decs), 1600)
                    put_label(ov, f"{case_name}/{p.name}  {mode.replace('_', '-')}  registration {gate}", (12, 30),
                              0.65)
                    status_legend(ov)
                    save_png(out_dir / f"{case_name}_{p.stem}_{mode}.png", ov)
                for t in decisions_table(decs):
                    if t["status"] == "NOT_VISIBLE":
                        continue
                    acc = accepted(exp_img, t["stencil"], mode)
                    rows.append({"case": case_name, "image": p.name, "mode": mode, **t,
                                 "expected": "/".join(sorted(acc)), "match": t["status"] in acc})
    keys = ["case", "image", "mode", "stencil", "name", "s0", "hole", "s1", "s2", "s2_cad", "s4", "fused", "status",
            "expected", "match", "offset_px", "rests_on", "reason"]
    with open(out_dir / "presence_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    (out_dir / "presence_table.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    margins = compute_margins(rows, cfg["presence"])
    (out_dir / "margins.json").write_text(json.dumps(margins, indent=1), encoding="utf-8")
    acc = acceptance(rows)
    (out_dir / "acceptance.json").write_text(json.dumps(acc, indent=1), encoding="utf-8")
    if verbose:
        print_report(rows, margins, acc)
    return {"rows": rows, "margins": margins, "acceptance": acc}


def compute_margins(rows: list[dict], pcfg: dict) -> dict:
    """For each signal: the worst-scoring OK part vs the best-scoring defect part it must catch."""
    cad = [r for r in rows if r["mode"] == "cad_only"]
    ok = [r for r in cad if r["expected"] == "PRESENT" and r["s0"] is not None]

    def item(name, oks, bads, thr, higher_is_defect):
        if not oks or not bads:
            return {"signal": name, "threshold": thr, "note": "not enough parts"}
        o = max(oks, key=lambda t: t[0]) if higher_is_defect else min(oks, key=lambda t: t[0])
        b = min(bads, key=lambda t: t[0]) if higher_is_defect else max(bads, key=lambda t: t[0])
        gap = (b[0] - o[0]) if higher_is_defect else (o[0] - b[0])
        return {"signal": name, "threshold": thr, "worst_ok": {"value": o[0], "part": o[1]},
                "best_defect": {"value": b[0], "part": b[1]}, "gap": round(gap, 3), "separable": gap > 0,
                "thr_to_ok": round(abs(thr - o[0]), 3), "thr_to_defect": round(abs(b[0] - thr), 3)}

    tag = lambda r: f"{r['case']}/{r['image']}#{r['stencil']} {r['name'][:20]}"
    miss_s0 = [r for r in cad if r["expected"] == "MISSING" and not r["hole"] and r["s0"] is not None]
    out = [item("S0 emptiness (MISSING, painted over)", [(r["s0"], tag(r)) for r in ok],
                [(r["s0"], tag(r)) for r in miss_s0], pcfg["t_empty"], True)]
    holes = [r for r in cad if r["expected"] == "MISSING" and r["hole"]]
    out.append({"signal": "hole signature (MISSING, empty hole)",
                "ok_parts_with_hole_flag": [tag(r) for r in cad if r["expected"] == "PRESENT" and r["hole"]],
                "missing_parts_with_hole_flag": [tag(r) for r in holes],
                "missing_holes_without_flag": [tag(r) for r in cad if r["expected"] == "MISSING" and not r["hole"]
                                               and (r["s0"] or 0) < pcfg["t_empty"]]})
    if holes:
        # the hole rule only fires on parts with a hole flag; no OK part has one, so the margin
        # that matters is hole parts' CAD match vs hole_max_match (and the same-type present bolts)
        hp = max(holes, key=lambda r: r["s1"])
        peers = [r for r in cad if r["expected"] == "PRESENT" and r["case"] == hp["case"]
                 and r["image"] == hp["image"] and r["s0"] is not None]
        out.append({"signal": "S1 of flagged holes (hole rule needs S1 < hole_max_match)",
                    "threshold": pcfg["hole_max_match"],
                    "highest_hole_part": {"value": hp["s1"], "part": tag(hp)},
                    "thr_to_hole": round(pcfg["hole_max_match"] - hp["s1"], 3),
                    "present_parts_same_photo_S1": {tag(r): r["s1"] for r in peers}})
    anom = [r for r in cad if r["expected"] == "ANOMALY"]
    req = [r for r in anom if not (r["image"] == "BG_00_TestImage2.png")]     # TestImage2: CAD-only may be OK
    okp = [r for r in cad if r["expected"] == "PRESENT"]
    out.append(item("S1 edge match (ANOMALY, CAD-only)", [(r["s1"], tag(r)) for r in okp if r["s1"] is not None],
                    [(r["s1"], tag(r)) for r in req], pcfg["t_lo"], False))
    out.append(item("S2 peer appearance (ANOMALY, CAD-only; required defects only)",
                    [(r["s2"], tag(r)) for r in okp if r["s2"] is not None],
                    [(r["s2"], tag(r)) for r in req if r["s2"] is not None], pcfg["s2_lo"], False))
    out.append(item("S2 peer appearance incl. TestImage2 (CAD-only may accept either)",
                    [(r["s2"], tag(r)) for r in okp if r["s2"] is not None],
                    [(r["s2"], tag(r)) for r in anom if r["s2"] is not None], pcfg["s2_lo"], False))
    out.append(item("S2 vs CAD render (info only, not used)",
                    [(r["s2_cad"], tag(r)) for r in okp if r["s2_cad"] is not None],
                    [(r["s2_cad"], tag(r)) for r in req if r["s2_cad"] is not None], 0.0, False))
    out.append(item("fused match (CAD-only; PRESENT needs 1.0, ANOMALY 0.0)",
                    [(r["fused"], tag(r)) for r in okp if r["fused"] is not None],
                    [(r["fused"], tag(r)) for r in req if r["fused"] is not None], 0.5, False))
    ref = [r for r in rows if r["mode"] == "with_reference" and r["s4"] is not None]
    out.append(item("S4 reference change (ANOMALY, with reference)",
                    [(r["s4"], tag(r)) for r in ref if r["expected"] == "PRESENT"],
                    [(r["s4"], tag(r)) for r in ref if r["expected"] == "ANOMALY"], pcfg["t_change"], True))
    return out


def acceptance(rows: list[dict]) -> list[dict]:
    def st(case, image, mode, stencil):
        for r in rows:
            if (r["case"], r["image"], r["mode"], r["stencil"]) == (case, image, mode, stencil):
                return r["status"]
        return None

    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    for m in ("cad_only",):
        s30, s31 = st("case2", "BG_00.png", m, 30), st("case2", "BG_00.png", m, 31)
        check("case2 Bolts_M8_1/2 MISSING (not ANOMALY)", s30 == "MISSING" and s31 == "MISSING", f"30={s30}, 31={s31}")
    for m in ("cad_only", "with_reference"):
        a, b = st("case1", "BG_00_TestImage.png", m, 10), st("case1", "BG_00_TestImage.png", m, 24)
        check(f"[{m}] TestImage washer_1 + nut .021 MISSING", a == "MISSING" and b == "MISSING", f"10={a}, 24={b}")
        n, w = st("case1", "BG_00_TestImage3.png", m, 25), st("case1", "BG_00_TestImage3.png", m, 7)
        check(f"[{m}] TestImage3 nut .017 ANOMALY, washer_4 PRESENT", n == "ANOMALY" and w == "PRESENT",
              f"25={n}, 7={w}")
        a, b = st("case1", "BG_00_TestImage2.png", m, 10), st("case1", "BG_00_TestImage2.png", m, 24)
        allowed = {"ANOMALY"} if m == "with_reference" else {"ANOMALY", "PRESENT"}
        check(f"[{m}] TestImage2 stack {'/'.join(sorted(allowed))}", a in allowed and b in allowed, f"10={a}, 24={b}")
        for case in ("case1", "case2"):
            bad = [(r["stencil"], r["status"]) for r in rows if r["case"] == case and r["image"] == "BG_00.png"
                   and r["mode"] == m and r["expected"] == "PRESENT" and r["status"] != "PRESENT"]
            if any(r["case"] == case and r["mode"] == m for r in rows):
                check(f"[{m}] {case} BG_00: no false MISSING/ANOMALY/UNCERTAIN", not bad, f"{bad or 'none'}")
    return checks


def print_report(rows, margins, acc):
    fmt = lambda v: "  -  " if v is None else (f"{v:5.2f}" if isinstance(v, float) else str(v))
    cur = None
    for r in rows:
        key = (r["case"], r["image"], r["mode"])
        if key != cur:
            cur = key
            print(f"\n{r['case']}/{r['image']}  [{r['mode']}]")
            print(f"  {'st':>3s} {'name':22s} {'S0':>5s} hole {'S1':>5s} {'S2':>5s} {'S2cad':>5s} {'S4':>5s} {'fused':>5s}  "
                  f"{'decision':9s} {'expected':16s} match")
        print(f"  {r['stencil']:3d} {r['name'][:22]:22s} {fmt(r['s0'])} {('yes' if r['hole'] else 'no'):>4s} "
              f"{fmt(r['s1'])} {fmt(r['s2'])} {fmt(r['s2_cad'])} {fmt(r['s4'])} {fmt(r['fused'])}  {r['status']:9s} "
              f"{r['expected']:16s} {'ok' if r['match'] else 'MISMATCH'}")
    print("\nMargins (CAD-only unless stated):")
    for m in margins:
        print("  " + json.dumps(m))
    print("\nAcceptance:")
    for c in acc:
        print(f"  {'PASS' if c['pass'] else 'FAIL'}  {c['check']}: {c['detail']}")
    for mode in ("cad_only", "with_reference"):
        rs = [r for r in rows if r["mode"] == mode]
        print(f"{mode}: {sum(r['match'] for r in rs)}/{len(rs)} parts match")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "phase3"))
    run(Path(ap.parse_args().out))
