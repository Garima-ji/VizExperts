"""Phase 6 evaluation with frozen settings (configs/frozen_<version>.yaml).

    python -m eval.evaluate synth --version v1 --seed 2026 --limit 200 --workers 4   # synthetic set (JSONL, resumable)
    python -m eval.evaluate tuning --version v1        # the 5 provided photos (= tuning set)
    python -m eval.evaluate new --version v1           # data/new_photos/<case>/*.png|jpg (+ optional expected.yaml)
    python -m eval.evaluate report --version v1 --seed 2026   # metrics, ROC/AUC, sweeps, LOCO, gallery
    python -m eval.evaluate compare --seed 2027        # v1 vs v2 side by side on the same samples

Outputs: outputs/eval/<version>_seed<seed>/ (synthetic results + report), outputs/eval/tuning_<version>.json,
outputs/eval/new_photos_<version>.json. The synthetic samples depend only on the seed and the base photos
(built once, with v1), so v1 and v2 see exactly the same images.

Results are always reported in three separate groups: provided images (tuning set), synthetic
held-out, new real photos. Nothing here changes a setting: every run loads the frozen file and
refuses to start if it was modified after freezing.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "eval"
SYN = OUT / "synthetic"
CACHE = ROOT / "outputs" / "cache" / "registration"
SEED = 2026
CLASSES = ["OK", "MISSING", "ANOMALY", "SHIFTED", "WRONG_SIZE", "UNCERTAIN"]


def norm(st: str | None) -> str | None:
    """Final status -> scoring class (PRESENT = present, location not checked, counts as OK)."""
    if st is None:
        return None
    return "OK" if st in ("OK", "PRESENT") else st


def frozen_cfg(case: str, version: str = "v1") -> dict:
    """`version` "live" = configs/default.yaml + case file, NOT frozen: development runs only
    (e.g. scoring the development seed while choosing a v2 threshold), never reported as results."""
    from vizexpert.config import load_config, load_frozen
    if version == "live":
        return load_config(ROOT / "configs" / f"{case}.yaml")
    return load_frozen(ROOT / "configs" / f"{case}.yaml", ROOT / "configs" / f"frozen_{version}.yaml")


def run_dir(version: str, seed: int) -> Path:
    return SYN / f"{version}_seed{seed}"


# ---------------------------------------------------------------- bases

def build_base(case: str, pipe=None):
    """Run the frozen pipeline on the case's known-good photo and collect what the generator needs."""
    from eval.synth_defects import Base
    from vizexpert.io.loader import load_case
    from vizexpert.pipeline import Pipeline
    from vizexpert.viz.result import found_outline
    cfg = frozen_cfg(case, "v1")                                # bases: always v1 (same samples for every version)
    cobj = load_case(cfg)
    pipe = pipe or Pipeline(cfg, s2_model=None, cache_dir=CACHE)
    img = Path(cfg["data"]["real_images"][0])                     # BG_00.png
    res = pipe.run(cobj, img)
    exp = yaml.safe_load(open(cfg["data"]["expected"], encoding="utf-8"))
    non_ok = {int(k): v for k, v in exp["images"][img.name]["non_ok"].items()}
    results = {r.stencil: r for r in res.results("cad_only")}
    decs = {d.stencil: d for d in res.presence["cad_only"]}
    h, w = res.real_bgr.shape[:2]
    b = Base(case, str(img), res.real_bgr, {}, [], set(), set(cfg["front_face"]["stencils"]), {}, {}, {}, {}, {},
             {}, registration=res.registration)
    b.registration.candidates = []
    for roi in res.rois:
        if not roi.visible:
            continue
        st = roi.stencil
        r = results[st]
        b.visible.append(st)
        b.expected[st] = non_ok.get(st, "OK")
        if r.location_status == "OK" and r.d_eq_px and r.d_eq_px > 1000:
            b.structural.add(st)
        d = decs[st]
        if d.rests_on is not None:
            b.children.setdefault(d.rests_on, []).append(st)
        loc = res.locations.get(st)
        m = np.zeros((h, w), np.uint8)
        cs = found_outline(roi, loc) if r.shift_reliable else None
        if cs:
            cv2.drawContours(m, cs, -1, 1, -1)
        else:
            m[:] = roi.full_mask((h, w))
        b.symmetry[st] = roi.symmetry
        ys, xs = np.nonzero(m)
        if len(xs):
            hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
            mo = cv2.moments(hull)
            b.centers[st] = (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"])   # a washer's face is a crescent
            x0, y0 = xs.min(), ys.min()
            b.masks[st] = ((int(x0), int(y0), int(xs.max() - x0 + 1), int(ys.max() - y0 + 1)),
                           m[y0:ys.max() + 1, x0:xs.max() + 1].astype(bool))
        b.thresholds[st] = r.threshold_px or 0.0
        b.tolerances[st] = r.size_tolerance or 0.1
        b.rois[st] = roi.roi
        if r.dx is not None:
            b.base_dxdy[st] = (r.dx, r.dy)
    # structural = box / plate (the presence signals flag them)
    b.structural |= {k for k, d in decs.items() if d.signals is not None and d.signals.structural}
    from eval.synth_defects import complete_base
    from vizexpert.registration.quality import anchor_labels
    from vizexpert.viz.overlay import warp_labels
    parents = anchor_labels(cobj.labels, cfg["registration"]["qa_anchor_min_frac"])
    return complete_base(b, warp_labels(cobj.labels, res.registration.H, (h, w)), set(parents))


def load_bases(rebuild: bool = False) -> dict:
    f = SYN / "bases.pkl"
    if f.exists() and not rebuild:
        return pickle.loads(f.read_bytes())
    SYN.mkdir(parents=True, exist_ok=True)
    bases = {c: build_base(c) for c in ("case1", "case2")}
    f.write_bytes(pickle.dumps(bases))
    return bases


# ---------------------------------------------------------------- per-sample run

def part_records(res, expected: dict[str, str] | None) -> dict:
    """Per visible part: expected, final status per mode, signals and location measurements."""
    out = {}
    if not res.ok:
        return {"_registration_failed": True}
    cad = {r.stencil: r for r in res.results("cad_only")}
    ref = {r.stencil: r for r in res.results("with_reference")} if res.presence.get("with_reference") else {}
    decs = {d.stencil: d for d in res.presence["cad_only"]}
    for roi in res.rois:
        st = roi.stencil
        d = decs[st]
        if d.status == "NOT_VISIBLE":
            out[str(st)] = {"expected": (expected or {}).get(str(st)), "cad": "NOT_VISIBLE",
                            "ref": "NOT_VISIBLE" if ref else None, "visible": False}
            continue
        s, r = d.signals, cad[st]
        num = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 4)
        out[str(st)] = {
            "expected": (expected or {}).get(str(st)), "visible": True, "front": r.front_face,
            "structural": bool(s.structural), "cad": r.status, "ref": ref[st].status if st in ref else None,
            "presence_cad": d.status, "presence_ref": ref[st].phase3 if st in ref else None,
            "location": r.location_status, "reliable": r.shift_reliable,
            "s0": num(s.s0) if s.s0_valid and not s.structural else None, "hole": bool(s.hole),
            "s1": num(s.s1), "s2": num(s.s2) if s.s2 is not None else None, "s4": num(s.s4) if s.s4 is not None else None,
            "dx": num(r.dx), "dy": num(r.dy), "shift_px": num(r.shift_px), "threshold": num(r.threshold_px),
            "scale": num(r.scale), "tol": num(r.size_tolerance), "conf": num(r.match_conf)}
    return out


_W: dict = {}


def _worker_init(n_threads: int, version: str):
    import torch
    torch.set_num_threads(n_threads)
    cv2.setNumThreads(2)
    from vizexpert.io.loader import load_case
    from vizexpert.pipeline import Pipeline, load_s2
    _W["bases"] = load_bases()
    cfgs = {c: frozen_cfg(c, version) for c in ("case1", "case2")}
    s2 = load_s2(cfgs["case1"]["presence"])
    _W["pipes"] = {c: Pipeline(cfgs[c], s2_model=s2, cache_dir=CACHE) for c in cfgs}
    _W["cases"] = {c: load_case(cfgs[c]) for c in cfgs}
    _W["cfgs"] = cfgs


def _run_one(i: int, seed: int, shard: Path) -> int:
    from eval.synth_defects import make_sample
    t0 = time.perf_counter()
    img, spec = make_sample(_W["bases"], seed, i)
    c = spec["case"]
    base = _W["bases"][c]
    ref = _W["cfgs"][c]["data"].get("reference")
    res = _W["pipes"][c].run(_W["cases"][c], img, ref, registration=base.registration if spec["local"] else None,
                             name=f"synth_{i:05d}.png")
    rec = {**spec, "gate": res.registration.gate, "edge_rmse": round(float(res.registration.edge_rmse), 2),
           "parts": part_records(res, spec["expected"]), "seconds": round(time.perf_counter() - t0, 1)}
    with open(shard, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return i


def done_indices(d: Path) -> set[int]:
    out = set()
    for f in d.glob("results_*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                out.add(json.loads(line)["index"])
            except (ValueError, KeyError):
                pass                                  # a partly written last line (interrupted run)
    return out


def run_synth(limit: int, workers: int, seed: int = SEED, version: str = "v1", start: int = 0) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    d = run_dir(version, seed)
    d.mkdir(parents=True, exist_ok=True)
    frozen_cfg("case1", version)                            # refuses if the frozen file was modified
    load_bases()
    todo = [i for i in range(start, limit) if i not in done_indices(d)]
    print(f"synthetic: {limit - start - len(todo)} done, {len(todo)} to run with {workers} workers", flush=True)
    if not todo:
        return
    threads = max(1, (os.cpu_count() or 4) // workers)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(threads, version)) as ex:
        futs = [ex.submit(_run_one, i, seed, d / f"results_{k % workers}.jsonl") for k, i in enumerate(todo)]
        for n, f in enumerate(as_completed(futs), 1):
            f.result()
            if n % 10 == 0 or n == len(futs):
                el = time.perf_counter() - t0
                print(f"  {n}/{len(futs)}  {el / 60:.1f} min, eta {el / n * (len(futs) - n) / 60:.1f} min", flush=True)


def load_records(d: Path, limit: int | None = None) -> list[dict]:
    recs = {}
    for f in sorted(d.glob("results_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if limit is None or r["index"] < limit:
                recs[r["index"]] = r
    return [recs[k] for k in sorted(recs)]


# ---------------------------------------------------------------- tuning set and new photos

def run_real(groups: list[tuple[str, str, list[Path], dict | None, str | None]], out_name: str,
             version: str = "v1") -> list[dict]:
    """groups: (label, case, photos, expected images dict or None, reference)."""
    from vizexpert.io.loader import load_case
    from vizexpert.pipeline import Pipeline, load_s2
    rows = []
    s2 = None
    for label, case, photos, exp_images, ref in groups:
        cfg = frozen_cfg(case, version)
        s2 = s2 or load_s2(cfg["presence"])
        pipe, cobj = Pipeline(cfg, s2_model=s2, cache_dir=CACHE), load_case(cfg)
        for p in photos:
            r = ref if ref and Path(ref).resolve() != Path(p).resolve() else None
            res = pipe.run(cobj, p, r)
            img_exp = (exp_images or {}).get(Path(p).name)
            expected = None
            if img_exp is not None:
                non_ok = {int(k): v for k, v in (img_exp.get("non_ok") or {}).items()}
                expected = {str(roi.stencil): non_ok.get(roi.stencil, "OK") for roi in res.rois if roi.visible}
            rows.append({"group": label, "case": case, "image": Path(p).name, "gate": res.registration.gate,
                         "cad_only_also_accepts": (img_exp or {}).get("cad_only_also_accepts"),
                         "parts": part_records(res, expected)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / out_name).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def run_tuning(version: str = "v1") -> list[dict]:
    groups = []
    for case in ("case1", "case2"):
        cfg = frozen_cfg(case, version)
        exp = yaml.safe_load(open(cfg["data"]["expected"], encoding="utf-8"))
        groups.append(("provided (tuning set)", case, [Path(p) for p in cfg["data"]["real_images"]], exp["images"],
                       cfg["data"].get("reference")))
    return run_real(groups, f"tuning_{version}.json", version)


def run_new(version: str = "v1") -> list[dict]:
    """data/new_photos/<case>/*.png|jpg; optional data/new_photos/<case>/expected.yaml:
        reference: BG_00.png            # optional, relative to that folder or absolute
        images:
          my_photo.jpg: {non_ok: {10: MISSING, 25: ANOMALY}}   # parts not listed are expected OK
    Photos not listed in expected.yaml are run and reported without a score."""
    root = ROOT / "data" / "new_photos"
    groups = []
    for d in sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []:
        photos = sorted(p for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        exp = yaml.safe_load(open(d / "expected.yaml", encoding="utf-8")) if (d / "expected.yaml").exists() else {}
        ref = exp.get("reference")
        if ref and not Path(ref).is_absolute():
            ref = str(d / ref)
        if photos:
            groups.append(("new real photos", d.name, photos, exp.get("images"), ref))
    if not groups:
        print("no new photos (put them in data/new_photos/<case>/)")
    return run_real(groups, f"new_photos_{version}.json", version) if groups else []


# ---------------------------------------------------------------- metrics

def auc(pos: list[float], neg: list[float]) -> float | None:
    """P(score_pos > score_neg) (ties count half): Mann-Whitney AUC."""
    if not pos or not neg:
        return None
    a = np.concatenate([pos, neg])
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):                                   # average ranks for ties
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def sweep(pos, neg, thresholds) -> list[dict]:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return [{"threshold": round(float(t), 4), "tpr": round(float((pos >= t).mean()), 4) if len(pos) else None,
             "fpr": round(float((neg >= t).mean()), 4) if len(neg) else None} for t in thresholds]


def best_threshold(pos, neg) -> tuple[float, float]:
    """Threshold maximising balanced accuracy (TPR + TNR) / 2 (pos: score >= t)."""
    cand = np.unique(np.concatenate([pos, neg]))
    best = (0.0, float(cand[0]))
    for t in cand:
        ba = ((np.asarray(pos) >= t).mean() + (np.asarray(neg) < t).mean()) / 2
        if ba > best[0]:
            best = (float(ba), float(t))
    return best[1], best[0]


def bal_acc(pos, neg, t) -> float:
    return float(((np.asarray(pos) >= t).mean() + (np.asarray(neg) < t).mean()) / 2)


def signal_sets(recs: list[dict], fz: dict) -> dict:
    """Per signal: positives / negatives (scores oriented so that higher = defect), per case,
    plus the frozen threshold in the same orientation."""
    P = fz["presence"]
    defs = {
        "S0 emptiness (MISSING)": (lambda p: p["s0"], lambda e: e == "MISSING", P["t_empty"], "cad"),
        "S1 edge match (ANOMALY, low = defect)": (lambda p: -p["s1"] if p["s1"] is not None else None,
                                                  lambda e: e == "ANOMALY", -P["t_lo"], "cad"),
        "S2 peer appearance (ANOMALY, low = defect)": (lambda p: -p["s2"] if p["s2"] is not None else None,
                                                       lambda e: e == "ANOMALY", -P["s2_lo"], "cad"),
        "S4 reference change (MISSING/ANOMALY)": (lambda p: p["s4"], lambda e: e in ("MISSING", "ANOMALY"),
                                                  P["t_change"], "ref"),
        "shift / threshold (SHIFTED)": (lambda p: p["shift_px"] / p["threshold"] if p.get("reliable") and p["threshold"]
                                        else None, lambda e: e == "SHIFTED", 1.0, "loc"),
        "|scale-1| / tolerance (WRONG_SIZE)": (lambda p: abs(p["scale"] - 1) / p["tol"] if p.get("reliable") and p["tol"]
                                               else None, lambda e: e == "WRONG_SIZE", 1.0, "loc"),
    }
    out = {}
    for name, (score, is_pos, thr, kind) in defs.items():
        d = {"case1": ([], []), "case2": ([], []), "threshold": thr}
        for r in recs:
            for st, p in r["parts"].items():
                if not isinstance(p, dict) or not p.get("visible") or p.get("structural"):
                    continue
                e = p.get("expected")
                if e in (None, "BORDERLINE") or _base_defect(r, st):
                    continue
                if kind == "ref" and p.get("ref") is None:
                    continue
                if kind == "loc" and not p.get("front"):
                    continue
                v = score(p)
                if v is None:
                    continue
                if is_pos(e):
                    d[r["case"]][0].append(v)
                elif norm(e) == "OK":
                    d[r["case"]][1].append(v)
        out[name] = d
    return out


def synth_metrics(recs: list[dict], fz: dict) -> dict:
    m: dict = {"n_samples": len(recs), "by_type": {}, "confusion": {}, "targets": {}}
    m["registration_failed"] = sum(r["gate"] == "REGISTRATION_FAILED" for r in recs)
    for mode in ("cad", "ref"):
        conf = defaultdict(Counter)
        conf_all = defaultdict(Counter)
        for r in recs:
            for st, p in r["parts"].items():
                if not isinstance(p, dict) or not p.get("visible") or p.get(mode) is None:
                    continue
                e = norm(p["expected"])
                if e in (None, "BORDERLINE") or _base_defect(r, st):
                    continue
                pr = norm(p[mode])
                conf_all[e][pr] += 1
                if r["target"] is not None and (int(st) == r["target"] or int(st) in r["params"].get("parts", [])):
                    conf[e][pr] += 1
        m["confusion"][mode] = {"defect_parts": {k: dict(v) for k, v in conf.items()},
                                "all_parts": {k: dict(v) for k, v in conf_all.items()}}
    # per type
    for t in sorted({r["type"] for r in recs}):
        rs = [r for r in recs if r["type"] == t]
        row = {"n": len(rs)}
        for mode in ("cad", "ref"):
            tgt_ok = tgt_n = tgt_flag = fa = fa_n = img_fa = img_n = 0
            fa_review = fa_hard = img_review_only = img_hard = 0
            for r in rs:
                parts = set(r["params"].get("parts", [])) | ({r["target"]} if r["target"] is not None else set())
                any_fa, seen, any_hard = False, False, False
                for st, p in r["parts"].items():
                    if not isinstance(p, dict) or not p.get("visible") or p.get(mode) is None or p.get("structural"):
                        continue
                    seen = True
                    e, pr = norm(p["expected"]), norm(p[mode])
                    if e == "BORDERLINE":
                        continue
                    if int(st) in parts and e != "OK":
                        tgt_n += 1
                        tgt_ok += pr == e
                        tgt_flag += pr != "OK"
                    elif e == "OK":
                        fa_n += 1
                        if pr != "OK":
                            fa += 1
                            any_fa = True
                            if pr == "UNCERTAIN":
                                fa_review += 1
                            else:
                                fa_hard += 1
                                any_hard = True
                if seen:
                    img_n += 1
                    img_fa += any_fa
                    img_hard += any_hard
                    img_review_only += any_fa and not any_hard
            if img_n:
                row[mode] = {"defect_parts": tgt_n, "correct": round(tgt_ok / tgt_n, 3) if tgt_n else None,
                             "flagged_any": round(tgt_flag / tgt_n, 3) if tgt_n else None,
                             "ok_parts": fa_n, "false_alarm_rate": round(fa / fa_n, 4) if fa_n else None,
                             "images_with_false_alarm": round(img_fa / img_n, 3),
                             # review = UNCERTAIN (sent to a person); hard = a defect status on a good part
                             "ok_parts_review": fa_review, "ok_parts_hard_defect": fa_hard,
                             "images_review_only": f"{img_review_only}/{img_n}",
                             "images_with_hard_defect": f"{img_hard}/{img_n}"}
        m["by_type"][t] = row
    # headline numbers (CAD-only)
    for mode in ("cad", "ref"):
        c = m["confusion"][mode]["all_parts"]
        tot = lambda e: sum(c.get(e, {}).values())
        pred = lambda k: sum(v.get(k, 0) for v in c.values())
        h = {}
        for k in ("MISSING", "ANOMALY", "SHIFTED", "WRONG_SIZE"):
            n = tot(k)
            h[f"{k} recall (exact class)"] = f"{c.get(k, {}).get(k, 0)}/{n} = {c.get(k, {}).get(k, 0) / n:.2f}" if n else None
            h[f"{k} flagged as any defect"] = (f"{n - c.get(k, {}).get('OK', 0)}/{n} = "
                                               f"{(n - c.get(k, {}).get('OK', 0)) / n:.2f}") if n else None
            h[f"{k} precision"] = (f"{c.get(k, {}).get(k, 0)}/{pred(k)} = {c.get(k, {}).get(k, 0) / pred(k):.2f}"
                                   if pred(k) else None)
        h["OK parts flagged"] = f"{tot('OK') - c.get('OK', {}).get('OK', 0)}/{tot('OK')}" if tot("OK") else None
        okr = c.get("OK", {})
        h["OK parts flagged: hard defect / review"] = (f"{sum(v for k, v in okr.items() if k not in ('OK', 'UNCERTAIN'))}"
                                                     f" / {okr.get('UNCERTAIN', 0)} of {tot('OK')}") if tot("OK") else None
        m[f"headline_{mode}"] = h
    m["base_defect_parts"] = "case 2 holes 30/31 (MISSING in the base photo = tuning set) are left out of these scores"
    nd = [r for r in recs if not r["defect"]]
    fa = [(st, p["cad"]) for r in nd for st, p in r["parts"].items()
          if isinstance(p, dict) and p.get("visible") and not p.get("structural") and norm(p["expected"]) == "OK"
          and norm(p["cad"]) != "OK"]
    n_ok = sum(1 for r in nd for p in r["parts"].values() if isinstance(p, dict) and p.get("visible")
               and not p.get("structural") and norm(p["expected"]) == "OK")
    m["non_defect_false_alarm_rate_cad"] = round(len(fa) / n_ok, 4) if n_ok else None
    m["not_visible_reported_missing"] = sum(1 for r in recs for p in r["parts"].values()
                                            if isinstance(p, dict) and not p.get("visible") and
                                            (p.get("cad") == "MISSING" or p.get("ref") == "MISSING"))
    # WRONG_SIZE by direction (CAD-only): shrinking leaves a faint ghost of the old outline (generator)
    ws = {}
    for r in recs:
        if r["type"] != "scale":
            continue
        d = "scale up (s > 1)" if r["params"]["scale"] > 1 else "scale down (s < 1)"
        for st in r["params"]["parts"]:
            p = r["parts"].get(str(st))
            if p and p.get("expected") == "WRONG_SIZE":
                e = ws.setdefault(d, [0, 0, 0])
                e[0] += 1
                e[1] += p["cad"] == "WRONG_SIZE"
                e[2] += norm(p["cad"]) != "OK"
    m["wrong_size_by_direction_cad"] = {k: f"exact {v[1]}/{v[0]}, any defect {v[2]}/{v[0]}" for k, v in ws.items()}
    # shift error: measured residual change vs applied shift, moved parts with a reliable location
    errs = []
    for r in recs:
        if r["type"] not in ("shift_sub", "shift_above"):
            continue
        for st in r["params"]["parts"]:
            p = r["parts"].get(str(st))
            b = BASES_DXDY.get(r["case"], {}).get(st)
            if p and p.get("reliable") and p["dx"] is not None and b:
                errs.append(float(np.hypot(p["dx"] - b[0] - r["params"]["dx"], p["dy"] - b[1] - r["params"]["dy"])))
    m["shift_error_px"] = {"n": len(errs), "median": round(float(np.median(errs)), 1) if errs else None,
                           "p90": round(float(np.percentile(errs, 90)), 1) if errs else None}
    return m


BASES_DXDY: dict = {}
BASE_EXPECTED: dict = {}


def _base_defect(r: dict, st) -> bool:
    """A part that is already non-OK in the base photo (tuning-set fact, not an injected defect)."""
    return BASE_EXPECTED.get(r["case"], {}).get(int(st), "OK") not in ("OK", "PRESENT")


def roc_and_loco(recs: list[dict], fz: dict, plot_dir: Path) -> tuple[dict, dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = signal_sets(recs, fz)
    roc, loco = {}, {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (name, d) in zip(axes.ravel(), sets.items()):
        pos = d["case1"][0] + d["case2"][0]
        neg = d["case1"][1] + d["case2"][1]
        thr = d["threshold"]
        a = auc(pos, neg)
        grid = np.unique(np.quantile(np.concatenate([pos, neg]), np.linspace(0, 1, 41))) if pos and neg else []
        sw = sweep(pos, neg, sorted(set(list(grid)) | {thr}))
        at = sweep(pos, neg, [thr])[0] if pos and neg else None
        roc[name] = {"n_pos": len(pos), "n_neg": len(neg), "auc": None if a is None else round(a, 4),
                     "frozen_threshold": thr, "at_frozen": at, "sweep": sw}
        if pos and neg:
            ts = np.unique(np.concatenate([pos, neg, [np.inf]]))
            tpr = [(np.asarray(pos) >= t).mean() for t in ts]
            fpr = [(np.asarray(neg) >= t).mean() for t in ts]
            ax.plot(fpr, tpr, lw=2)
            ax.plot([at["fpr"]], [at["tpr"]], "o", color="crimson", label=f"frozen ({thr:g})")
            ax.legend(loc="lower right")
        ax.plot([0, 1], [0, 1], ":", color="gray")
        ax.set_title(f"{name}\nAUC {roc[name]['auc']}  (pos {len(pos)}, neg {len(neg)})", fontsize=9)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        # leave-one-case-out: fit on one case, test on the other
        folds = {}
        for fit, test in (("case1", "case2"), ("case2", "case1")):
            pf, nf = d[fit]
            pt, nt = d[test]
            if len(pf) < 3 or len(nf) < 3 or len(pt) < 3 or len(nt) < 3:
                folds[f"fit {fit} -> test {test}"] = "n/a (too few samples in one case)"
                continue
            t_fit, ba_fit = best_threshold(pf, nf)
            folds[f"fit {fit} -> test {test}"] = {
                "fitted_threshold": round(t_fit, 4), "frozen_threshold": thr,
                "bal_acc_fit_case": round(ba_fit, 4), "bal_acc_test_case_fitted": round(bal_acc(pt, nt, t_fit), 4),
                "bal_acc_test_case_frozen": round(bal_acc(pt, nt, thr), 4),
                "gap_fit_minus_test": round(ba_fit - bal_acc(pt, nt, t_fit), 4)}
        loco[name] = folds
    fig.tight_layout()
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / "roc.png", dpi=110)
    plt.close(fig)
    return roc, loco


def real_metrics(rows: list[dict]) -> dict:
    out = {}
    for mode in ("cad", "ref"):
        n = ok = 0
        wrong = []
        for r in rows:
            acc_extra = {int(k): v for k, v in (r.get("cad_only_also_accepts") or {}).items()}
            for st, p in r["parts"].items():
                if not isinstance(p, dict) or not p.get("visible") or p.get(mode) is None or p.get("expected") is None:
                    continue
                e, pr = norm(p["expected"]), norm(p[mode])
                accept = {e} | ({norm(v) for v in acc_extra.get(int(st), [])} if mode == "cad" else set())
                n += 1
                if pr in accept:
                    ok += 1
                else:
                    wrong.append(f"{r['case']}/{r['image']}#{st}: expected {e}, got {p[mode]}")
        out[mode] = {"parts": n, "agree": ok, "rate": round(ok / n, 4) if n else None, "disagreements": wrong}
    return out


def gallery(recs: list[dict], bases: dict, path: Path, max_tiles: int = 48) -> int:
    """Tiles for every scored part whose CAD-only status differs from the expected one."""
    from eval.synth_defects import make_sample
    from vizexpert.viz.overlay import put_label, save_png
    fails = []
    for r in recs:
        for st, p in r["parts"].items():
            if not isinstance(p, dict) or not p.get("visible") or p.get("structural"):
                continue
            e = norm(p["expected"])
            if e in (None, "BORDERLINE") or _base_defect(r, st):
                continue
            if norm(p["cad"]) != e:
                fails.append((r, int(st), p))
    fails.sort(key=lambda f: (f[0]["type"], f[0]["index"]))
    tiles, cache = [], {}
    for r, st, p in fails[:max_tiles]:
        if r["index"] not in cache:
            cache = {r["index"]: make_sample(bases, r["seed"], r["index"])[0]}
        img = cache[r["index"]]
        b = bases[r["case"]]
        x0, y0, x1, y1 = b.rois[st]
        side = max(x1 - x0, y1 - y0)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        h, w = img.shape[:2]
        a, bb = max(0, cx - side // 2), max(0, cy - side // 2)
        crop = img[bb:min(h, bb + side), a:min(w, a + side)].copy()
        crop = cv2.resize(crop, (280, 280), interpolation=cv2.INTER_AREA)
        info = np.full((70, 280, 3), 25, np.uint8)
        put_label(info, f"#{r['index']} {r['case']} {r['type']} part {st}", (6, 18), 0.45)
        put_label(info, f"expected {p['expected']}  got {p['cad']}", (6, 40), 0.45)
        prm = {k: v for k, v in r["params"].items() if k != "parts"}
        put_label(info, json.dumps(prm)[:46], (6, 62), 0.4)
        tiles.append(np.vstack([crop, info]))
    if not tiles:
        return 0
    while len(tiles) % 6:
        tiles.append(np.full_like(tiles[0], 255))
    save_png(path, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
    return len(fails)


def report(version: str = "v1", seed: int = SEED, limit: int | None = None) -> dict:
    fz = yaml.safe_load(open(ROOT / "configs" / f"frozen_{version}.yaml", encoding="utf-8"))
    lock = json.loads((ROOT / "configs" / f"frozen_{version}.lock.json").read_text(encoding="utf-8"))
    bases = load_bases()
    for c, b in bases.items():
        BASES_DXDY[c] = b.base_dxdy
        BASE_EXPECTED[c] = b.expected
    d = run_dir(version, seed)
    recs = load_records(d, limit)
    out = {"frozen": {"version": lock["version"], "sha256": lock["sha256"][:16], "created": lock["created"]},
           "synthetic_seed": seed}
    tun = OUT / f"tuning_{version}.json"
    out["1_provided_images_tuning_set"] = real_metrics(json.loads(tun.read_text())) if tun.exists() else "not run"
    out["2_synthetic_held_out"] = synth_metrics(recs, fz) if recs else "not run"
    if recs:
        roc, loco = roc_and_loco(recs, fz, d)
        out["2_synthetic_held_out"]["roc"] = {k: {kk: vv for kk, vv in v.items() if kk != "sweep"}
                                             for k, v in roc.items()}
        out["2_synthetic_held_out"]["leave_one_case_out"] = loco
        (d / "threshold_sweeps.json").write_text(json.dumps({k: v["sweep"] for k, v in roc.items()}, indent=1))
        out["2_synthetic_held_out"]["failures_total"] = gallery(recs, bases, d / "failure_gallery.png")
    new = OUT / f"new_photos_{version}.json"
    nr = json.loads(new.read_text()) if new.exists() else []
    out["3_new_real_photos"] = real_metrics([r for r in nr if any(isinstance(p, dict) and p.get("expected")
                                                                  for p in r["parts"].values())]) if nr else         "none provided (add data/new_photos/<case>/)"
    (d / "metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def compare(seed: int, versions=("v1", "v2", "v3"), limit: int | None = None) -> str:
    """Side-by-side table (markdown) of the versions on the same synthetic samples + tuning set."""
    ms = {v: report(v, seed, limit) for v in versions}
    rows = [("**1. Provided images (tuning set)**", None)]
    for mode, lab in (("cad", "CAD-only"), ("ref", "with reference")):
        rows.append((f"parts agreeing, {lab}", lambda m, mode=mode: (
            "not run" if isinstance(m["1_provided_images_tuning_set"], str) else
            f"{m['1_provided_images_tuning_set'][mode]['agree']}/{m['1_provided_images_tuning_set'][mode]['parts']}")))
    rows.append((f"**2. Synthetic held-out (seed {seed})**", None))
    rows.append(("samples / registration failed", lambda m: f"{m['2_synthetic_held_out']['n_samples']} / "
                                                            f"{m['2_synthetic_held_out']['registration_failed']}"))
    for mode, lab in (("cad", "CAD-only"), ("ref", "with ref (case 1)")):
        for k in ("MISSING", "ANOMALY", "SHIFTED", "WRONG_SIZE"):
            rows.append((f"{k} recall, exact / any defect ({lab})", lambda m, k=k, mode=mode: (
                f"{_frac(m['2_synthetic_held_out'][f'headline_{mode}'].get(f'{k} recall (exact class)'))} / "
                f"{_frac(m['2_synthetic_held_out'][f'headline_{mode}'].get(f'{k} flagged as any defect'))}")))
            rows.append((f"{k} precision ({lab})", lambda m, k=k, mode=mode:
                         _frac(m['2_synthetic_held_out'][f'headline_{mode}'].get(f'{k} precision'))))
        rows.append((f"good parts flagged: hard defect / review ({lab})", lambda m, mode=mode:
                     m["2_synthetic_held_out"][f"headline_{mode}"]["OK parts flagged: hard defect / review"]))
    rows.append(("non-defect variants: OK parts flagged (CAD-only)",
                 lambda m: m["2_synthetic_held_out"]["non_defect_false_alarm_rate_cad"]))
    for mode, lab in (("cad", "CAD-only"), ("ref", "with ref")):
        for t in ("blur", "jpeg", "lighting", "rotate180", "shift_sub"):
            rows.append((f"{t}: images with a HARD false alarm / review only ({lab})", lambda m, t=t, mode=mode: (
                f"{m['2_synthetic_held_out']['by_type'][t][mode]['images_with_hard_defect']} / "
                f"{m['2_synthetic_held_out']['by_type'][t][mode]['images_review_only']}")))
    rows.append(("NOT_VISIBLE reported as MISSING", lambda m: m["2_synthetic_held_out"]["not_visible_reported_missing"]))
    for d in ("scale up (s > 1)", "scale down (s < 1)"):
        rows.append((f"WRONG_SIZE, {d} (CAD-only)", lambda m, d=d:
                     m["2_synthetic_held_out"]["wrong_size_by_direction_cad"].get(d, "-")))
    rows.append(("shift error vs applied, median / p90 px", lambda m: (
        f"{m['2_synthetic_held_out']['shift_error_px']['median']} / {m['2_synthetic_held_out']['shift_error_px']['p90']}")))
    for sig in ms[versions[0]]["2_synthetic_held_out"]["roc"]:
        rows.append((f"AUC {sig}", lambda m, sig=sig: m["2_synthetic_held_out"]["roc"][sig]["auc"]))
    rows.append(("**3. New real photos**", lambda m: m["3_new_real_photos"] if isinstance(m["3_new_real_photos"], str)
                 else f"{m['3_new_real_photos']['cad']['agree']}/{m['3_new_real_photos']['cad']['parts']}"))
    lines = ["| | " + " | ".join(versions) + " |", "|---|" + "---|" * len(versions)]
    for name, f in rows:
        if f is None:
            lines.append(f"| {name} |" + " |" * len(versions))
            continue
        vals = []
        for v in versions:
            try:
                vals.append(str(f(ms[v])))
            except (KeyError, TypeError):
                vals.append("n/a")
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    md = chr(10).join(lines) + chr(10)
    (OUT / f"compare_seed{seed}.md").write_text(md, encoding="utf-8")
    return md


def _frac(v):
    """'18/39 = 0.46' -> '18/39 (0.46)'."""
    if v is None:
        return "-"
    a, _, b = str(v).partition(" = ")
    return f"{a} ({b})" if b else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "tuning", "new", "report", "compare", "bases"])
    ap.add_argument("--version", default="v3", help="frozen version (v3 = final)")
    ap.add_argument("--versions", default="v1,v2,v3", help="compare: comma-separated")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    if a.cmd == "bases":
        load_bases(rebuild=True)
    elif a.cmd == "synth":
        run_synth(a.limit, a.workers, a.seed, a.version)
    elif a.cmd == "tuning":
        run_tuning(a.version)
    elif a.cmd == "new":
        run_new(a.version)
    elif a.cmd == "compare":
        print(compare(a.seed, tuple(a.versions.split(",")), limit=a.limit))
    else:
        print(json.dumps(report(a.version, a.seed, a.limit), indent=1)[:20000])


if __name__ == "__main__":
    main()
