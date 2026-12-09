"""VizExpert CLI: verify the parts of a real photo against a CAD render.

Single photo (inputs given explicitly; --config supplies the case settings such as the
front-face parts and the mm scale reference):

    python run.py --config configs/case1.yaml --cad data/AI_sample_CAD/FG_00.png \\
        --mask data/AI_sample_CAD/Mask_00_00.bmp --json data/AI_sample_CAD/0000.json \\
        --real data/AI_sample_CAD/BG_00_TestImage.png [--reference data/AI_sample_CAD/BG_00.png] \\
        --out outputs/run

Any of --cad / --mask / --json / --reference left out is taken from the case config.
Batch: every photo listed in the case config (data.real_images):

    python run.py --config configs/case1.yaml --batch --out outputs/run

Writes <out>/<case>/<photo>/report.json, report.csv, overlay.png, panel.png, tiles.png
(+ <out>/<case>/batch_summary.csv in batch mode). --enqueue also adds each photo's flagged parts to
the operator review queue (outputs/reviews; review them on the app's "review queue" page). Registration results are cached in
outputs/cache/registration (keyed by a hash of CAD + mask + photo + settings); --no-cache
disables that. Exit code: 0 all OK, 1 defects or review, 2 registration failed / error.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"),
                    help="case config (configs/case1.yaml, configs/case2.yaml) or default.yaml")
    ap.add_argument("--cad", help="CAD render (PNG)")
    ap.add_argument("--mask", help="part-label mask (BMP, labels in the red channel)")
    ap.add_argument("--json", help="parts JSON (StencilValue / Name per part)")
    ap.add_argument("--real", action="append", default=[], help="real photo (repeatable)")
    ap.add_argument("--reference", help="known-good photo of the same assembly (optional; enables S4)")
    ap.add_argument("--no-reference", action="store_true", help="ignore the case config's reference photo")
    ap.add_argument("--batch", action="store_true", help="run every photo listed in the case config")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "run"))
    ap.add_argument("--no-s2", action="store_true", help="skip the DINOv2 appearance signal")
    ap.add_argument("--no-cache", action="store_true", help="always re-run registration")
    ap.add_argument("--no-figures", action="store_true", help="write report.json / report.csv only")
    ap.add_argument("--enqueue", action="store_true",
                    help="add each photo's flagged parts to the operator review queue (configs/review.yaml)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    from vizexpert.config import load_config
    from vizexpert.io.loader import load_case
    from vizexpert.pipeline import Pipeline
    from vizexpert.report.writer import write_report

    cfg = load_config(a.config)
    data = copy.deepcopy(cfg.get("data") or {})
    for key, val in (("cad", a.cad), ("mask", a.mask), ("parts_json", a.json)):
        if val:
            data[key] = Path(val).resolve()
        if not data.get(key):
            print(f"error: --{'json' if key == 'parts_json' else key} is required (not in {a.config})",
                  file=sys.stderr)
            return 2
    data.setdefault("root", Path(data["cad"]).parent)
    cfg["data"] = data
    reference = None if a.no_reference else (a.reference or data.get("reference"))
    photos = [Path(p) for p in a.real]
    if a.batch:
        photos += [Path(p) for p in data.get("real_images", [])]
    if not photos:
        print("error: give --real PHOTO (repeatable) or --batch", file=sys.stderr)
        return 2

    case = load_case(cfg)
    if a.no_s2:
        cfg["presence"]["s2_enabled"] = False
    t = time.perf_counter()
    pipe = Pipeline(cfg, cache_dir=None if a.no_cache else ROOT / "outputs" / "cache" / "registration")
    print(f"{case.name}: {len(case.parts)} parts; DINOv2 {'on' if pipe.s2 else 'off'} "
          f"(loaded in {time.perf_counter() - t:.1f} s)")
    out_root = Path(a.out) / case.name
    store = policy = None
    if a.enqueue:
        from vizexpert.review.queue import enqueue, load_policy
        from vizexpert.review.store import ReviewStore
        policy = load_policy()
        store = ReviewStore(policy["store_dir"])
    worst, rows = 0, []
    for photo in photos:
        ref = reference if reference and Path(reference).resolve() != photo.resolve() else None
        res = pipe.run(case, photo, ref)
        w = write_report(res, out_root / photo.stem, figures=not a.no_figures)
        sm = w["report"]["summary"]
        tm = res.timings
        print(f"  {photo.name}: {sm['verdict']}  registration {res.registration.gate}"
              f"{' (cached)' if res.registration_cached else ''}  mode {res.mode}  "
              f"{tm['total']:.1f} s (registration {tm['registration']:.1f}, presence {tm.get('presence', 0):.1f}, "
              f"location {tm.get('location', 0):.1f})")
        for d in sm["defects"] + sm["review"]:
            print(f"      {d}")
        print(f"      -> {w['paths']['report_json'].parent}")
        if store is not None:
            q = enqueue(store, res, policy, w["report"])
            print(f"      review queue: {q['n_items']} part(s) selected, {q['n_new']} new (run {q['run_id']})")
        worst = max(worst, {"ALL_OK": 0, "DEFECTS_FOUND": 1, "REVIEW": 1}.get(sm["verdict"], 2))
        rows.append({"image": photo.name, "verdict": sm["verdict"], "registration": res.registration.gate,
                     "mode": res.mode, "defects": "; ".join(sm["defects"]), "review": "; ".join(sm["review"]),
                     "seconds": round(tm["total"], 1)})
    if a.batch:
        with open(out_root / "batch_summary.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return worst


if __name__ == "__main__":
    sys.exit(main())
