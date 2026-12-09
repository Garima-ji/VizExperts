"""Fill the review queue for a demo and, optionally, answer part of it with SIMULATED reviews.

    python -m vizexpert.review.new_store --reason "clean demo"      # optional: archive the old store first
    python eval/simulate_reviews.py [--simulate synthetic|all|none]

1. Runs the frozen pipeline (with reference) on every photo of case 1 and case 2 and on 8 held-out
   synthetic samples (seed 2028; saved to <store>/demo_photos/), and queues the parts the review
   policy selects. Re-running adds nothing new (runs are identified by their report).
2. Answers queued parts from GROUND TRUTH, stored with source = 'simulated' and reviewer
   "demo (ground truth)":
     synthetic  (default) only the synthetic samples' parts: the real photos stay in the queue for a person
     all        every queued part (real photos use data/expected/<case>.yaml)
     none       leave everything for a person
   BORDERLINE ground truth (within 15% of a threshold) becomes UNSURE, so the part stays in the queue.

Simulated reviews demonstrate the review loop (queue -> decision -> export). They are not operator
judgements: the app's override-rate panel and the export leave them out unless asked to include them.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.evaluate import load_bases  # noqa: E402
from eval.synth_defects import make_sample  # noqa: E402
from vizexpert.config import load_config  # noqa: E402
from vizexpert.io.loader import load_case  # noqa: E402
from vizexpert.pipeline import Pipeline, load_s2  # noqa: E402
from vizexpert.review.queue import enqueue, load_policy  # noqa: E402
from vizexpert.review.store import ReviewStore  # noqa: E402

SEED = 2028                                          # held out: never used for tuning
SAMPLES = [60, 54, 42, 96, 126, 144, 109, 7]         # a mix of defect types, both assemblies
REVIEWER = "demo (ground truth)"
SYNTH = re.compile(r"synth_(\d+)_(\d+)_")


def truth(item: dict, bases) -> str:
    m = SYNTH.search(item["image"])
    if m:
        _, spec = make_sample(bases, int(m.group(1)), int(m.group(2)))
        t = spec["expected"].get(str(item["stencil"]), "OK")
    else:
        exp = yaml.safe_load((ROOT / "data" / "expected" / f"{item['case_name']}.yaml").read_text(encoding="utf-8"))
        t = (exp["images"][Path(item["image"]).name].get("non_ok") or {}).get(item["stencil"], "OK")
    return "UNSURE" if t == "BORDERLINE" else t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--simulate", choices=["synthetic", "all", "none"], default="synthetic")
    ap.add_argument("--store", help="review store directory (default: configs/review.yaml store_dir)")
    a = ap.parse_args(argv)

    policy = load_policy()
    store = ReviewStore(a.store or policy["store_dir"])
    photos = store.root / "demo_photos"
    photos.mkdir(exist_ok=True)
    bases = load_bases()
    cfgs = {c: load_config(ROOT / "configs" / f"{c}.yaml") for c in ("case1", "case2")}
    s2 = load_s2(cfgs["case1"]["presence"])
    cache = ROOT / "outputs" / "cache" / "registration"
    pipes = {c: Pipeline(cfgs[c], s2_model=s2, cache_dir=cache) for c in cfgs}
    cases = {c: load_case(cfgs[c]) for c in cfgs}

    jobs = [(c, Path(p), None) for c in cfgs for p in cfgs[c]["data"].get("real_images", [])]
    for i in SAMPLES:
        img, spec = make_sample(bases, SEED, i)
        f = photos / f"synth_{SEED}_{i:05d}_{spec['type']}.png"
        if not f.exists():
            cv2.imwrite(str(f), img)
        jobs.append((spec["case"], f, bases[spec["case"]].registration if spec["local"] else None))
    for c, photo, reg in jobs:
        ref = cfgs[c]["data"].get("reference")
        ref = ref if ref and Path(ref).resolve() != photo.resolve() else None    # as run.py: not against itself
        res = pipes[c].run(cases[c], photo, ref, registration=reg)
        q = enqueue(store, res, policy)
        print(f"{c} {photo.name}: {q['n_items']} part(s) selected, {q['n_new']} new")

    n = 0
    if a.simulate != "none":
        for it in store.items("pending"):
            if a.simulate == "synthetic" and not SYNTH.search(it["image"]):
                continue
            store.add_review(it["item_id"], REVIEWER, truth(it, bases), "simulated from ground truth",
                             source="simulated")
            n += 1
    print(f"{n} simulated review(s) added; store: {store.counts()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
