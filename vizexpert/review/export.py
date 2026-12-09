"""Export the operator-labelled parts as a dataset (for evaluating or training a detector).

    python -m vizexpert.review.export --out outputs/reviews/exports/latest [--with-images] [--human-only]

One record per reviewed part (its LATEST review; UNSURE excluded). Every record says whether its label
came from a person (`source: human`) or a script (`source: simulated`, e.g. the ground-truth demo), and
the manifest counts both. --human-only leaves simulated reviews out (a part whose latest review is
simulated but that a person reviewed earlier gets the person's label).


    <out>/manifest.json   what is in the export: counts, label / decision balance, versions, field list
    <out>/labels.jsonl    one JSON record per part
    <out>/labels.csv      the same, flat
    <out>/crops/          <run>_<stencil>_raw.png (photo crop, no drawing) and _cad.png (CAD render crop)
    <out>/images/         (--with-images) the full photos, named by their sha256

The label is the operator's; the pipeline's status is kept next to it (`pipeline_status`), so the
export doubles as an evaluation set for the detector (where did operators disagree?).
`expected_bbox` is in the analysed frame (`frame`: the photo, or the photo turned upright when the
camera was rotated).
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from vizexpert.review.store import ReviewStore

ROOT = Path(__file__).resolve().parents[2]
FIELDS = {
    "sample_id": "<run_id>_<stencil>",
    "label": "operator's status for the part: OK | MISSING | ANOMALY | SHIFTED | WRONG_SIZE",
    "pipeline_status": "the pipeline's final status (frozen detector) in the run's mode",
    "status_cad_only": "the pipeline's CAD-only status (with-reference runs)",
    "decision": "confirm (agrees) | override (disagrees) | resolve (pipeline had said UNCERTAIN)",
    "queue_reason": "why the part was reviewed: review | defect | mode_disagreement | audit",
    "part_name": "part name from the parts JSON", "part_class": "washer | hex nut | bolt | other",
    "stencil": "part label id in the CAD mask",
    "crop": "photo crop (no drawing)", "crop_cad": "CAD render crop of the part",
    "crop_box": "[x0, y0, x1, y1] of the crop in the analysed frame",
    "expected_bbox": "[x, y, w, h] where the CAD places the part, in the analysed frame",
    "frame": "photo | upright (the photo turned upright: camera was rotated)",
    "image": "photo path (project-relative)", "image_sha256": "sha256 of the photo file",
    "image_file": "images/<sha256>.<ext> (only with --with-images)",
    "case_name": "assembly", "mode": "with_reference | cad_only", "reference": "golden-sample photo",
    "detector_version": "pipeline settings the status came from", "config_sha256": "hash of the full settings",
    "run_id": "pipeline run (report stored verbatim in the review DB)",
    "reviewer": "who decided",
    "source": "human (a person in the review app) | simulated (written by a script, e.g. ground truth)", "reviewed_at": "when (UTC)", "note": "operator's note",
    "pipeline_reason": "the pipeline's explanation",
}


def part_class(name: str) -> str:
    n = name.lower()
    for k in ("washer", "hex nut", "bolt"):
        if k in n:
            return k
    return "nut" if re.search(r"(^|[^a-z])nuts?([^a-z]|$)", n) else "other"     # "_" is a separator here


def export_dataset(store: ReviewStore, out: str | Path, with_images: bool = False,
                   human_only: bool = False) -> dict:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "crops").mkdir(parents=True)
    recs = []
    for r in store.latest_reviews(("human",) if human_only else None):
        if r["label"] == "UNSURE":
            continue
        sid = f"{r['run_id']}_{r['stencil']}"
        crop = f"crops/{sid}_raw.png"
        shutil.copy2(store.root / r["crop_raw"], out / crop)
        crop_cad = None
        if r["crop_cad"] and (store.root / r["crop_cad"]).exists():
            crop_cad = f"crops/{sid}_cad.png"
            shutil.copy2(store.root / r["crop_cad"], out / crop_cad)
        image_file = None
        if with_images and r["image_sha256"]:
            src = ROOT / r["image"]
            if src.exists():
                image_file = f"images/{r['image_sha256'][:16]}{src.suffix.lower()}"
                if not (out / image_file).exists():
                    (out / "images").mkdir(exist_ok=True)
                    shutil.copy2(src, out / image_file)
        recs.append({
            "sample_id": sid, "label": r["label"], "pipeline_status": r["pipeline_status"],
            "status_cad_only": r["status_cad_only"], "decision": r["decision"], "queue_reason": r["queue_reason"],
            "part_name": r["part_name"], "part_class": part_class(r["part_name"]), "stencil": r["stencil"],
            "crop": crop, "crop_cad": crop_cad, "crop_box": json.loads(r["crop_box"]),
            "expected_bbox": json.loads(r["expected_bbox"]), "frame": r["analysed_frame"],
            "image": r["image"], "image_sha256": r["image_sha256"], "image_file": image_file,
            "case_name": r["case_name"], "mode": r["mode"], "reference": r["reference"],
            "detector_version": r["detector_version"], "config_sha256": r["config_sha256"],
            "run_id": r["run_id"], "reviewer": r["reviewer"], "source": r["source"], "reviewed_at": r["reviewed_at"], "note": r["note"],
            "pipeline_reason": r["pipeline_reason"]})
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(FIELDS))
        w.writeheader()
        for rec in recs:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in rec.items()})
    manifest = {
        "dataset": "vizexpert operator-labelled parts", "created": _dt.datetime.now(_dt.timezone.utc)
        .isoformat(timespec="seconds"), "n_samples": len(recs),
        "labels": dict(Counter(r["label"] for r in recs)),
        "decisions": dict(Counter(r["decision"] for r in recs)),
        "queue_reasons": dict(Counter(r["queue_reason"] for r in recs)),
        "part_classes": dict(Counter(r["part_class"] for r in recs)),
        "cases": dict(Counter(r["case_name"] for r in recs)),
        "detector_versions": sorted({r["detector_version"] for r in recs}),
        "reviewers": sorted({r["reviewer"] for r in recs}),
        "sources": {k: sum(r["source"] == k for r in recs) for k in ("human", "simulated")},
        "human_only": human_only,
        "images_included": with_images, "files": {"labels": ["labels.jsonl", "labels.csv"], "crops": "crops/",
                                                  "images": "images/" if with_images else None},
        "fields": FIELDS,
        "note": "Labels are review decisions (latest review per part; UNSURE excluded). 'sources' counts labels "
                "given by people (human) and written by a script (simulated, e.g. ground truth for the demo); "
                "simulated labels demonstrate the review loop and are not operator judgements. The pipeline's "
                "own report for every run is kept verbatim in the review database and never modified.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    from vizexpert.review.queue import load_policy
    ap = argparse.ArgumentParser(description="export operator-labelled parts as a dataset")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "reviews" / "exports" / "latest"))
    ap.add_argument("--store", help="review store directory (default: configs/review.yaml store_dir)")
    ap.add_argument("--with-images", action="store_true", help="also copy the full photos")
    ap.add_argument("--human-only", action="store_true", help="leave out simulated (script-written) reviews")
    a = ap.parse_args(argv)
    store = ReviewStore(a.store or load_policy()["store_dir"])
    m = export_dataset(store, a.out, a.with_images, a.human_only)
    print(f"{m['n_samples']} samples -> {a.out}  labels {m['labels']}  decisions {m['decisions']}  "
          f"sources {m['sources']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
