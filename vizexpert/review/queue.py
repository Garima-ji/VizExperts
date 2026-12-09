"""Which parts an operator reviews, and adding a pipeline run to the review store.

Selection works on the report document alone (`select_items`), so it is the same for the app, the
CLI (`run.py --enqueue`) and tests. Every visible, non-structural part gets at most one item, with
the highest-priority reason it qualifies for:

  review             the pipeline sent the part to review (UNCERTAIN)
  defect             MISSING / ANOMALY / SHIFTED / WRONG_SIZE: confirm before the assembly is rejected
  mode_disagreement  with-reference and CAD-only statuses differ (with-reference runs only)
  audit              a deterministic random sample of passed parts (OK / PRESENT), to measure escapes

Enqueueing stores the pipeline's report verbatim (immutable) and three crops per item: the raw
photo, the photo with expected / found outlines, and the CAD render of the part.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from vizexpert import DETECTOR_VERSION
from vizexpert.report.writer import build_report, json_text, rel_path
from vizexpert.review.store import ReviewStore

ROOT = Path(__file__).resolve().parents[2]
DEFECT = ("MISSING", "ANOMALY", "SHIFTED", "WRONG_SIZE")
PASSED = ("OK", "PRESENT")
VOLATILE = (("metadata", "created"), ("metadata", "runtime_s"), ("registration", "seconds"),
            ("registration", "from_cache"))


def load_policy(path: str | Path | None = None) -> dict:
    path = Path(path or ROOT / "configs" / "review.yaml")
    pol = yaml.safe_load(path.read_text(encoding="utf-8"))
    pol["store_dir"] = str((path.parent / pol["store_dir"]).resolve())
    return pol


def run_id_of(doc: dict) -> str:
    """Stable id of a pipeline run: the report without timestamps / timings."""
    d = json.loads(json.dumps(doc))
    for a, b in VOLATILE:
        d.get(a, {}).pop(b, None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def config_sha(doc: dict) -> str:
    return hashlib.sha256(json.dumps(doc.get("config", {}), sort_keys=True).encode()).hexdigest()[:16]


def _audit_pick(run_id: str, stencil: int, rate: float) -> bool:
    h = int(hashlib.sha256(f"{run_id}:{stencil}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def select_items(doc: dict, policy: dict, structural: set[int] = frozenset()) -> list[dict]:
    """[{stencil, part_name, pipeline_status, status_cad_only, queue_reason, priority, pipeline_reason,
    expected_bbox}] for one report, highest priority first. Registration failures give no items
    (there are no part statuses to review)."""
    if doc["registration"]["gate"] == "REGISTRATION_FAILED":
        return []
    q = policy["queue"]
    rid = run_id_of(doc)
    with_ref = doc["metadata"]["mode"] == "with_reference"
    out = []
    for p in doc["parts"]:
        st = p["status"]
        if not p["visible"] or st == "NOT_VISIBLE" or p["stencil"] in structural:
            continue
        cad = p.get("status_cad_only")
        if st == "UNCERTAIN":
            reason = "review"
        elif st in DEFECT:
            reason = "defect"
        elif with_ref and cad is not None and cad != st:
            reason = "mode_disagreement"
        elif st in PASSED and _audit_pick(rid, p["stencil"], float(q["audit"]["rate"])):
            reason = "audit"
        else:
            continue
        out.append({"stencil": int(p["stencil"]), "part_name": p["name"], "pipeline_status": st,
                    "status_cad_only": cad, "queue_reason": reason, "priority": int(q[reason]["priority"]),
                    "pipeline_reason": p.get("reason") or "", "expected_bbox": p["expected_bbox"]})
    return sorted(out, key=lambda i: (i["priority"], i["stencil"]))


def analysed_frame(doc: dict) -> str:
    """'upright' when the camera was rotated and the pipeline analysed the photo turned upright."""
    path = str(doc["registration"].get("rotation_path") or "off")
    return "upright" if path == "warp" or path.startswith("rot90") else "photo"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def enqueue(store: ReviewStore, res, policy: dict, doc: dict | None = None) -> dict:
    """Add a pipeline run and its selected parts to the store (idempotent: the same photo, settings
    and mode give the same run and item ids). Returns {run_id, new_run, n_items, n_new}."""
    from vizexpert.viz import stages as S
    from vizexpert.viz.overlay import save_png

    doc = doc or build_report(res)
    rid = run_id_of(doc)
    img_path = Path(res.image_path)
    new_run = store.add_run({
        "run_id": rid, "case_name": doc["metadata"]["case_name"], "image": rel_path(img_path) or img_path.name,
        "image_sha256": _sha256_file(img_path) if img_path.exists() else "",
        "analysed_frame": analysed_frame(doc),
        "reference": doc["metadata"].get("reference"), "mode": doc["metadata"]["mode"],
        "detector_version": DETECTOR_VERSION, "config_sha256": config_sha(doc),
        "verdict": doc["summary"]["verdict"], "report_json": json_text(doc)})
    structural = set(res.ctx.parents) if getattr(res, "ctx", None) is not None else set()
    items = select_items(doc, policy, structural)
    n_new = 0
    size, ctxf = int(policy["crop"]["size_px"]), float(policy["crop"]["context"])
    for it in items:
        item_id = f"{rid}:{it['stencil']}"
        roi = next(r for r in res.rois if r.stencil == it["stencil"])
        ann = S.annotated_part(res, it["stencil"])
        if ann is None:
            continue
        box = S.zoom_box(roi, res.real_bgr.shape, ctxf)
        a, b, c, d = box
        stem = f"{rid}_{it['stencil']}"
        files = {"crop_raw": f"crops/{stem}_raw.png", "crop_annotated": f"crops/{stem}_ann.png",
                 "crop_cad": f"crops/{stem}_cad.png"}
        if not (store.root / files["crop_raw"]).exists():
            save_png(store.root / files["crop_raw"], S.fit(res.real_bgr[b:d, a:c], size))
            save_png(store.root / files["crop_annotated"], S.fit(ann[0][b:d, a:c], size))
            cad = S.cad_crop(res, it["stencil"], size)
            if cad is not None:
                save_png(store.root / files["crop_cad"], cad)
            else:
                files["crop_cad"] = None
        n_new += store.add_item({**it, "item_id": item_id, "run_id": rid, "crop_box": [a, b, c, d], **files})
    return {"run_id": rid, "new_run": new_run, "n_items": len(items), "n_new": n_new}
