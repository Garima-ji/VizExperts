"""Operator review queue: selection rules, decisions, immutability of pipeline results, export."""

import json
import sqlite3

import cv2
import numpy as np
import pytest

from vizexpert.review.export import export_dataset, part_class
from vizexpert.review.queue import load_policy, run_id_of, select_items
from vizexpert.review.stats import override_stats
from vizexpert.review.store import ReviewStore, decision_for


def part(stencil, status, cad=None, visible=True, name=None):
    return {"stencil": stencil, "name": name or f"large_washer_{stencil}", "visible": visible, "status": status,
            "status_cad_only": cad, "reason": f"because {status}", "expected_bbox": [10, 10, 20, 20]}


def doc(parts, mode="with_reference", gate="PASS"):
    return {"metadata": {"case_name": "case1", "image": "x.png", "mode": mode, "created": "t", "runtime_s": {}},
            "registration": {"gate": gate, "seconds": 1.0, "from_cache": False, "rotation_path": "identity"},
            "config": {"a": 1}, "summary": {"verdict": "DEFECTS_FOUND"}, "parts": parts}


POLICY = {"queue": {"review": {"priority": 1}, "defect": {"priority": 2}, "mode_disagreement": {"priority": 3},
                    "audit": {"priority": 4, "rate": 0.0}}}


def test_policy_file_loads():
    p = load_policy()
    assert set(p["queue"]) == {"review", "defect", "mode_disagreement", "audit"} and "UNSURE" in p["labels"]


def test_selection_rules_and_priority():
    d = doc([part(2, "OK"), part(6, "MISSING", "MISSING"), part(7, "UNCERTAIN", "OK"), part(8, "OK", "ANOMALY"),
             part(9, "OK", "OK"), part(1, "NOT_VISIBLE", visible=False)])
    items = select_items(d, POLICY, structural={2})
    assert [(i["stencil"], i["queue_reason"]) for i in items] == [(7, "review"), (6, "defect"),
                                                                  (8, "mode_disagreement")]
    # CAD-only runs have no mode disagreement; a failed registration has nothing to review
    assert [i["stencil"] for i in select_items(doc([part(8, "OK", None)], "cad_only"), POLICY)] == []
    assert select_items(doc([part(6, "MISSING")], gate="REGISTRATION_FAILED"), POLICY) == []


def test_audit_sample_is_deterministic_and_rate_controlled():
    d = doc([part(s, "OK", "OK") for s in range(100)])
    pol = {**POLICY, "queue": {**POLICY["queue"], "audit": {"priority": 4, "rate": 0.2}}}
    a, b = select_items(d, pol), select_items(d, pol)
    assert [i["stencil"] for i in a] == [i["stencil"] for i in b] and all(i["queue_reason"] == "audit" for i in a)
    assert 8 <= len(a) <= 35
    full = {**POLICY, "queue": {**POLICY["queue"], "audit": {"priority": 4, "rate": 1.0}}}
    assert len(select_items(d, full)) == 100


def test_run_id_ignores_timestamps_only():
    d1 = doc([part(6, "MISSING")])
    d2 = json.loads(json.dumps(d1))
    d2["metadata"]["created"], d2["registration"]["seconds"] = "later", 99.0
    assert run_id_of(d1) == run_id_of(d2)
    d2["parts"][0]["status"] = "OK"
    assert run_id_of(d1) != run_id_of(d2)


@pytest.mark.parametrize("pipeline,label,decision", [
    ("MISSING", "MISSING", "confirm"), ("MISSING", "OK", "override"), ("PRESENT", "OK", "confirm"),
    ("OK", "ANOMALY", "override"), ("UNCERTAIN", "OK", "resolve"), ("SHIFTED", "UNSURE", "unsure")])
def test_decisions(pipeline, label, decision):
    assert decision_for(pipeline, label) == decision


def _store_with_item(tmp_path, status="MISSING", stencil=6):
    store = ReviewStore(tmp_path / "rev")
    d = doc([part(stencil, status)])
    rid = run_id_of(d)
    store.add_run({"run_id": rid, "case_name": "case1", "image": "x.png", "image_sha256": "ab" * 32,
                   "analysed_frame": "photo", "reference": None, "mode": "with_reference",
                   "detector_version": "frozen_v3", "config_sha256": "c" * 16, "verdict": "DEFECTS_FOUND",
                   "report_json": json.dumps(d)})
    for k in ("raw", "ann", "cad"):
        cv2.imwrite(str(store.root / "crops" / f"{rid}_{stencil}_{k}.png"), np.full((8, 8, 3), 100, np.uint8))
    it = select_items(d, POLICY)[0]
    store.add_item({**it, "item_id": f"{rid}:{stencil}", "run_id": rid, "crop_box": [0, 0, 8, 8],
                    "crop_raw": f"crops/{rid}_{stencil}_raw.png", "crop_annotated": f"crops/{rid}_{stencil}_ann.png",
                    "crop_cad": f"crops/{rid}_{stencil}_cad.png"})
    return store, rid, f"{rid}:{stencil}", d


def test_reviews_never_modify_pipeline_results(tmp_path):
    store, rid, item, d = _store_with_item(tmp_path)
    before = store.run_report(rid)
    store.add_review(item, "op1", "OK", "washer is there")
    assert store.run_report(rid) == before == d                       # report kept verbatim
    con = sqlite3.connect(store.db_path)
    for sql in ("UPDATE runs SET verdict = 'ALL_OK'", "DELETE FROM runs", "UPDATE queue_items SET pipeline_status='OK'",
                "UPDATE reviews SET label = 'MISSING'", "DELETE FROM reviews"):
        with pytest.raises(sqlite3.DatabaseError):
            con.execute(sql)
    con.close()


def test_latest_review_wins_history_kept_and_log_appended(tmp_path):
    store, rid, item, _ = _store_with_item(tmp_path)
    with pytest.raises(ValueError):
        store.add_review(item, "  ", "OK")                             # reviewer required
    store.add_review(item, "op1", "UNSURE")
    assert [i["item_id"] for i in store.items("pending")] == [item]   # UNSURE stays in the queue
    store.add_review(item, "op2", "OK", "present, just dark")
    assert store.items("pending") == [] and store.items("reviewed")[0]["label"] == "OK"
    assert [h["label"] for h in store.history(item)] == ["UNSURE", "OK"]
    log = [json.loads(l) for l in store.log_path.read_text(encoding="utf-8").splitlines()]
    assert [l["label"] for l in log] == ["UNSURE", "OK"] and log[-1]["decision"] == "override"
    s = override_stats(store)
    assert s["n"] == 1 and s["override_rate"] == 1.0


def test_export_dataset(tmp_path):
    store, rid, item, _ = _store_with_item(tmp_path)
    store.add_review(item, "op1", "MISSING")
    m = export_dataset(store, tmp_path / "ds")
    assert m["n_samples"] == 1 and m["labels"] == {"MISSING": 1} and m["decisions"] == {"confirm": 1}
    rec = json.loads((tmp_path / "ds" / "labels.jsonl").read_text(encoding="utf-8"))
    assert rec["label"] == "MISSING" and rec["pipeline_status"] == "MISSING" and rec["part_class"] == "washer"
    assert (tmp_path / "ds" / rec["crop"]).exists() and (tmp_path / "ds" / rec["crop_cad"]).exists()
    assert (tmp_path / "ds" / "labels.csv").exists() and (tmp_path / "ds" / "manifest.json").exists()


def test_part_class():
    assert part_class("hex nut style 1 gradeab_iso-7_BRep_1.017") == "hex nut"
    assert part_class("Bolts_M8_2") == "bolt" and part_class("M8_nuts_3") == "nut" and part_class("box") == "other"


def test_simulated_reviews_are_separate_from_human_ones(tmp_path):
    store, rid, item, _ = _store_with_item(tmp_path)
    with pytest.raises(ValueError):
        store.add_review(item, "script", "OK", source="robot")
    store.add_review(item, "demo (ground truth)", "OK", source="simulated")
    assert override_stats(store)["n"] == 0                            # default: human reviews only
    s = override_stats(store, include_simulated=True)
    assert s["n"] == 1 and s["n_simulated"] == 1 and s["n_human"] == 0
    c = store.counts()
    assert c["reviewed_simulated"] == 1 and c["reviewed_human"] == 0
    store.add_review(item, "op1", "MISSING")                          # a person reviews it afterwards
    assert override_stats(store)["n_human"] == 1
    log = [json.loads(l) for l in store.log_path.read_text(encoding="utf-8").splitlines()]
    assert [l["source"] for l in log] == ["simulated", "human"]


def test_export_counts_sources_and_human_only(tmp_path):
    store, rid, item, _ = _store_with_item(tmp_path)
    store.add_review(item, "op1", "MISSING")
    store.add_review(item, "demo (ground truth)", "OK", source="simulated")    # latest review is simulated
    m = export_dataset(store, tmp_path / "all")
    assert m["sources"] == {"human": 0, "simulated": 1} and m["labels"] == {"OK": 1} and not m["human_only"]
    m = export_dataset(store, tmp_path / "human", human_only=True)
    assert m["sources"] == {"human": 1, "simulated": 0} and m["labels"] == {"MISSING": 1} and m["human_only"]
    rec = json.loads((tmp_path / "human" / "labels.jsonl").read_text(encoding="utf-8"))
    assert rec["source"] == "human" and rec["reviewer"] == "op1"


def test_new_store_archives_instead_of_deleting(tmp_path):
    from vizexpert.review.new_store import new_store
    store, rid, item, _ = _store_with_item(tmp_path)
    store.add_review(item, "op1", "OK")
    fresh, dest = new_store(store.root, reason="clean demo")
    assert fresh.counts()["items"] == 0 and fresh.items("all") == []
    assert (dest / "reviews.db").exists() and (dest / "reviews.jsonl").exists() and (dest / "crops").is_dir()
    info = json.loads((dest / "ARCHIVED.json").read_text(encoding="utf-8"))
    assert info["reason"] == "clean demo" and info["held"]["reviews"] == 1 and info["held"]["queue_items"] == 1
    assert ReviewStore(dest).latest_reviews()[0]["label"] == "OK"     # the archive is still a readable store


def test_old_schema_store_is_refused_not_migrated(tmp_path):
    from vizexpert.review.store import OldStoreError
    con = sqlite3.connect(tmp_path / "reviews.db")
    con.execute("CREATE TABLE reviews (review_id INTEGER PRIMARY KEY, item_id TEXT, reviewer TEXT)")
    con.commit()
    con.close()
    with pytest.raises(OldStoreError):
        ReviewStore(tmp_path)
