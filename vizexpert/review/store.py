"""Review store: SQLite database (reviews.db) + append-only JSONL log (reviews.jsonl) + crops/.

Reviews NEVER modify pipeline results:
  - `runs.report_json` keeps the pipeline's report.json exactly as produced. Triggers abort any
    UPDATE or DELETE on `runs` and `queue_items`.
  - `reviews` is append-only (triggers abort UPDATE / DELETE). A later review of the same item is a
    new row; the latest one counts, and the history is kept.
  - The pipeline itself never reads this store.
Every review is also appended to reviews.jsonl, a plain-text audit log that survives without SQLite.
Each review records its `source`: 'human' (a person in the app) or 'simulated' (written by a script, e.g.
the ground-truth demo in eval/simulate_reviews.py). Statistics and exports default to human reviews.
To start over, archive the store (python -m vizexpert.review.new_store); nothing is ever deleted.
"""

from __future__ import annotations

import datetime as _dt
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 2                               # 2: reviews.source (human | simulated)

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- one row per analysed photo (pipeline run); immutable
CREATE TABLE IF NOT EXISTS runs (
    run_id           TEXT PRIMARY KEY,          -- sha256 of the report without timestamps / timings
    created          TEXT NOT NULL,             -- when it was added to the store (UTC, ISO 8601)
    case_name        TEXT NOT NULL,
    image            TEXT NOT NULL,             -- photo path (relative to the project when inside it)
    image_sha256     TEXT NOT NULL,
    analysed_frame   TEXT NOT NULL,             -- 'photo' or 'upright' (camera was rotated; see report)
    reference        TEXT,
    mode             TEXT NOT NULL,             -- with_reference | cad_only
    detector_version TEXT NOT NULL,             -- e.g. frozen_v3
    config_sha256    TEXT NOT NULL,             -- hash of the run's full settings (report 'config' block)
    verdict          TEXT NOT NULL,             -- ALL_OK | REVIEW | DEFECTS_FOUND | REGISTRATION_FAILED
    report_json      TEXT NOT NULL              -- the pipeline's report.json, verbatim
);

-- one row per part selected for review; immutable
CREATE TABLE IF NOT EXISTS queue_items (
    item_id          TEXT PRIMARY KEY,          -- run_id + ':' + stencil
    run_id           TEXT NOT NULL REFERENCES runs(run_id),
    stencil          INTEGER NOT NULL,
    part_name        TEXT NOT NULL,
    pipeline_status  TEXT NOT NULL,             -- final status in the run's mode
    status_cad_only  TEXT,                      -- CAD-only status (with-reference runs)
    queue_reason     TEXT NOT NULL,             -- review | defect | mode_disagreement | audit
    priority         INTEGER NOT NULL,
    pipeline_reason  TEXT NOT NULL,             -- the pipeline's own explanation
    expected_bbox    TEXT NOT NULL,             -- JSON [x, y, w, h] in the analysed frame
    crop_box         TEXT NOT NULL,             -- JSON [x0, y0, x1, y1] of the stored crops
    crop_raw         TEXT NOT NULL,             -- crops/<item>_raw.png  (photo, no drawing)
    crop_annotated   TEXT NOT NULL,             -- crops/<item>_ann.png  (expected / found outlines)
    crop_cad         TEXT,                      -- crops/<item>_cad.png  (what the part should look like)
    created          TEXT NOT NULL
);

-- one row per operator decision; append-only
CREATE TABLE IF NOT EXISTS reviews (
    review_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id          TEXT NOT NULL REFERENCES queue_items(item_id),
    reviewer         TEXT NOT NULL,
    label            TEXT NOT NULL,             -- OK | MISSING | ANOMALY | SHIFTED | WRONG_SIZE | UNSURE
    decision         TEXT NOT NULL,             -- confirm | override | resolve | unsure
    pipeline_status  TEXT NOT NULL,             -- copied from the item (snapshot)
    note             TEXT NOT NULL DEFAULT '',
    reviewed_at      TEXT NOT NULL,
    source           TEXT NOT NULL DEFAULT 'human'
                     CHECK (source IN ('human', 'simulated'))  -- simulated = written by a script, not a person
);

CREATE INDEX IF NOT EXISTS idx_items_run ON queue_items(run_id);
CREATE INDEX IF NOT EXISTS idx_reviews_item ON reviews(item_id);

CREATE TRIGGER IF NOT EXISTS runs_no_update BEFORE UPDATE ON runs
BEGIN SELECT RAISE(ABORT, 'pipeline results are immutable: runs cannot be updated'); END;
CREATE TRIGGER IF NOT EXISTS runs_no_delete BEFORE DELETE ON runs
BEGIN SELECT RAISE(ABORT, 'pipeline results are immutable: runs cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS items_no_update BEFORE UPDATE ON queue_items
BEGIN SELECT RAISE(ABORT, 'queue items are immutable'); END;
CREATE TRIGGER IF NOT EXISTS items_no_delete BEFORE DELETE ON queue_items
BEGIN SELECT RAISE(ABORT, 'queue items are immutable'); END;
CREATE TRIGGER IF NOT EXISTS reviews_no_update BEFORE UPDATE ON reviews
BEGIN SELECT RAISE(ABORT, 'reviews are append-only: add a new review instead'); END;
CREATE TRIGGER IF NOT EXISTS reviews_no_delete BEFORE DELETE ON reviews
BEGIN SELECT RAISE(ABORT, 'reviews are append-only'); END;

-- the latest review of every item
CREATE VIEW IF NOT EXISTS latest_reviews AS
SELECT r.* FROM reviews r
JOIN (SELECT item_id, MAX(review_id) AS rid FROM reviews GROUP BY item_id) m ON r.review_id = m.rid;
"""

PASS_STATUSES = ("OK", "PRESENT")
SOURCES = ("human", "simulated")


class OldStoreError(RuntimeError):
    pass


def decision_for(pipeline_status: str, label: str) -> str:
    """confirm: the operator agrees with the pipeline; override: they disagree; resolve: the pipeline
    had sent the part to review (UNCERTAIN) and the operator decided it; unsure: no decision."""
    if label == "UNSURE":
        return "unsure"
    if pipeline_status == "UNCERTAIN":
        return "resolve"
    same = label == pipeline_status or (label == "OK" and pipeline_status in PASS_STATUSES)
    return "confirm" if same else "override"


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class ReviewStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "crops").mkdir(exist_ok=True)
        self.db_path = self.root / "reviews.db"
        self.log_path = self.root / "reviews.jsonl"
        with self.connect() as c:
            cols = {r[1] for r in c.execute("PRAGMA table_info(reviews)")}
            if cols and "source" not in cols:
                raise OldStoreError(
                    f"{self.db_path} uses review-store schema v1 (no human/simulated source on reviews). "
                    "Archive it and start a fresh store: python -m vizexpert.review.new_store")
            c.executescript(SCHEMA)
            c.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    @contextmanager
    def connect(self):
        c = sqlite3.connect(self.db_path)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ------------------------------------------------------------ writes

    def add_run(self, row: dict) -> bool:
        """Insert a run; False if it is already stored (same photo, settings and mode)."""
        with self.connect() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO runs (run_id, created, case_name, image, image_sha256, analysed_frame, "
                "reference, mode, detector_version, config_sha256, verdict, report_json) VALUES "
                "(:run_id, :created, :case_name, :image, :image_sha256, :analysed_frame, :reference, :mode, "
                ":detector_version, :config_sha256, :verdict, :report_json)", {"created": now(), **row})
            return cur.rowcount == 1

    def add_item(self, row: dict) -> bool:
        with self.connect() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO queue_items (item_id, run_id, stencil, part_name, pipeline_status, "
                "status_cad_only, queue_reason, priority, pipeline_reason, expected_bbox, crop_box, crop_raw, "
                "crop_annotated, crop_cad, created) VALUES (:item_id, :run_id, :stencil, :part_name, "
                ":pipeline_status, :status_cad_only, :queue_reason, :priority, :pipeline_reason, :expected_bbox, "
                ":crop_box, :crop_raw, :crop_annotated, :crop_cad, :created)",
                {"created": now(), **row, "expected_bbox": json.dumps(row["expected_bbox"]),
                 "crop_box": json.dumps(row["crop_box"])})
            return cur.rowcount == 1

    def add_review(self, item_id: str, reviewer: str, label: str, note: str = "", source: str = "human") -> dict:
        reviewer = (reviewer or "").strip()
        if not reviewer:
            raise ValueError("a reviewer name is required")
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        with self.connect() as c:
            item = c.execute("SELECT * FROM queue_items WHERE item_id = ?", (item_id,)).fetchone()
            if item is None:
                raise KeyError(item_id)
            rec = {"item_id": item_id, "reviewer": reviewer, "label": label,
                   "decision": decision_for(item["pipeline_status"], label),
                   "pipeline_status": item["pipeline_status"], "note": note.strip(), "reviewed_at": now(),
                   "source": source}
            cur = c.execute("INSERT INTO reviews (item_id, reviewer, label, decision, pipeline_status, note, "
                            "reviewed_at, source) VALUES (:item_id, :reviewer, :label, :decision, :pipeline_status, "
                            ":note, :reviewed_at, :source)", rec)
            rec["review_id"] = cur.lastrowid
        log = {**rec, "run_id": item["run_id"], "stencil": item["stencil"], "part_name": item["part_name"],
               "queue_reason": item["queue_reason"]}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log) + "\n")
        return rec

    # ------------------------------------------------------------ reads

    def items(self, state: str = "pending", reasons: list[str] | None = None, case: str | None = None) -> list[dict]:
        """Queue items with their latest review (if any), highest priority first.
        state: pending (never reviewed, or last review UNSURE) | reviewed | all."""
        q = ("SELECT i.*, r.case_name, r.image, r.mode, r.verdict, r.detector_version, "
             "l.label, l.decision, l.reviewer, l.reviewed_at, l.note, l.source FROM queue_items i "
             "JOIN runs r ON r.run_id = i.run_id LEFT JOIN latest_reviews l ON l.item_id = i.item_id")
        where, args = [], []
        if state == "pending":
            where.append("(l.label IS NULL OR l.label = 'UNSURE')")
        elif state == "reviewed":
            where.append("(l.label IS NOT NULL AND l.label != 'UNSURE')")
        if reasons:
            where.append(f"i.queue_reason IN ({','.join('?' * len(reasons))})")
            args += list(reasons)
        if case:
            where.append("r.case_name = ?")
            args.append(case)
        if where:
            q += " WHERE " + " AND ".join(where)
        q += " ORDER BY i.priority, i.created, i.stencil"
        with self.connect() as c:
            return [dict(r) for r in c.execute(q, args)]

    def counts(self) -> dict:
        with self.connect() as c:
            n_items = c.execute("SELECT COUNT(*) FROM queue_items").fetchone()[0]
            done = c.execute("SELECT COUNT(*) FROM latest_reviews WHERE label != 'UNSURE'").fetchone()[0]
            runs = c.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            by_src = dict(c.execute("SELECT source, COUNT(*) FROM latest_reviews WHERE label != 'UNSURE' "
                                    "GROUP BY source").fetchall())
        return {"runs": runs, "items": n_items, "reviewed": done, "pending": n_items - done,
                "reviewed_human": by_src.get("human", 0), "reviewed_simulated": by_src.get("simulated", 0)}

    def latest_reviews(self, sources: tuple[str, ...] | list[str] | None = None) -> list[dict]:
        """The latest review of every item, counting only reviews from `sources` (default: all).
        With sources=("human",), a part reviewed by a script and later by a person gives the person's review;
        one reviewed only by a script is left out."""
        src = tuple(sources or SOURCES)
        ph = ",".join("?" * len(src))
        q = (f"WITH l AS (SELECT r.* FROM reviews r JOIN (SELECT item_id, MAX(review_id) AS rid FROM reviews "
             f"WHERE source IN ({ph}) GROUP BY item_id) m ON r.review_id = m.rid) "
             "SELECT l.*, i.run_id, i.stencil, i.part_name, i.queue_reason, i.status_cad_only, i.pipeline_reason, "
             "i.expected_bbox, i.crop_box, i.crop_raw, i.crop_annotated, i.crop_cad, r.case_name, r.image, "
             "r.image_sha256, r.analysed_frame, r.mode, r.detector_version, r.config_sha256, r.reference FROM l "
             "JOIN queue_items i ON i.item_id = l.item_id JOIN runs r ON r.run_id = i.run_id ORDER BY l.review_id")
        with self.connect() as c:
            return [dict(r) for r in c.execute(q, src)]

    def history(self, item_id: str) -> list[dict]:
        with self.connect() as c:
            return [dict(r) for r in c.execute("SELECT * FROM reviews WHERE item_id = ? ORDER BY review_id",
                                               (item_id,))]

    def run_report(self, run_id: str) -> dict:
        with self.connect() as c:
            row = c.execute("SELECT report_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else {}
