"""Start a fresh review store. The current one is archived, never deleted.

    python -m vizexpert.review.new_store [--store DIR] [--reason "clean demo"]

Moves reviews.db (and any SQLite side files), reviews.jsonl and crops/ into
<store>/archive/<UTC timestamp>/, writes ARCHIVED.json there (when, why, what it held), then creates an
empty store in place. Like the store itself, this is append-only: an archive is never touched again.
exports/ and demo_photos/ stay where they are (exports already carry their own manifest).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import sqlite3
from pathlib import Path

from vizexpert.review.store import ReviewStore

STORE_FILES = ("reviews.db", "reviews.db-journal", "reviews.db-wal", "reviews.db-shm", "reviews.jsonl", "crops")


def _summary(db: Path) -> dict:
    """What the old store held. Read-only and schema-tolerant (works on a v1 store too)."""
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        out = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("runs", "queue_items", "reviews")}
        row = con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        out["schema_version"] = int(row[0]) if row else None
        cols = {r[1] for r in con.execute("PRAGMA table_info(reviews)")}
        if "source" in cols:
            out["reviews_by_source"] = dict(con.execute("SELECT source, COUNT(*) FROM reviews GROUP BY source"))
        out["reviewers"] = [r[0] for r in con.execute("SELECT DISTINCT reviewer FROM reviews ORDER BY 1")]
        return out
    finally:
        con.close()


def archive_store(root: str | Path, reason: str = "") -> Path | None:
    """Move the store's files to root/archive/<stamp>/; return that folder (None if there was nothing)."""
    root = Path(root)
    present = [n for n in STORE_FILES if (root / n).exists()]
    if not present:
        return None
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = root / "archive" / stamp
    n = 1
    while dest.exists():                                  # two resets within a second
        dest = root / "archive" / f"{stamp}_{n}"
        n += 1
    dest.mkdir(parents=True)
    held = _summary(root / "reviews.db")
    for name in present:
        shutil.move(str(root / name), str(dest / name))
    (dest / "ARCHIVED.json").write_text(json.dumps({
        "archived_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "reason": reason, "from": str(root), "files": present, "held": held}, indent=1), encoding="utf-8")
    return dest


def new_store(root: str | Path, reason: str = "") -> tuple[ReviewStore, Path | None]:
    dest = archive_store(root, reason)
    return ReviewStore(root), dest


def main(argv=None) -> int:
    from vizexpert.review.queue import load_policy
    ap = argparse.ArgumentParser(description="archive the current review store and start an empty one")
    ap.add_argument("--store", help="review store directory (default: configs/review.yaml store_dir)")
    ap.add_argument("--reason", default="", help="why (kept in the archive's ARCHIVED.json)")
    a = ap.parse_args(argv)
    root = Path(a.store or load_policy()["store_dir"])
    store, dest = new_store(root, a.reason)
    print(f"archived previous store -> {dest}" if dest else "no previous store to archive")
    print(f"fresh store: {store.db_path}  {store.counts()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
