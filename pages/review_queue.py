"""Operator review queue (Phase 7c): review cards, override-rate panel, labelled-dataset export.

Statistics and exports count HUMAN reviews by default. Simulated reviews (ground truth written by
eval/simulate_reviews.py) only demonstrate the loop; a sidebar toggle includes them, clearly labelled.

Parts reach the queue from the main page ("Send N parts to review") or from the CLI
(`python run.py ... --enqueue`). Decisions are stored in outputs/reviews/ (SQLite + JSONL log) and
never change a pipeline result: each run's report is stored verbatim and protected by triggers.
"""

from __future__ import annotations

import datetime as _dt
import shutil
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vizexpert.review.export import export_dataset  # noqa: E402
from vizexpert.review.queue import load_policy  # noqa: E402
from vizexpert.review.stats import override_stats  # noqa: E402
from vizexpert.review.store import OldStoreError, ReviewStore  # noqa: E402

st.set_page_config(page_title="VizExpert review queue", page_icon=":mag:", layout="wide")

STATUS_CSS = {"OK": "#3cc83c", "PRESENT": "#7fd8b4", "SHIFTED": "#ff8c00", "WRONG_SIZE": "#00a0ff",
              "MISSING": "#e62828", "ANOMALY": "#aa3cc8", "UNCERTAIN": "#e0b800", "UNSURE": "#999999"}
REASON_TEXT = {"review": "pipeline unsure (UNCERTAIN)", "defect": "confirm defect before rejecting",
               "mode_disagreement": "with-reference vs CAD-only disagree", "audit": "audit sample of a passed part"}
DECISION_TEXT = {"confirm": "confirmed the pipeline", "override": "overrode the pipeline",
                 "resolve": "resolved an UNCERTAIN part", "unsure": "unsure (stays in the queue)"}

policy = load_policy()
try:
    store = ReviewStore(policy["store_dir"])
except OldStoreError as e:
    st.error(str(e))
    st.stop()
LABELS = list(policy["labels"])


def chip(text: str, color: str) -> str:
    return (f"<span style='background:{color};color:white;padding:2px 9px;border-radius:6px;font-weight:600;"
            f"font-size:0.85rem'>{text}</span>")


# ---------------------------------------------------------------- sidebar: who + queue selection

sb = st.sidebar
sb.subheader("Reviewer")
reviewer = sb.text_input("Your name (stored with every decision)", key="reviewer", placeholder="e.g. operator 1")
sb.subheader("Queue selection")
state = sb.radio("Show", ["pending", "reviewed", "all"], horizontal=True,
                 format_func={"pending": "To review", "reviewed": "Reviewed", "all": "All"}.get)
reasons = sb.multiselect("Why the part is in the queue", list(REASON_TEXT), default=list(REASON_TEXT),
                         format_func=lambda r: REASON_TEXT[r])
cases = ["all"] + sorted({i["case_name"] for i in store.items("all")})
case = sb.selectbox("Assembly", cases)
per_page = sb.select_slider("Cards per page", [3, 5, 10, 20], value=5)
c = store.counts()
sb.caption(f"{c['runs']} photo(s) · {c['items']} queued part(s) · {c['reviewed']} reviewed "
           f"({c['reviewed_human']} by people, {c['reviewed_simulated']} simulated) · {c['pending']} to review")
sb.subheader("Statistics and export")
include_sim = sb.toggle("Include simulated (ground-truth demo) reviews", value=False,
                        help="Simulated reviews are written by eval/simulate_reviews.py from ground truth. They "
                             "show the review loop working; they are not operator decisions.")
sb.caption("Counting: **human and simulated reviews**" if include_sim else "Counting: **human reviews only**")

# ---------------------------------------------------------------- header

st.title("Operator review queue")
st.caption("Check the parts the pipeline flagged, plus a random audit sample of passed parts. Your decision is "
           "stored next to the pipeline's result, never instead of it: the pipeline report stays exactly as produced.")
if c["items"]:
    st.progress(c["reviewed"] / c["items"], text=f"{c['reviewed']} of {c['items']} parts reviewed")

t_queue, t_rate, t_export, t_store = st.tabs(["Review cards", "Override rate", "Export dataset", "Storage"])

# ---------------------------------------------------------------- review cards

with t_queue:
    items = store.items(state, reasons or None, None if case == "all" else case)
    if not items:
        st.info("Nothing here. Run a photo on the main page and press **Send ... to review**, or "
                "`python run.py --config configs/case1.yaml --batch --enqueue`.")
    pages = max(1, -(-len(items) // per_page))
    page = st.number_input(f"Page (of {pages})", 1, pages, 1) if pages > 1 else 1
    for it in items[(page - 1) * per_page: page * per_page]:
        with st.container(border=True):
            st.markdown(
                f"**{it['stencil']} · {it['part_name']}**  &nbsp; pipeline: "
                f"{chip(it['pipeline_status'], STATUS_CSS.get(it['pipeline_status'], '#666'))} &nbsp; "
                + (f"CAD-only: {chip(it['status_cad_only'], STATUS_CSS.get(it['status_cad_only'], '#666'))} &nbsp; "
                   if it["status_cad_only"] and it["status_cad_only"] != it["pipeline_status"] else "")
                + f"<span style='color:#777'>· {REASON_TEXT[it['queue_reason']]} · {Path(it['image']).name} "
                  f"({it['case_name']}, {it['mode'].replace('_', '-')}) · priority {it['priority']}</span>",
                unsafe_allow_html=True)
            a, b, cc, d = st.columns([1, 1, 1, 1.5])
            a.image(str(store.root / it["crop_annotated"]), caption="expected (status colour) · found (white)",
                    width="stretch")
            b.image(str(store.root / it["crop_raw"]), caption="photo, no drawing", width="stretch")
            if it["crop_cad"]:
                cc.image(str(store.root / it["crop_cad"]), caption="CAD: what it should look like", width="stretch")
            with d:
                st.caption(f"Pipeline: {it['pipeline_reason']}")
                if it["label"]:
                    st.markdown(f"Latest decision: {chip(it['label'], STATUS_CSS.get(it['label'], '#666'))} "
                                f"({DECISION_TEXT[it['decision']]}) by **{it['reviewer']}**"
                                + (" " + chip("simulated", "#777") if it["source"] == "simulated" else "") + ", "
                                f"{it['reviewed_at'][:16].replace('T', ' ')}"
                                + (f"  \n_{it['note']}_" if it["note"] else ""), unsafe_allow_html=True)
                with st.form(f"f_{it['item_id']}", border=False):
                    default = (it["label"] if it["label"] in LABELS else
                               "OK" if it["pipeline_status"] in ("OK", "PRESENT") else
                               it["pipeline_status"] if it["pipeline_status"] in LABELS else None)
                    label = st.radio("What is really there?", LABELS, horizontal=True,
                                     index=LABELS.index(default) if default else None, key=f"l_{it['item_id']}")
                    note = st.text_input("Note (optional)", key=f"n_{it['item_id']}")
                    if st.form_submit_button("Save decision", type="primary"):
                        if not reviewer.strip():
                            st.error("Enter your name in the sidebar first.")
                        elif label is None:
                            st.error("Choose a label.")
                        else:
                            rec = store.add_review(it["item_id"], reviewer, label, note)
                            st.toast(f"{it['stencil']} {it['part_name']}: {label} "
                                     f"({DECISION_TEXT[rec['decision']]})")
                            st.rerun()
                if it["label"]:
                    with st.expander("History"):
                        st.dataframe(pd.DataFrame(store.history(it["item_id"]))[
                            ["reviewed_at", "reviewer", "source", "label", "decision", "note"]], hide_index=True)

# ---------------------------------------------------------------- override rate

with t_rate:
    s = override_stats(store, include_simulated=include_sim)
    if include_sim and s["n_simulated"]:
        st.warning(f"**Review loop demonstrated with simulated reviews.** {s['n_simulated']} of the {s['n']} "
                   "decisions below were written from ground truth by a script, not by an operator. These numbers "
                   "show the loop working; they are not a measured override rate.")
    elif not include_sim:
        st.caption("Human reviews only. Simulated (ground-truth demo) reviews are left out; the sidebar toggle "
                   "includes them.")
    if not s["n"]:
        st.info("No human decisions yet. Review some cards, or turn on **Include simulated (ground-truth demo) "
                "reviews** in the sidebar to see the panel with the demo data." if not include_sim
                else "No decisions yet.")
    else:
        m = st.columns(4)
        m[0].metric("Parts reviewed", s["n"])
        m[1].metric("Override rate", f"{s['override_rate']:.0%}" if s["override_rate"] is not None else "n/a",
                    help="overridden / (confirmed + overridden): how often operators disagree with a status the "
                         "pipeline committed to. UNCERTAIN parts are excluded (the pipeline committed to nothing).")
        m[2].metric("Escape rate (audit)", f"{s['escape_rate']:.0%}" if s["escape_rate"] is not None else "n/a",
                    help=f"audited passed parts that an operator labelled as a defect: "
                         f"{s['audit_escapes']} of {s['audit_n']}")
        st.caption(f"Based on {s['n']} reviewed part(s), {s['audit_n']} of them audit samples. The audit checks "
                   f"{policy['queue']['audit']['rate']:.0%} of passed parts, so a few audited parts cannot estimate "
                   "the miss rate: defects the pipeline passed can easily go unsampled.")
        m[3].metric("To review", c["pending"])
        st.subheader("By pipeline status")
        bs = s["by_status"]
        st.dataframe(bs, hide_index=True, width="stretch")
        st.bar_chart(bs.set_index("pipeline_status")[["confirmed", "overridden", "resolved (was UNCERTAIN)"]],
                     stack=True, height=260)
        l, r = st.columns(2)
        l.subheader("By queue reason")
        l.dataframe(s["by_reason"], hide_index=True, width="stretch")
        r.subheader("By part type")
        r.dataframe(s["by_part_class"], hide_index=True, width="stretch")
        st.subheader("Pipeline status vs operator label")
        st.dataframe(s["confusion"], width="stretch")
        if len(s["overrides"]):
            st.subheader("Overrides")
            st.dataframe(s["overrides"], hide_index=True, width="stretch")

# ---------------------------------------------------------------- export

with t_export:
    st.markdown("Exports every reviewed part (latest decision; UNSURE excluded) as a labelled dataset: "
                "`labels.jsonl` / `labels.csv`, the crops, and a `manifest.json`. It keeps the pipeline's status "
                "next to the operator's label, so it serves both as training data and as an evaluation set.")
    st.markdown("Every record carries `source` (human / simulated) and the manifest counts both. "
                + ("This export **includes simulated** (ground-truth demo) reviews, as set in the sidebar."
                   if include_sim else "This export has **human reviews only** (sidebar setting; CLI: "
                   "`python -m vizexpert.review.export --human-only`)."))
    with_images = st.checkbox("Include the full photos (larger)", value=False)
    n_exportable = c["reviewed"] if include_sim else sum(r["label"] != "UNSURE" for r in store.latest_reviews(("human",)))
    if st.button("Export labelled dataset", type="primary", disabled=n_exportable == 0):
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = store.root / "exports" / f"dataset_{stamp}{'' if include_sim else '_human'}"
        man = export_dataset(store, out, with_images, human_only=not include_sim)
        zip_path = shutil.make_archive(str(out), "zip", out)
        st.session_state["export"] = (str(out), zip_path, man)
    if "export" in st.session_state:
        out, zip_path, man = st.session_state["export"]
        st.success(f"{man['n_samples']} samples exported to `{Path(out).relative_to(ROOT).as_posix()}`")
        st.download_button("Download dataset (.zip)", Path(zip_path).read_bytes(), file_name=Path(zip_path).name,
                           mime="application/zip")
        st.json({k: v for k, v in man.items() if k != "fields"}, expanded=True)
        st.dataframe(pd.read_json(Path(out) / "labels.jsonl", lines=True)[
            ["sample_id", "part_name", "part_class", "pipeline_status", "label", "decision", "queue_reason",
             "reviewer", "source", "crop"]], hide_index=True, width="stretch")

# ---------------------------------------------------------------- storage

with t_store:
    st.caption("Start over with `python -m vizexpert.review.new_store`: the current store is moved to "
               "`archive/<time>/` (never deleted) and an empty one is created.")
    st.markdown(f"Store: `{store.root.relative_to(ROOT).as_posix() if store.root.is_relative_to(ROOT) else store.root}`"
                " · `reviews.db` (SQLite) · `reviews.jsonl` (append-only log, one line per decision) · `crops/`")
    con = sqlite3.connect(store.db_path)
    rows = con.execute("SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
                       "ORDER BY CASE type WHEN 'table' THEN 0 WHEN 'view' THEN 1 WHEN 'index' THEN 2 ELSE 3 END")
    st.code(";\n\n".join(r[2] for r in rows) + ";", language="sql")
    con.close()
    if store.log_path.exists():
        st.caption("Last lines of reviews.jsonl")
        st.code("".join(store.log_path.read_text(encoding="utf-8").splitlines(True)[-5:]), language="json")
