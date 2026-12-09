"""VizExpert demo app: check a photo of an assembly against its CAD model.

    streamlit run app.py

A thin wrapper over vizexpert.pipeline (the same code as the CLI and the notebook) and the
figure functions in vizexpert.viz. Detector settings are the final frozen version (v3); they are
deliberately not adjustable here, because the reported accuracy holds only for those settings.
Registration results are cached on disk (outputs/cache/registration, shared with the CLI), and
DINOv2 is loaded once per server.
"""

from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from vizexpert.config import load_config  # noqa: E402
from vizexpert.io.loader import load_case  # noqa: E402
from vizexpert.pipeline import Pipeline, load_s2  # noqa: E402
from vizexpert.report.writer import MM_NOTE, build_report, csv_rows, csv_text, json_text, summary  # noqa: E402
from vizexpert.review.queue import enqueue, load_policy, select_items  # noqa: E402
from vizexpert.review.store import ReviewStore  # noqa: E402
from vizexpert.viz import stages as S  # noqa: E402
from vizexpert.viz.result import panel, result_overlay, zoom_tiles  # noqa: E402

PRESETS = {"Case 1: box with washers and nuts": "case1", "Case 2: plate with M8 bolts": "case2"}
CACHE_DIR = ROOT / "outputs" / "cache" / "registration"
UPLOAD_DIR = ROOT / "outputs" / "app_uploads"
IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]
WITH_REF, CAD_ONLY = "With reference (recommended)", "CAD-only"
STATUS_CSS = {"OK": "#3cc83c", "PRESENT": "#96ebc8", "SHIFTED": "#ff8c00", "WRONG_SIZE": "#00a0ff",
              "MISSING": "#e62828", "ANOMALY": "#aa3cc8", "UNCERTAIN": "#ffdc00", "NOT_VISIBLE": "#bbbbbb"}
GATE_CSS = {"PASS": "#2e9e44", "WARN": "#e0a000", "REGISTRATION_FAILED": "#d32f2f"}
VERDICT_CSS = {"ALL_OK": "#2e9e44", "REVIEW": "#e0a000", "DEFECTS_FOUND": "#d32f2f", "REGISTRATION_FAILED": "#d32f2f"}

st.set_page_config(page_title="VizExpert", page_icon=":mag:", layout="wide")


# ---------------------------------------------------------------- cached resources

@st.cache_data(show_spinner=False)
def case_config(case_key: str) -> dict:
    return load_config(ROOT / "configs" / f"{case_key}.yaml")


@st.cache_data(show_spinner=False)
def review_policy() -> dict:
    return load_policy()


@st.cache_resource(show_spinner="Loading DINOv2 (once per server)...")
def s2_model():
    return load_s2(case_config("case1")["presence"])


@st.cache_resource(show_spinner=False)
def pipeline(case_key: str, across_flats_mm: float):
    cfg = copy.deepcopy(case_config(case_key))
    if float(across_flats_mm) != float(cfg["scale"]["across_flats_mm"]):    # only when changed: the report
        cfg["scale"]["across_flats_mm"] = float(across_flats_mm)            # then matches the CLI's exactly
    # (across-flats changes mm values only, never a status)
    return cfg, load_case(cfg), Pipeline(cfg, s2_model=s2_model(), cache_dir=CACHE_DIR)


@st.cache_resource(show_spinner=False, max_entries=24)
def run(case_key: str, across_flats_mm: float, image: str, reference: str | None):
    """Pipeline result for (case, photo, reference). Keyed by file paths; uploads are saved under a
    content hash, so a changed upload is a new key."""
    _, case, pipe = pipeline(case_key, across_flats_mm)
    return pipe.run(case, Path(image), reference=Path(reference) if reference else None)


def save_upload(f) -> Path:
    data = f.getvalue()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    p = UPLOAD_DIR / f"{hashlib.sha256(data).hexdigest()[:12]}_{Path(f.name).name}"
    if not p.exists():
        p.write_bytes(data)
    return p


def badge(label: str, text: str, color: str) -> str:
    return (f"<div style='font-size:0.8rem;color:#888;margin-bottom:2px'>{label}</div>"
            f"<span style='background:{color};color:white;padding:5px 12px;border-radius:7px;"
            f"font-weight:600;font-size:1.05rem'>{text}</span>")


def style_status(df: pd.DataFrame, cols=("status",)):
    def css(v):
        c = STATUS_CSS.get(str(v))
        return f"background-color:{c};color:{'black' if v in ('PRESENT', 'UNCERTAIN', 'OK') else 'white'}" if c else ""
    return df.style.map(css, subset=[c for c in cols if c in df.columns])


# ---------------------------------------------------------------- sidebar: inputs

sb = st.sidebar
sb.title("VizExpert")
sb.caption("Checks a photo of an assembly against its CAD model: is every part there, in place and the right size?")

sb.subheader("1. Assembly (CAD model)")
preset = sb.radio("Preset: CAD render, part-label mask and parts list", list(PRESETS), label_visibility="collapsed")
case_key = PRESETS[preset]
cfg0 = case_config(case_key)
samples = [Path(p) for p in cfg0["data"]["real_images"]]
default_ref = cfg0["data"].get("reference")

sb.subheader("2. Photo to check")
upload = sb.file_uploader("Upload a photo of the assembly", type=IMAGE_TYPES, key=f"photo_{case_key}")
sample_names = [p.name for p in samples]
sample = sb.selectbox("... or a sample photo", sample_names, index=1 if len(samples) > 1 else 0,
                      disabled=upload is not None, key=f"sample_{case_key}")
image_path = save_upload(upload) if upload is not None else samples[sample_names.index(sample)]

sb.subheader("3. Golden-sample reference (optional)")
ref_upload = sb.file_uploader("Upload a photo of a known-good assembly (same camera set-up)", type=IMAGE_TYPES,
                              key=f"ref_{case_key}")
reference_path = None
if ref_upload is not None:
    reference_path = save_upload(ref_upload)
elif default_ref:
    if sb.checkbox(f"Use the case's reference photo ({Path(default_ref).name})", value=True, key=f"useref_{case_key}"):
        reference_path = Path(default_ref)
else:
    sb.caption("This case has no reference photo. Upload one to enable the recommended mode.")

sb.subheader("4. Mode")
mode_choice = sb.radio("Mode", [WITH_REF, CAD_ONLY], index=0 if reference_path else 1,
                       disabled=reference_path is None, label_visibility="collapsed",
                       help="With reference: each part is also compared with the golden-sample photo. It catches "
                            "scribbles and wrong parts without peers, and classifies moved parts better, but it "
                            "flags any visible change. CAD-only: no golden sample needed; robust to harmless "
                            "variation, but weak on appearance defects.")
use_ref = mode_choice == WITH_REF and reference_path is not None

sb.subheader("5. Scale (mm)")
across = sb.number_input("Across-flats size of the reference hardware (mm)",
                         value=float(cfg0["scale"]["across_flats_mm"]), min_value=1.0, max_value=200.0, step=0.5,
                         help="Nominal width across flats of the hex parts used as the mm scale. It changes only the "
                              "mm values, never a status.")
sb.divider()
sb.caption("Thresholds are fixed to the evaluated configuration (frozen_v3).")


# ---------------------------------------------------------------- run

st.title("Check a photo against its CAD model")
with st.spinner("Running: registration takes 10-60 s the first time for a photo (then it is cached), "
                "the part checks about 15-30 s..."):
    res = run(case_key, across, str(image_path), str(reference_path) if use_ref else None)
doc = build_report(res)
sm = summary(res)
reg = res.registration

# ---------------------------------------------------------------- header: QA badge, verdict, downloads

c = st.columns([1.5, 1.3, 1.0, 1.1, 1.1])
gate_txt = {"PASS": "PASS", "WARN": "WARN (check alignment)", "REGISTRATION_FAILED": "FAILED"}.get(reg.gate, reg.gate)
c[0].markdown(badge("Registration QA", f"{gate_txt} · RMSE {reg.edge_rmse:.1f} px"
                    if reg.gate != "REGISTRATION_FAILED" else gate_txt, GATE_CSS.get(reg.gate, "#666")),
              unsafe_allow_html=True)
c[1].markdown(badge("Verdict", sm["verdict"].replace("_", " "), VERDICT_CSS.get(sm["verdict"], "#666")),
              unsafe_allow_html=True)
c[2].metric("Parts checked", f"{sm['n_checked']} of {sm['n_parts']}",
            help="The others are NOT_VISIBLE: (almost) hidden in this view of the CAD model, so not judged.")
c[3].markdown(badge("Mode", "WITH REFERENCE" if res.mode == "with_reference" else "CAD-ONLY",
                    "#1565c0" if res.mode == "with_reference" else "#607d8b"), unsafe_allow_html=True)
c[4].metric("Camera rotation", f"{reg.rotation_deg:.0f}°" if reg.rotation_deg is not None else "n/a",
            help=f"in-plane rotation of the photo vs the CAD; path: {reg.rotation_path}")

st.caption(f"Photo: **{Path(image_path).name}** · reference: "
           f"**{Path(reference_path).name if use_ref else 'none'}** · edge coverage "
           f"{(reg.edge_coverage or 0):.2f} · registration {reg.seconds:.0f} s"
           f"{' (cached)' if res.registration_cached else ''} · total {res.timings.get('total', 0):.0f} s")
st.info(f"**mm caveat:** {MM_NOTE}. The scale comes from the nominal size of the reference hardware "
        f"({across:g} mm across flats); the camera is not calibrated.", icon="📏")
if reg.gate == "WARN":
    st.warning("Registration passed with a warning: alignment is less certain, so check SHIFTED results by eye.")

d1, d2, d3, d4 = st.columns([1, 1, 1.25, 2.75])
stem = Path(image_path).stem
d1.download_button("Download report.json", json_text(doc), file_name=f"{stem}_report.json",
                   mime="application/json", width="stretch")
d2.download_button("Download report.csv", csv_text(csv_rows(doc)), file_name=f"{stem}_report.csv", mime="text/csv",
                   width="stretch")
# operator review queue (Phase 7c): the parts a person should check for this photo
policy = review_policy()
structural = set(res.ctx.parents) if res.ctx is not None else set()
to_review = select_items(doc, policy, structural)
if d3.button(f"Send {len(to_review)} part{'s' if len(to_review) != 1 else ''} to review", width="stretch",
             disabled=not to_review, type="primary" if to_review else "secondary",
             help="Adds this photo's flagged parts (UNCERTAIN, defects, mode disagreements, audit sample) to the "
                  "operator review queue. The pipeline result itself is stored unchanged."):
    r = enqueue(ReviewStore(policy["store_dir"]), res, policy, doc)
    d4.success(f"Queued {r['n_new']} new part(s) (run {r['run_id']}). Open **review queue** in the sidebar.")
elif to_review:
    why = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in
                    pd.Series([i["queue_reason"] for i in to_review]).value_counts().items())
    d4.caption(f"Review queue for this photo: {why}.")

if not res.ok:
    st.error("**REGISTRATION_FAILED**: the photo could not be aligned with the CAD model, so no part statuses are "
             "reported (a guess could hide a defect). Check that the photo shows the same face of the assembly, "
             "fully and in focus.")
    for m in reg.messages:
        st.write("-", m)
    st.image(S.to_rgb(result_overlay(res)), width="stretch")
    st.stop()

if sm["defects"] or sm["review"]:
    lines = [f"- :red[**{d}**]" for d in sm["defects"]] + [f"- :orange[{d}] (review)" for d in sm["review"]]
    st.markdown("\n".join(lines))

# ---------------------------------------------------------------- tabs

t_res, t_panel, t_parts, t_stages, t_json = st.tabs(
    ["Result", "CAD | Real | Result", "Parts", "Pipeline stages", "Report (JSON)"])

with t_res:
    st.image(S.to_rgb(result_overlay(res)), width="stretch",
             caption="Expected regions tinted by status; white outline = where the part was found (front-face parts).")

with t_panel:
    st.image(S.to_rgb(panel(res, height=620)), width="stretch")

with t_parts:
    rows = pd.DataFrame(csv_rows(doc))
    statuses = [s for s in STATUS_CSS if s in set(rows["status"])]
    f1, f2 = st.columns([3, 2])
    show = f1.multiselect("Show statuses", statuses, default=[s for s in statuses if s != "NOT_VISIBLE"])
    query = f2.text_input("Filter by name or stencil", "")
    view = rows[rows["status"].isin(show)]
    if query:
        view = view[view["name"].str.contains(query, case=False) | view["stencil"].astype(str).eq(query.strip())]
    cols = ["stencil", "name", "status", "reason", "emptiness", "cad_match", "score_dino", "score_ref",
            "shift_px", "shift_threshold_px", "shift_mm", "scale", "match_conf"]
    if res.mode == "with_reference":
        cols.insert(3, "status_cad_only")
    fmt = {**{k: "{:.3f}" for k in ("emptiness", "cad_match", "score_dino", "score_ref", "scale", "match_conf")},
           **{k: "{:.1f}" for k in ("shift_px", "shift_threshold_px")}, "shift_mm": "{:.2f}"}
    table = view[cols].apply(lambda c: pd.to_numeric(c, errors="coerce") if c.name in fmt else c)
    st.dataframe(style_status(table, ("status", "status_cad_only")).format(fmt, na_rep="–"), hide_index=True,
                 width="stretch", column_config={"reason": st.column_config.TextColumn(width="large")})
    st.caption("Signals: emptiness = S0 (high = looks like bare surface), cad_match = S1 edge match, "
               "score_dino = S2 appearance vs peers, score_ref = S4 change vs the reference photo.")

    st.subheader("Part zoom")
    visible = [r for r in res.results()]
    order = sorted(visible, key=lambda r: (r.status in ("OK", "PRESENT"), r.stencil))
    labels = {r.stencil: f"{r.stencil}  {S.short_name(r.name)}  ({r.status})" for r in order}
    pick = st.selectbox("Part", [r.stencil for r in order], format_func=labels.get)
    z1, z2 = st.columns([1, 1])
    img = S.part_zoom(res, pick)
    if img is not None:
        z1.image(S.to_rgb(img), width="stretch",
                 caption="coloured: expected region (status colour) · white: where it was found · grey: search window")
    rec = next(p for p in doc["parts"] if p["stencil"] == pick)
    z2.markdown(f"**{rec['name']}**  \nstatus: **{rec['status']}**  \n{rec['reason']}")
    if rec.get("location_reason"):
        z2.markdown(f"location: {rec['location_reason']}")
    z2.json({"signals": rec["signals"], "location": rec["location"]}, expanded=False)

    tiles = zoom_tiles(res)
    if tiles is not None:
        with st.expander("All parts that are not OK"):
            st.image(S.to_rgb(tiles), width="stretch")

with t_stages:
    st.caption("What each stage computed for this photo (the notebook walks through the same figures).")
    with st.expander("Registration: CAD outlines warped into the photo", expanded=True):
        a, b = st.columns([3, 2])
        a.image(S.to_rgb(S.registration_figure(res, 1400)), width="stretch")
        b.dataframe(S.registration_qa(res), hide_index=True, width="stretch")
        for m in reg.messages:
            b.caption(f"- {m}")
    with st.expander("Part regions (ROIs) and NOT_VISIBLE parts"):
        a, b = st.columns([3, 2])
        a.image(S.to_rgb(S.roi_figure(res, 1400)), width="stretch")
        b.dataframe(S.not_visible_table(res), hide_index=True, width="stretch")
    with st.expander("Presence (Phase 3): signals and decisions"):
        st.image(S.to_rgb(S.presence_figure(res, res.mode, 1400)), width="stretch")
        st.dataframe(S.presence_table(res, res.mode), hide_index=True, width="stretch")
    with st.expander("Location (Phase 4): shift arrows and search heatmaps"):
        st.image(S.to_rgb(S.shift_arrows_figure(res, max_width=1400)), width="stretch")
        if st.toggle("Compute search heatmaps (a few seconds)", key="heat"):
            h = S.heatmap_grid(res)
            if h is not None:
                st.image(S.to_rgb(h), width="stretch",
                         caption="match cost over the search window (blue = good); cross = expected, circle = found")
        st.dataframe(S.location_table(res), hide_index=True, width="stretch")

with t_json:
    st.json(doc, expanded=1)
