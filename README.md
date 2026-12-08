# VizExpert: CAD-vs-real part verification

Given a CAD render of an assembly, its per-pixel part-label mask, a JSON list of parts and a photo of the real assembly, the system decides for every part whether it is **present**, **missing**, **shifted**, **wrong size**, **anomalous** (occupied but not matching the CAD) or **not visible** from this view, and draws the result on the photo.

- **Problem Statement 1:** per-part presence / absence with overlays.
- **Problem Statement 2:** location and dimension checks for present parts, plus an architecture for production.

The detailed design notes and phase plan (`IMPLEMENTATION_PLAN.md`) are kept outside this repository.

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Environment, data loader, visibility rule | ✅ done |
| 1 | CAD → photo registration + QA gate; TestImage2 ground truth | ✅ done |
| 2 | Per-part regions in the photo; registration robustness | ✅ done |
| 3 | Presence / MISSING / ANOMALY (PS1) | ✅ done |
| 4 | Location & size (PS2) | ✅ done |
| 5 | Reports, overlays, CLI | ✅ done (awaiting review) |
| 6 | Evaluation (real + synthetic defects) | planned |
| 7 | Notebook, Streamlit demo, ARCHITECTURE.md | planned |

### Results so far

> **These are tuning-set results.** Every threshold was chosen by looking at these 5 provided photos, so the scores below show the method works on the data it was tuned on, not how well it generalises. Phase 6 freezes the thresholds and evaluates on synthetic defects generated afterwards, with leave-one-case-out validation and, if available, new real photos (thresholds frozen in `configs/frozen_v1.yaml` before evaluation; tuning-set, synthetic and new-photo results reported separately).

- **Visibility:** a part is checked only if its largest connected mask region is at least 2,000 px. Case 1 has 14 checkable parts and 18 not visible; case 2 has 8 checkable and 24 not visible.
- **Registration:** coarse silhouette search + ECC + orientation-aware edge-ICP (with restarts). All 5 photos pass the gate, with box/plate edge RMSE of 2.3 px in case 1 and 1.8 px in case 2. The four case-1 photos give the same homography to within 1.7 px.
- **Robustness:** perturbing the good photo (±200 px, ±5°, ±10 %, combinations) either recovers it (case 1: ≤ 3.8 px part error) or returns `REGISTRATION_FAILED`. One borderline case remains: case 2 shifted by 200 px passes with a 10.0 px error, right at the 10 px tolerance.
- **Part regions:** every checkable part in both good photos lies inside its padded region.
- **Presence (Phase 3, tuning set):** both good photos have no false alarms. The painted-over washer and nut in TestImage are MISSING, and the two empty bolt holes in case 2 are MISSING, not ANOMALY. The scribbled nut in TestImage3 is ANOMALY even without a reference photo, while its washer stays PRESENT; DINOv2 compares each part with the other parts of its kind in the same photo. With the reference photo, the edited TestImage2 stack is also ANOMALY.
- **Location & size (Phase 4, tuning set):** each present part's CAD outline is searched for in the photo, only inside its own padded region and with other parts' regions masked out. On the front face, the parts sit 13 px (median) off their CAD positions because they are closer to the camera than the registered box. A similarity transform fitted on the front-face washers and nuts only (never the box) brings the median residual down to 4.0 px on case 1 and 4.6 px on case 2. Every residual is below 0.3 × that part's SHIFTED threshold, and no part on any provided photo is SHIFTED or WRONG_SIZE. The scale is about 0.10 mm/px (case 1, assuming 16 mm nuts) and 0.12 mm/px (case 2, 13 mm bolt heads).
- **Runtime:** with fresh registration and DINOv2 on, an image takes 25–50 s, except case 1 TestImage at 72 s (its registration alone takes 39–47 s). DINOv2 takes 7 s to load, once. With a cached registration, every image takes 13–30 s.
- **TestImage2:** the edited stack is rotated about 70.5° about its own centre. The washer moves about 10 px and the nut 13 px, below the SHIFTED thresholds of 43 and 50 px, so the expected status is ANOMALY.

### Known limitations

- **Registration has a tested working range.** Perturbation tests shift the good photo by up to ±200 px, rotate it by up to ±5° and scale it by up to ±10 %. Most of these are recovered. One combination, +150 / −120 px with +4° and ×1.08, is not: the coarse search doesn't find that pose, so registration reports `REGISTRATION_FAILED` and no part statuses are produced. It fails safely and never gives wrong results silently.
- **Case 2 registration is uncertain by about 10 px.** The plate in case 2 is a raised plane with faint edges, so the alignment is only certain to about 8–10 px. Shifting the photo 200 px sideways passes the gate with a 10.0 px part error, exactly at the 10 px tolerance. Part regions are padded by at least 40 px, and Phase 4 corrects positions from the front-face hardware, so this doesn't affect part statuses.
- **Registration is frozen.** It will only be retuned if the Phase 3 or 4 results require it.
- **TestImage2's CAD-only ANOMALY comes from editing artefacts, not a physical defect.** Without a reference photo, the rotated washer and nut stack is flagged ANOMALY because its appearance differs from the other stacks in the photo (DINOv2 peer score 0.52–0.55, against 0.72 or more for normal parts). That difference comes from the resampling blur, the jagged paste edge and the dark halo left by the edit. A real nut that turned on its bolt would not show these, and CAD-only mode would correctly call it OK (see below). Both outcomes are accepted for TestImage2 in CAD-only mode, so this result shouldn't be read as the system detecting a rotated nut.
- **The peer comparison assumes most parts of a kind are correct.** S2 compares each part with the other parts of the same type and view in the same photo. A defect that affects all of them in the same way, such as every nut being the wrong type, is invisible to it. Such systematic defects are out of scope for this prototype; in the production architecture they are handled by a detector trained on CAD-rendered parts, which compares each part with what the part should look like rather than with its neighbours. S2 also needs at least two healthy peers; parts without them (side views, unique parts) are judged by the edge match alone.
- **S2's thresholds come from 5 photos.** The peer-appearance thresholds (ANOMALY ≤ 0.57, PRESENT ≥ 0.65) sit in a 0.24-wide gap observed on the provided photos: 0.479 for the scribbled nut against at least 0.716 for normal parts. They are re-validated in Phase 6 on held-out data, together with every other threshold.
- **Smallest shift that can be detected reliably:** about **6 px (0.6 mm) for washers** and **18 px (1.8 mm) for hex nuts**. These figures come from the largest residual shift of unchanged parts across the 4 case-1 photos; the variation from one photo to the next is about 1.0 px (washers) and 1.5 px (nuts) as a median, but up to 8 px for one nut. The chamfered nuts show a strong circular edge inside the hexagon, and the outline match sometimes locks onto it. The SHIFTED thresholds (31–50 px) sit above both floors. The 4 photos are one photo plus three local edits of it, so real photos taken separately will vary more.
- **WRONG_SIZE detects size errors of 15 % or more on nuts and bolt heads** (e.g. M8 vs M10, about 19 %) and 10 % or more on washers. The nut tolerance is wider because nuts on the good photo measure 0.925–1.0 of their CAD size, for the chamfer reason above. Smaller size errors are not detected.
- **Location is only checked on the front face.** Side-view parts (case 1 nuts 16, 27, 32; case 2 bolts 15, 19) keep their presence status and are reported as **PRESENT — location not checked** (`location_status` NOT_ASSESSED), never as OK. Their thin outlines are ambiguous, and their plane is neither the registered one nor the front face. A front-face part whose outline match is weak gets `location_status` UNCERTAIN, and its shift is marked unreliable.
- **The parallax correction assumes most front-face parts are in place**, like the peer comparison in S2. A part that really moved stands out from the fitted field. If most parts moved together, the move is absorbed into the field.
- **mm values are approximate**: they hold only on the front-face plane and depend on the assumed across-flats size (`scale.across_flats_mm` per case). On case 1 the scale varies by ±5 % between photos of the same scene (0.093–0.102 mm/px) because of the nut size bias above.
- **Some part positions were checked by eye.** For six parts, the automatic Phase 2 check that each part lies inside its region couldn't place the part reliably, so they were checked by eye and listed in `roi_manual_review` in `data/expected/*.yaml`. That list is used only by the tests and the Phase 2 report, never by the pipeline.

### Why CAD-only mode can't flag TestImage2

In `BG_00_TestImage2.png` the top-right washer + nut stack was cut out, **rotated 70.5° about its own centre** and pasted back. The parts did not move: their centres shift by only 10 and 13 px, far below the SHIFTED thresholds.

Comparing the photo with the CAD alone, this is indistinguishable from a correctly assembled part:

- **The washer is rotationally symmetric.** A rotated washer looks exactly like an unrotated one.
- **A hex nut repeats every 60°.** 70.5° is the same as 10.5°, and a nut can legitimately sit at any angle on its bolt, so the CAD says nothing about its rotation.
- **The CAD doesn't model the real nut's markings.** The embossed "PAYAL" text that betrays the rotation isn't in the CAD.

The only evidence of the edit is in the pixels: the resampling blockiness and the dark halo. Those are editing artefacts, not assembly defects. So without a reference photo, the pipeline may report this stack as OK or ANOMALY, and both are accepted.

When a **known-good reference photo** of the same assembly is supplied, the optional reference-change signal (S4) compares the two photos inside each part's region. It sees that the stack's appearance changed, and escalates the parts to ANOMALY, which is then required. S4 can only escalate PRESENT or UNCERTAIN → ANOMALY. It never decides MISSING or OK on its own and never changes a MISSING part, so the primary decision is always CAD vs photo.

## Setup

Requires Python 3.11. Everything runs on CPU.

```bash
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
```

The other requirement files are installed when their phase needs them:

| File | Contents | Needed from |
|---|---|---|
| `requirements.txt` | NumPy, OpenCV, scikit-image, pandas, PyYAML, matplotlib, pytest | Phase 0 |
| `requirements-dl.txt` | PyTorch + torchvision (CPU) for DINOv2 | Phase 3 |
| `requirements-app.txt` | Jupyter, Streamlit | Phase 7 |
| `requirements-optional.txt` | kornia (LoFTR), stretch goals | optional |

Install the CPU PyTorch wheels with:

```bash
python -m pip install -r requirements-dl.txt --index-url https://download.pytorch.org/whl/cpu
```

Then put the sample data in `data/AI_sample_CAD/`; see [data/README.md](data/README.md) for the layout.

## Usage

Run these from the repository root, using the virtual environment's Python.

### Command line

```bash
# One photo. --config gives the case settings (front-face parts, mm scale reference); any of
# --cad / --mask / --json / --reference that is left out is taken from it.
python run.py --config configs/case1.yaml     --cad data/AI_sample_CAD/FG_00.png --mask data/AI_sample_CAD/Mask_00_00.bmp     --json data/AI_sample_CAD/0000.json --real data/AI_sample_CAD/BG_00_TestImage.png     --reference data/AI_sample_CAD/BG_00.png --out outputs/run

# Every photo listed in a case config
python run.py --config configs/case1.yaml --batch --out outputs/run
python run.py --config configs/case2.yaml --batch --out outputs/run
```

For each photo it writes `outputs/run/<case>/<photo>/`:

- **`report.json`** holds the metadata, the configuration, the registration QA, the mm scale with its caveat, the parallax model, a summary verdict (`ALL_OK`, `DEFECTS_FOUND`, `REVIEW` or `REGISTRATION_FAILED`) and one record for every part in the JSON. It is validated against `vizexpert/report/schema.py` before it is written.
- **`report.csv`** has the same per-part records, one row per part. Its first line is a `#` comment with the mm caveat.
- **`overlay.png`** shows the photo with every part tinted by its final status, plus a legend.
- **`panel.png`** shows the CAD render, the photo and the result side by side.
- **`tiles.png`** has a close-up of every part that isn't OK.

`--batch` also writes a `batch_summary.csv`. Registration results are cached in `outputs/cache/registration`, keyed by a hash of CAD + mask + photo + settings; `--no-cache` turns this off. `--no-s2` skips DINOv2.

The exit code is 0 when every part is OK, 1 when a defect is found or a part needs review, and 2 when registration fails.

Each part gets three statuses:

- **`presence_status`** (Phase 3): PRESENT, MISSING, ANOMALY, UNCERTAIN or NOT_VISIBLE.
- **`location_status`** (Phase 4): OK, SHIFTED, WRONG_SIZE, UNCERTAIN (shift unreliable) or NOT_ASSESSED (a side-view part, whose location is not checked).
- **`status`**, the final verdict:
  - the presence status, unless it is PRESENT;
  - otherwise the location status;
  - **PRESENT** when the location was not assessed. Such a part is shown as "location not checked" and is never reported as OK.

### Evaluation scripts

```bash
# Phase 0: per-part visibility table (+ colour-coded preview)
python -m vizexpert.parts.spec --config configs/case1.yaml --preview outputs/phase0/case1_visibility.png
python -m vizexpert.parts.spec --config configs/case2.yaml --preview outputs/phase0/case2_visibility.png

# Phase 1: registration QA for all 5 photos, overlays, H consistency, TestImage2 measurement
python -m eval.phase1_registration          # writes outputs/phase1/

# Phase 2: per-part ROIs + containment check; registration perturbation test (~15 min)
python -m eval.phase2_rois                  # writes outputs/phase2/
python -m eval.registration_perturbation    # writes outputs/phase2/registration_perturbation.json

# Phase 3: presence decisions for all 5 photos, CAD-only and with the reference photo
python -m eval.phase3_presence              # writes outputs/phase3/ (overlays, table, margins, acceptance)

# Phase 4: location & size on top of Phase 3 (add --fresh-registration to time registration too)
python -m eval.phase4_location              # writes outputs/phase4/ (overlays, location_table.csv, summary.json)

# Tests (tests that need the sample data are skipped if it is missing)
python -m pytest -q              # default run, under 1 min: skips tests marked slow
python -m pytest -q --runslow    # everything, including DINOv2, full registration and the CLI (about 15-20 min on CPU)
```

Settings such as the visibility threshold, registration gate, SHIFTED factors, size tolerance and mm scale reference live in [configs/default.yaml](configs/default.yaml). The per-case files ([configs/case1.yaml](configs/case1.yaml), [configs/case2.yaml](configs/case2.yaml)) override them.

## Project structure

```
vizexpert/            core library (used by the CLI, notebook and app)
├── config.py         YAML loading with `extends`
├── io/loader.py      images, mask decoding (red channel), parts JSON (key resolution)
├── parts/spec.py     largest-component part regions, visibility rule
├── parts/roi.py      CAD parts projected into the photo, padded ROIs, symmetry class
├── geometry/         local part search (locate.py), parallax fit / px→mm / status (measure.py), per-photo pipeline
├── pipeline.py       end to end for one photo: registration (cached) → regions → presence → location
├── report/           report.json / report.csv writer and the report schema
├── registration/     coarse silhouette search, guided SIFT, ECC, edge-ICP, oriented-edge QA, gate
├── presence/         S0 emptiness + hole, S1 edge match, S2 DINOv2 peer appearance, S4 reference change, decisions
└── viz/              overlays and helpers (overlay.py), result overlay / panel / zoom tiles (result.py)
run.py                command-line interface
eval/                 evaluation scripts per phase
configs/              default + per-case settings
data/expected/        ground truth for the sample cases
tests/                pytest suite
```
