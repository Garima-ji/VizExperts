# VizExpert: CAD-vs-real part verification

Given a CAD render of an assembly, its per-pixel part-label mask, a JSON list of parts and a photo of the real assembly, the system decides for every part whether it is **present**, **missing**, **shifted**, **wrong size**, **anomalous** (occupied but not matching the CAD) or **not visible** from this view, and draws the result on the photo.

- **Problem Statement 1:** per-part presence / absence with overlays.
- **Problem Statement 2:** location and dimension checks for present parts, plus an architecture for production.

The full design, decisions and phase plan are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Environment, data loader, visibility rule | ✅ done |
| 1 | CAD → photo registration + QA gate; TestImage2 ground truth | ✅ done |
| 2 | Per-part regions in the photo; registration robustness | ✅ done (awaiting review) |
| 3 | Presence / MISSING / ANOMALY (PS1) | planned |
| 4 | Location & size (PS2) | planned |
| 5 | Reports, overlays, CLI | planned |
| 6 | Evaluation (real + synthetic defects) | planned |
| 7 | Notebook, Streamlit demo, ARCHITECTURE.md | planned |

### Results so far

- **Visibility:** a part is checked only if its largest connected mask region is at least 2,000 px. Case 1 has 14 checkable parts and 18 not visible; case 2 has 8 checkable and 24 not visible.
- **Registration:** coarse silhouette search + ECC + orientation-aware edge-ICP (with restarts). All 5 photos pass the gate, with box/plate edge RMSE of 2.3 px in case 1 and 1.8 px in case 2. The four case-1 photos give the same homography to within 1.7 px.
- **Robustness:** perturbing the good photo (±200 px, ±5°, ±10 %, combinations) either recovers it (case 1: ≤ 3.8 px part error) or returns `REGISTRATION_FAILED`. One borderline case remains: case 2 shifted by 200 px passes with a 10.0 px error, right at the 10 px tolerance.
- **Part regions:** every checkable part in both good photos lies inside its padded region.
- **TestImage2:** the edited stack is rotated about 70.5° about its own centre. The washer moves about 10 px and the nut 13 px, below the SHIFTED thresholds of 43 and 50 px, so the expected status is ANOMALY.

### Why CAD-only mode can't flag TestImage2

In `BG_00_TestImage2.png` the top-right washer + nut stack was cut out, **rotated 70.5° about its own centre** and pasted back. The parts did not move: their centres shift by only 10 and 13 px, far below the SHIFTED thresholds.

Comparing the photo with the CAD alone, this is indistinguishable from a correctly assembled part:

- **The washer is rotationally symmetric.** A rotated washer looks exactly like an unrotated one.
- **A hex nut repeats every 60°.** 70.5° is the same as 10.5°, and a nut can legitimately sit at any angle on its bolt, so the CAD says nothing about its rotation.
- **The CAD doesn't model the real nut's markings.** The embossed "PAYAL" text that betrays the rotation isn't in the CAD.

The only evidence of the edit is in the pixels: the resampling blockiness and the dark halo. Those are editing artefacts, not assembly defects. So without a reference photo, the pipeline may report this stack as OK or ANOMALY, and both are accepted.

When a **known-good reference photo** of the same assembly is supplied, the optional reference-change signal (S4) compares the two photos inside each part's region. It sees that the stack's appearance changed, and escalates the parts to ANOMALY, which is then required. S4 can only escalate PRESENT → ANOMALY. It never decides MISSING or OK on its own, so the primary decision is always CAD vs photo.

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

```bash
# Phase 0: per-part visibility table (+ colour-coded preview)
python -m vizexpert.parts.spec --config configs/case1.yaml --preview outputs/phase0/case1_visibility.png
python -m vizexpert.parts.spec --config configs/case2.yaml --preview outputs/phase0/case2_visibility.png

# Phase 1: registration QA for all 5 photos, overlays, H consistency, TestImage2 measurement
python -m eval.phase1_registration          # writes outputs/phase1/

# Phase 2: per-part ROIs + containment check; registration perturbation test (~15 min)
python -m eval.phase2_rois                  # writes outputs/phase2/
python -m eval.registration_perturbation    # writes outputs/phase2/registration_perturbation.json

# Tests (tests that need the sample data are skipped if it is missing)
python -m pytest -q
```

Settings such as the visibility threshold, registration gate, SHIFTED factors, size tolerance and mm scale reference live in [configs/default.yaml](configs/default.yaml). The per-case files ([configs/case1.yaml](configs/case1.yaml), [configs/case2.yaml](configs/case2.yaml)) override them.

## Project structure

```
vizexpert/            core library (used by the CLI, notebook and app)
├── config.py         YAML loading with `extends`
├── io/loader.py      images, mask decoding (red channel), parts JSON (key resolution)
├── parts/spec.py     largest-component part regions, visibility rule
├── parts/roi.py      CAD parts projected into the photo, padded ROIs, symmetry class
├── geometry/search.py local part search (oriented edge template)
├── registration/     coarse silhouette search, guided SIFT, ECC, edge-ICP, oriented-edge QA, gate
└── viz/overlay.py    outline overlays and image helpers
eval/                 evaluation scripts (Phase 1 report, TestImage2 ground truth)
configs/              default + per-case settings
data/expected/        ground truth for the sample cases
tests/                pytest suite
```
