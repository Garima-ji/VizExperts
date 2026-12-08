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
| 2 | Per-part regions in the photo | next |
| 3 | Presence / MISSING / ANOMALY (PS1) | planned |
| 4 | Location & size (PS2) | planned |
| 5 | Reports, overlays, CLI | planned |
| 6 | Evaluation (real + synthetic defects) | planned |
| 7 | Notebook, Streamlit demo, ARCHITECTURE.md | planned |

### Results so far

- **Visibility:** a part is checked only if its largest connected mask region is at least 2,000 px. Case 1 has 14 checkable parts and 18 not visible; case 2 has 8 checkable and 24 not visible.
- **Registration:** coarse-to-fine ECC alignment on gradient images. All 5 photos pass the gate, with box/plate edge RMSE of 4.3–4.4 px in case 1 and 2.6 px in case 2. The four case-1 photos give the same homography to within 0.51 px.
- **TestImage2:** the edited stack is rotated 70.5° about its own centre. The washer moves 9.9 px and the nut 13.1 px, below the SHIFTED thresholds of 44 and 50 px, so the expected status is ANOMALY.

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
├── registration/     preprocessing, guided SIFT, homography + ECC, QA, gate
└── viz/overlay.py    outline overlays and image helpers
eval/                 evaluation scripts (Phase 1 report, TestImage2 ground truth)
configs/              default + per-case settings
data/expected/        ground truth for the sample cases
tests/                pytest suite
```
