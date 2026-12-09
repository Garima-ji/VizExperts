# Development

How the project was built, how to run its checks, and the rules for changing it. For what the system does and how to use it, see the [README](../README.md); for the design, [ARCHITECTURE.md](../ARCHITECTURE.md).

## Rules for changing the detector

- **The detector is frozen at v3** (`configs/frozen_v3.yaml` + `.lock.json`). No threshold or rule changes go into v3. A change means a new frozen version, which is evaluated on a seed it has never seen before it is used (see the review loop in [ARCHITECTURE.md](../ARCHITECTURE.md#operator-review-loop)).
- **Never tune on the 5 provided photos.** They are the tuning set the prototype was built on; results on them are reported separately and never as accuracy.
- **Registration is frozen** apart from the in-plane rotation search ([ROTATION.md](ROTATION.md)), which wraps it and leaves upright photos bit-identical.
- **Seeds:** 2026 development, 2027 held-out v1 vs v2, 2028 held-out v1/v2/v3. A new version needs a new, unused seed.
- **Reviews never change pipeline results.** The review store keeps every run's report verbatim; triggers block updates and deletes.

## Build history

| Phase | Scope | State |
|---|---|---|
| 0 | Environment, data loader, visibility rule | done |
| 1 | CAD → photo registration + QA gate; TestImage2 ground truth | done |
| 2 | Per-part regions in the photo; registration robustness | done |
| 3 | Presence / MISSING / ANOMALY (PS1) | done |
| 4 | Location & size (PS2) | done |
| 5 | Reports, overlays, CLI | done |
| 6 | Evaluation (real + synthetic defects); final detector = frozen v3; in-plane rotation support (registration) | done |
| 7a | Notebook walkthrough | done |
| 7b | Streamlit app (overlay labels outside the parts, with leader lines) | done |
| 7c | Operator review queue: review cards, SQLite/JSONL store, labelled-dataset export, override-rate panel (human vs simulated) | done |
| 7d | ARCHITECTURE.md; README split into README + docs/ | done, awaiting review |
| later | Hosted demo (Hugging Face Spaces, CPU) with a precomputed registration cache and results for the sample presets | planned |

The detailed design notes and phase plan (`IMPLEMENTATION_PLAN.md`) are kept outside this repository.

## Setup

Requires Python 3.11. Everything runs on CPU.

```bash
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
```

The other requirement files add optional parts:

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

Then put the sample data in `data/AI_sample_CAD/`; see [data/README.md](../data/README.md) for the layout.

## Tests

```bash
# Tests (tests that need the sample data are skipped if it is missing)
python -m pytest -q              # default run, under 1 min: skips tests marked slow
python -m pytest -q --runslow    # everything, including DINOv2, full registration, the CLI, rotated photos and the app (about 30 min on CPU)
python -m pytest -v --runslow tests/test_rotation.py   # rotated photos only (about 7 min)
```

| File | What it checks |
|---|---|
| `test_loader.py` | Phase 0: mask decoding, JSON key resolution, visibility rule |
| `test_registration.py` | Phase 1: registration components, gate, results on the sample data |
| `test_roi.py` | Phase 2: ROI projection, padding rule, symmetry classes, containment on the sample data |
| `test_presence.py` | Phase 3: presence signals, decision rules, sample-data acceptance |
| `test_geometry.py` | Phase 4: local search, parallax fit, px → mm, status rules, sample-data checks |
| `test_report.py` | Phase 5: report schema, registration cache, CLI end to end |
| `test_eval.py` | Phase 6: frozen settings and lock files, synthetic generator, metric helpers |
| `test_rotation.py` | EXIF orientation, rotation search, rotated photos (slow; one documented xfail) |
| `test_review.py` | review queue: selection, decisions, immutability, human vs simulated, export, archiving |
| `test_app.py` | the app on both presets and modes; app and CLI share the report serialisers (slow) |

Sample-data tests on the 5 provided photos check the tuning set: they guard against regressions, they are not accuracy.

## Per-phase scripts

These reproduce the numbers in [EVALUATION.md](EVALUATION.md) section 1 and the Phase 2 robustness results.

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
```

The frozen evaluation (Phase 6) commands are in [EVALUATION.md](EVALUATION.md#reproducing).

## Configuration

Settings such as the visibility threshold, registration gate, SHIFTED factors, size tolerance and mm scale reference live in [configs/default.yaml](../configs/default.yaml). The per-case files ([configs/case1.yaml](../configs/case1.yaml), [configs/case2.yaml](../configs/case2.yaml)) override them. The frozen detector settings are `configs/frozen_v<N>.yaml`. Review-queue policy (which parts are queued, labels, crop size) is `configs/review.yaml`; it decides what a person looks at, never a part's status.

## Review store maintenance

```bash
python -m vizexpert.review.new_store --reason "clean demo"   # archive the store, start an empty one
python eval/simulate_reviews.py                              # demo queue + simulated reviews (synthetic samples)
python eval/simulate_reviews.py --simulate none              # demo queue only: everything left for a person
python -m vizexpert.review.export --out DIR --human-only     # labelled dataset, human reviews only
```

`new_store` moves `reviews.db`, `reviews.jsonl` and `crops/` to `outputs/reviews/archive/<UTC time>/` with an `ARCHIVED.json` (when, why, what it held). Nothing is deleted, matching the store's append-only design; an archive is still a readable store. The store refuses to open a schema-v1 database (from before reviews were marked human or simulated) rather than guess its reviews' source.

## Adding new real photos

Put them in `data/new_photos/<case>/`, optionally with an `expected.yaml` (same format as `data/expected/<case>.yaml`), and run `python -m eval.evaluate new --version v3`. They are reported as their own group, never mixed with the tuning set or the synthetic samples.

## Project structure

```
```
vizexpert/            core library (used by the CLI, notebook and app)
├── config.py         YAML loading with `extends`
├── io/loader.py      images, mask decoding (red channel), parts JSON (key resolution)
├── parts/spec.py     largest-component part regions, visibility rule
├── parts/roi.py      CAD parts projected into the photo, padded ROIs, symmetry class
├── geometry/         local part search (locate.py), parallax fit / px→mm / status (measure.py), per-photo pipeline
├── pipeline.py       end to end for one photo: registration (cached) → regions → presence → location
├── report/           report.json / report.csv writer and the report schema
├── registration/     coarse silhouette search, guided SIFT, ECC, edge-ICP, oriented-edge QA, gate,
│                     in-plane rotation search (rotation.py)
├── presence/         S0 emptiness + hole, S1 edge match, S2 DINOv2 peer appearance, S4 reference change, decisions
├── review/           operator review queue: store (SQLite + JSONL), queue selection, stats, export, new_store
└── viz/              overlays and label placement (overlay.py), result overlay / panel / zoom tiles (result.py),
                      per-stage figures and tables shared by the notebook and app (stages.py)
run.py                command-line interface (--enqueue sends flagged parts to the review queue)
app.py                Streamlit app (thin wrapper over vizexpert.pipeline + vizexpert.viz)
pages/review_queue.py Streamlit page: review cards, override-rate panel, export, storage
notebooks/            pipeline_walkthrough.ipynb
eval/                 evaluation scripts per phase, frozen evaluation, simulate_reviews.py (review demo)
configs/              default + per-case settings, frozen_v1..v3 (+ lock files), review.yaml
docs/                 EVALUATION, LIMITATIONS, ROTATION, DEVELOPMENT
ARCHITECTURE.md       design, module contracts, deployment, production path
data/expected/        ground truth for the sample cases
tests/                pytest suite
```
```
