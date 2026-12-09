# VizExpert: CAD-vs-real part verification

Given a CAD render of an assembly, its per-pixel part-label mask, a JSON list of parts and a photo of the real assembly, the system decides for every part whether it is **present**, **missing**, **shifted**, **wrong size**, **anomalous** (occupied but not matching the CAD) or **not visible** from this view, and draws the result on the photo.

- **Problem Statement 1:** per-part presence / absence with overlays.
- **Problem Statement 2:** location and dimension checks for present parts, plus an architecture for production ([ARCHITECTURE.md](ARCHITECTURE.md)).

**Status.** The detector is final and frozen (`configs/frozen_v3.yaml`). The CLI, notebook, Streamlit app and operator review queue are built. Build history and phase status: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#build-history).

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | pipeline and module diagrams, design decisions and why, deployment, the review → retraining loop, the production path, latency budget |
| [docs/EVALUATION.md](docs/EVALUATION.md) | tuning-set results, the frozen v1 → v3 evaluation on held-out synthetic defects, operating modes, the review-loop demo |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | what the prototype cannot do, each with its production remedy; why CAD-only mode can't flag TestImage2 |
| [docs/ROTATION.md](docs/ROTATION.md) | photos taken with the camera rotated: EXIF, rotation search, analysis frame, test results |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | setup details, tests, per-phase scripts, configuration, rules for changing the detector, project structure |
| [data/README.md](data/README.md) | sample data layout |

## Results at a glance

The 5 provided photos are the **tuning set**: every threshold was chosen on them, so agreeing with them (64/64 parts CAD-only, 42/42 with reference) is not evidence of accuracy. Accuracy comes from **200 synthetic held-out samples** (seed 2028) generated after the detector was frozen. Frozen v3 on those samples:

| | with reference (case 1) | CAD-only (both cases) |
|---|---|---|
| removed parts flagged | 22/22 | 32/32 |
| moved parts reported SHIFTED | 36/36 | 37/47 (precision 0.93) |
| scribbled parts flagged | 3/7 | 3/21 |
| good parts flagged: hard defect / review | 19 / 25 of 1,313 | 5 / 30 of 1,869 |

- ANOMALY without a reference photo is weak, and WRONG_SIZE rests on only 3 held-out samples, so no rate is claimed for it.
- No new real photos have been provided, so there is no real-photo accuracy yet.
- Every metric and the v1 → v2 → v3 comparison: [docs/EVALUATION.md](docs/EVALUATION.md). Limitations: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

**Recommended mode: with a golden-sample reference photo**, one photo of a known-good assembly from the same fixed camera. It classifies moved parts correctly and catches appearance defects that CAD-only mode can't, at the cost of flagging any visible change, harmless ones included. **CAD-only** is the fallback when no golden sample exists. See [docs/EVALUATION.md](docs/EVALUATION.md#operating-modes-with-a-golden-sample-reference-photo-or-cad-only).

## Setup

Requires Python 3.11. Everything runs on CPU.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt     # Windows; macOS / Linux: .venv/bin/python
python -m pip install -r requirements-dl.txt --index-url https://download.pytorch.org/whl/cpu   # DINOv2 (CPU)
python -m pip install -r requirements-app.txt                  # notebook + app
```

Put the sample data in `data/AI_sample_CAD/` ([data/README.md](data/README.md)). The requirement files in detail: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#setup).

## Usage

Run these from the repository root, using the virtual environment's Python.

### Streamlit app (main demo)

```bash
python -m streamlit run app.py
```

In the sidebar:
- Pick case 1 or case 2. Each preset supplies the CAD render, part-label mask and parts list.
- Upload a photo, or pick a sample.
- Optionally give a golden-sample reference photo.
- Choose the mode: **with reference (recommended)** or CAD-only.

The main area shows:
- a registration QA badge, the verdict and the mm caveat;
- the result overlay and the CAD | Real | Result panel;
- a per-part table you can filter by status or name, with a zoom on any part;
- every pipeline stage's figures;
- download buttons for `report.json` and `report.csv`.

The downloads are byte-for-byte what the CLI writes for the same input, apart from timestamps and timings.

Registration results are cached in `outputs/cache/registration`, shared with the CLI, and DINOv2 is loaded once per server. Uploads are saved to `outputs/app_uploads/`.

Detector thresholds are deliberately not adjustable in the app: they are the frozen v3 settings, the only ones the reported accuracy holds for. The across-flats size only changes mm values.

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

### Notebook walkthrough

`notebooks/pipeline_walkthrough.ipynb` runs the pipeline once, then has one section per stage, each showing that stage's intermediate results:
1. data and visibility;
2. preprocessing;
3. registration QA and warped outlines;
4. part regions and NOT_VISIBLE parts;
5. presence signals and decisions;
6. location search heatmaps and shift arrows;
7. final overlay, panel and report table;
8. the evaluation summary.

It runs clean from a fresh kernel on case 1 TestImage (with reference). For case 2, set `PRESET = "case2"` in the first code cell. All figures come from `vizexpert/viz/stages.py`, which the app uses too.

```bash
python -m jupyter lab notebooks/pipeline_walkthrough.ipynb
```

### Operator review queue

Parts that need a person go into a review queue. **Reviews never change pipeline results.**

- **Sending parts.** In the app, press "Send N parts to review". From the CLI, add `--enqueue` to `run.py`. Re-sending the same run adds nothing, because the run id is a hash of the report.
- **Which parts are sent** (`configs/review.yaml`), by priority:
  1. UNCERTAIN parts;
  2. defects (MISSING / ANOMALY / SHIFTED / WRONG_SIZE);
  3. parts where CAD-only and with-reference disagree;
  4. a deterministic 10 % audit of parts called OK.
- **Reviewing.** Open the app's "review queue" page. Each card shows annotated, raw and CAD crops and the pipeline's reason. The reviewer picks a label (OK, MISSING, ANOMALY, SHIFTED, WRONG_SIZE or UNSURE) with an optional note. Decisions are confirm, override, resolve (the pipeline said UNCERTAIN) or unsure.
- **Storage.** `outputs/reviews/reviews.db` (SQLite) plus an append-only `reviews.jsonl`. SQLite triggers stop runs and queue items from ever being changed and make reviews append-only; a re-review is a new row, and the latest counts. Each review is marked `human` (made in the app) or `simulated` (written by a script).
- **Override-rate panel.** Override rate by pipeline status, queue reason and part type, a confusion matrix, and the escape rate on audited parts. It counts **human reviews only** by default. A sidebar toggle, "Include simulated (ground-truth demo) reviews", adds the simulated ones and shows a warning that they are not a measured override rate.
- **Export.** The page's Export tab, or `python -m vizexpert.review.export --out DIR [--human-only] [--with-images]`. It writes `labels.jsonl`, `labels.csv`, raw and CAD crops, and `manifest.json`: one sample per reviewed part (latest review, UNSURE excluded). Every record has its `source`, and the manifest counts human and simulated labels.
- **Start clean.** `python -m vizexpert.review.new_store` archives the current store to `outputs/reviews/archive/<time>/` (nothing is deleted) and creates an empty one.

**The review loop is demonstrated with simulated reviews, not measured.** `python eval/simulate_reviews.py` fills the queue from the 5 provided photos and 8 held-out synthetic samples, and answers the synthetic samples' parts from their known ground truth (`source = simulated`). The real photos' parts are left for a person. No operator has reviewed anything yet, so there is no measured override rate. The 10 % audit is also far too small to estimate a miss rate: in the demo it did not sample two known pipeline errors, so they never reached the queue. See [docs/EVALUATION.md](docs/EVALUATION.md#review-loop-demonstrated-with-simulated-reviews).

## Project structure

```
vizexpert/            core library: registration, parts, presence, geometry, report, review, viz, pipeline.py
run.py                command-line interface
app.py, pages/        Streamlit app and review-queue page
notebooks/            pipeline walkthrough
eval/                 per-phase scripts, frozen evaluation, review demo
configs/              default + per-case settings, frozen detector versions, review policy
data/expected/        ground truth for the sample cases
tests/                pytest suite
docs/                 evaluation, limitations, rotation, development
ARCHITECTURE.md       design and production path
```

Module by module: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#project-structure).
