# Architecture

VizExpert checks a photo of a real assembly against its CAD model, part by part. This document explains how the prototype is built and why, how it is evaluated, where it falls short, and how it would become a production inspection station.

- Usage: [README](README.md).
- Numbers: [docs/EVALUATION.md](docs/EVALUATION.md).
- Limitations in detail: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

**Contents**
1. [Inputs and outputs](#inputs-and-outputs)
2. [Pipeline](#pipeline)
3. [Module contracts](#module-contracts)
4. [Design decisions and why](#design-decisions-and-why)
5. [Operator review loop](#operator-review-loop)
6. [Deployment](#deployment)
7. [Evaluation summary (v1 → v3)](#evaluation-summary-v1--v3)
8. [Known limitations](#known-limitations)
9. [Production path](#production-path)
10. [Latency budget](#latency-budget)

## Inputs and outputs

| Input | What it is |
|---|---|
| CAD render | an image of the assembly from the expected viewpoint |
| part-label mask | per-pixel part ids (red channel = stencil value) |
| parts JSON | the name of every stencil value |
| photo | the real assembly, taken from roughly the CAD viewpoint |
| reference photo (optional) | a known-good assembly from the same camera, the "golden sample" |

The output is one record per part, in `report.json` / `report.csv`, plus an overlay, a CAD | photo | result panel and close-ups. Each record has three statuses:

- `presence_status`: PRESENT, MISSING, ANOMALY, UNCERTAIN or NOT_VISIBLE;
- `location_status`: OK, SHIFTED, WRONG_SIZE, UNCERTAIN or NOT_ASSESSED;
- the final `status`.

The photo also gets a verdict: ALL_OK, DEFECTS_FOUND, REVIEW or REGISTRATION_FAILED.

## Pipeline

```mermaid
flowchart TD
    subgraph inputs[Inputs]
        CAD[CAD render]
        MASK[part-label mask + parts JSON]
        PHOTO[photo]
        REF[golden-sample photo, optional]
    end

    MASK --> VIS["Visibility<br/>largest connected region per part<br/>small or hidden parts: NOT_VISIBLE"]
    CAD --> REG
    PHOTO --> EXIF[Load + EXIF orientation] --> REG
    REG["Registration CAD to photo<br/>rotation search 0/90/180/270 + ±45°<br/>coarse silhouette, ECC, oriented edge-ICP"] --> GATE{"QA gate<br/>edge RMSE + coverage"}
    GATE -- FAIL --> RF[REGISTRATION_FAILED<br/>no part statuses]
    GATE -- "PASS / WARN" --> UP["Upright analysis frame<br/>photo turned upright, H_up = G·H"]
    VIS --> ROI
    UP --> ROI["Part regions<br/>CAD parts warped into the photo<br/>padding max(40 px, 0.5 · part size)"]
    ROI --> PRES["Presence signals<br/>S0 emptiness + hole, S1 edge match,<br/>S2 DINOv2 peer appearance"]
    REF --> REFREG[Register golden sample] --> S4["S4 reference change<br/>can only escalate to ANOMALY"]
    ROI --> S4
    PRES --> DEC["Presence decision<br/>PRESENT, MISSING, ANOMALY, UNCERTAIN"]
    S4 --> DEC
    DEC --> LOC["Location + size<br/>per-part outline search in its own region,<br/>parallax fit on front-face hardware"]
    LOC --> STAT["Final status<br/>SHIFTED if shift > max(3·RMSE, 0.25·d_eq)<br/>WRONG_SIZE if scale off by more than 10–15 %"]
    STAT --> REP["Report<br/>report.json (schema-checked), report.csv,<br/>overlay, panel, close-ups"]
    REP --> Q[(Review queue)]
```

Everything is computed in both modes at once: CAD-only, and with the golden sample when one is given. The report uses the with-reference statuses and keeps the CAD-only status next to each one. The review queue uses the difference.

## Module contracts

One core library (`vizexpert/`) does all the work. The CLI (`run.py`), the notebook and the Streamlit app are thin callers of `Pipeline.run`, and of the figure functions in `viz/stages.py`.

```mermaid
flowchart LR
    cfg["config.load_config<br/>YAML + extends"] --> P
    io["io.loader.load_case<br/>→ CaseData"] --> P["pipeline.Pipeline.run<br/>(case, photo, reference)<br/>→ PipelineResult"]
    P --> spec["parts.spec.compute_part_specs<br/>→ VisibilityResult"]
    P --> rc["registration.cache.register_cached<br/>→ RegistrationResult, from_cache"]
    rc --> rot["registration.rotation.register_any_rotation"]
    rot --> reg["registration.register.register<br/>(frozen)"]
    P --> upv["rotation.upright_view<br/>→ photo_up, H_up"]
    P --> roi["parts.roi.project_parts<br/>→ list of PartROI"]
    P --> pres["presence.pipeline.presence<br/>→ cad_only, with_reference: PartDecision lists; ctx"]
    P --> geo["geometry.pipeline.locate_all + location<br/>→ PartLocation per part; LocationResult list, ParallaxModel, mm_per_px"]
    P --> W["report.writer.write_report<br/>→ report.json / .csv / figures"]
    P --> V["viz.result + viz.stages<br/>overlays, panels, stage figures"]
    W --> RQ["review.queue.enqueue<br/>→ runs + queue_items (read-only copy)"]
    RQ --> RS[("review.store.ReviewStore<br/>SQLite + JSONL")]
    RS --> EX["review.export.export_dataset<br/>→ labels.jsonl / csv, crops, manifest"]
    RS --> ST["review.stats.override_stats"]
```

| Module | Takes | Returns | Guarantees |
|---|---|---|---|
| `io.loader` | config `data` block | `CaseData`: CAD BGR, label image, parts | EXIF orientation applied; mask must be red-channel only (strict); JSON key resolved by fixed rules or an error |
| `parts.spec` | labels, parts, visibility settings | `VisibilityResult`: a `PartSpec` per part and a visible flag | a part is checked only if its largest region is ≥ max(2,000 px, 0.05 % of the assembly) |
| `registration` | CAD, labels, photo, settings | `RegistrationResult`: H, gate, edge RMSE, coverage, rotation info | gate PASS / WARN / FAIL; never returns a wrong H silently, it fails instead (perturbation-tested); cached by a hash of CAD + mask + photo + settings |
| `registration.rotation.upright_view` | photo, registration | photo turned upright, H in that frame | identity for upright photos (bit-identical H) |
| `parts.roi` | part specs, H, photo size | `PartROI` per part: warped mask, bbox, padded region, symmetry class | regions padded by max(40 px, 0.5 × part size), so parallax and registration error stay inside |
| `presence` | upright photo, H, ROIs, optional golden sample, DINOv2 | `PartDecision` per part and mode, with the signals and a plain-language reason | S4 can only escalate PRESENT / UNCERTAIN → ANOMALY; NOT_VISIBLE is never MISSING |
| `geometry` | photo context, ROIs, presence statuses | `LocationResult` per part, parallax model, mm per px | side-view parts get NOT_ASSESSED and final status PRESENT, never OK |
| `report` | `PipelineResult` | `report.json`, `report.csv`, figures | JSON validated against `report/schema.py`; app and CLI share the serialisers, so their files are identical apart from timestamps and timings |
| `review` | `PipelineResult` + report, review policy | queue items, reviews, exports, statistics | never modifies a pipeline result: reports stored verbatim, SQLite triggers block updates and deletes, reviews append-only |

## Design decisions and why

1. **Register to the CAD with edges, not keypoints.**
   - The CAD render and the photo look different, which defeats global SIFT. Registration instead uses:
     - a coarse silhouette search over rotation × scale;
     - ECC on gradient magnitude;
     - edge-ICP that matches orientation-binned edges.
   - Guided SIFT is kept as one of several candidates. The candidate with the best edge coverage wins.
2. **A QA gate that fails safely.**
   - Each candidate is scored by oriented edge RMSE and outline coverage on the box / plate.
   - PASS needs RMSE < 5 px and coverage ≥ 0.45; WARN needs RMSE ≤ 10 px and coverage ≥ 0.30. Anything else is REGISTRATION_FAILED.
   - A perturbation test (±200 px, ±5°, ±10 % scale, combinations) checks that the pipeline either recovers the pose or fails. It must never pass with a wrong pose. Inlier RMSE is reported for information only, because it measures the matches, not the alignment.
3. **Visibility from the mask, not the photo.** A part whose largest mask region is too small is NOT_VISIBLE from this viewpoint and is never reported MISSING. Of the 32 parts, case 1 checks 14 and case 2 checks 8.
4. **Padded regions and a front-face parallax fit.**
   - The front-face hardware sits closer to the camera than the registered box, about 13 px off in case 1.
   - Each part region is padded so the real part stays inside it.
   - Positions are corrected by a similarity fit on the washers and nuts only, never the box. That brings the median residual down to about 4 px.
5. **Independent, explainable presence signals instead of a trained detector.**
   - There is no labelled training data, so each signal answers one question:
     - S0: is the region bare surface?
     - hole rule: is there an empty bolt hole?
     - S1: do the CAD edges appear?
     - S2: does the part look like its peers? (DINOv2 features)
     - S4: did it change from the golden sample?
   - Every decision carries its reason in words, for example "occupied but does not match (S1 0.00, S2 0.17)".
6. **UNCERTAIN is a real status.** Between "matches" and "does not match" the pipeline says so and sends the part to a person, instead of guessing. S2 thresholds come from good parts only: the 0.5th and 2nd percentiles of 919 OK-part scores.
7. **Status precedence:** MISSING > SHIFTED / WRONG_SIZE (when the location is confident) > ANOMALY > UNCERTAIN. A moved part is reported as moved, not as an anomaly.
8. **SHIFTED threshold adapts to registration quality and part size:** max(3 × registration RMSE, 0.25 × the part's equivalent diameter). A poorly registered photo can't produce spurious shifts, and small parts aren't held to large-part tolerances.
9. **The golden sample is optional and can only escalate.**
   - The primary decision is always CAD vs photo. The reference photo can turn PRESENT / UNCERTAIN into ANOMALY, nothing else.
   - It is the recommended mode because it catches what peers can't (unique parts, side views). The cost is that any visible change is flagged.
10. **mm values are approximate and labelled as such.**
    - The scale comes from an assumed across-flats size of the front hex parts. It is valid only on the front-face plane.
    - Every report and CSV carries this caveat.
11. **Frozen versions, held-out seeds, lock files.**
    - Thresholds were tuned on the 5 provided photos, then frozen with a sha256 lock.
    - Every version is compared on a synthetic seed generated after freezing. Seed 2028 is unseen by v3.
    - v3 is final; any change means a new version (see the review loop).
12. **Rotated photos are analysed upright.**
    - The rotation search finds the camera roll. If two poses score within 15 % of each other, the photo fails rather than guessing.
    - The frozen detector then sees an upright photo, the frame it was built on. DINOv2 crops are not rotation-invariant.
13. **Reviews sit next to results, never instead of them.**
    - Pipeline reports are stored verbatim and protected by triggers. A review is an append-only row with its reviewer and `source` (human or simulated).
    - The app's statistics and export count human reviews unless simulated ones are explicitly included. Every exported label carries its source.
14. **CPU only, one library, thin front ends.**
    - The prototype runs on a laptop without CUDA.
    - Registration is cached, and DINOv2 is loaded once per process.

## Operator review loop

The review queue is where the prototype meets production. It turns operator decisions into a labelled dataset, which is the only route by which the detector may change.

```mermaid
flowchart LR
    PIPE["Frozen detector vN<br/>per-part statuses"] --> SEL{"Queue policy<br/>configs/review.yaml"}
    SEL -- "1 UNCERTAIN" --> Q[(Review queue)]
    SEL -- "2 defects" --> Q
    SEL -- "3 CAD-only vs reference disagree" --> Q
    SEL -- "4 audit sample of passed parts" --> Q
    Q --> R["Operator review<br/>confirm / override / resolve / unsure<br/>source = human"]
    R --> OV["Override-rate panel<br/>by status, reason, part type;<br/>audit escape rate"]
    R --> EXP["Labelled export<br/>labels.jsonl + crops + manifest<br/>source counted; human-only for training"]
    EXP --> TRAIN["Detector (re)training<br/>CAD-rendered parts + operator labels"]
    TRAIN --> VAL{"Re-validation<br/>fresh, never-used synthetic seed<br/>+ held-out real photos<br/>vs current frozen version"}
    VAL -- "better, no regressions" --> FREEZE["New frozen version vN+1<br/>settings + weights + lock file"]
    VAL -- "otherwise" --> KEEP[Keep vN]
    FREEZE --> PIPE
```

Rules that keep the loop honest:
- **The queue never changes a result.** Reviews are evidence about the detector; the detector's own output stays as produced.
- **Only human labels train.**
  - Simulated reviews (ground truth written by `eval/simulate_reviews.py`) exist to demonstrate the loop. They are stored with `source = simulated`, left out of the app's statistics and export by default, and counted separately in every export manifest. Training sets are exported with `--human-only`.
  - The demo in this repository has no human reviews yet, so it reports **no** measured override rate.
- **Re-validation on data the candidate has never seen.**
  - The candidate is evaluated on a new synthetic seed and on real photos held out from training. Operator-labelled photos used for training can't validate that same model.
  - Only a candidate that improves without regressing (false alarms on good parts, NOT_VISIBLE never MISSING, registration contract) is frozen.
- **The audit sample measures escapes, slowly.**
  - 10 % of passed parts are audited, deterministically per run and part.
  - At the demo's scale it is far too small to estimate a miss rate: it did not sample two known errors. A new station should start with a higher audit rate.
- **Starting over keeps history.** `python -m vizexpert.review.new_store` archives the store; nothing is deleted.

## Deployment

**Now.**
- Local CLI, notebook and Streamlit app on CPU, sharing one library and one registration cache.
- **Planned demo:** a hosted Hugging Face Space (CPU). It ships a precomputed registration cache and results for the sample presets, so they respond instantly; uploads run live. Not built yet.

**Production target.** A fixed inspection station.

```mermaid
flowchart LR
    subgraph station[Inspection station]
        CAM["Fixed camera<br/>controlled lighting"] --> EDGE["Edge PC + GPU<br/>registration check, detector,<br/>pose / size, report"]
        GOLD[("Golden-sample photo<br/>per product variant")] --> EDGE
        CADDB[("CAD renders, masks, parts<br/>per variant and viewpoint")] --> EDGE
    end
    EDGE -- "verdict + per-part status" --> MES[Line control / MES]
    EDGE -- "flagged parts + audit sample" --> RQ[("Review store")]
    RQ --> UI[Operator review UI]
    UI --> RQ
    RQ -- "human-labelled export" --> TR["Training + re-validation<br/>offline"]
    TR -- "new frozen version<br/>(settings, weights, lock)" --> REGY[("Model registry")]
    REGY -- "approved version" --> EDGE

    subgraph demo["Hosted demo, planned"]
        HF["Hugging Face Space, CPU<br/>Streamlit app"] --- CACHE[("Precomputed registration cache<br/>+ results for sample presets")]
    end
```

## Evaluation summary (v1 → v3)

The settings were frozen three times. All three versions are compared on the same 200 synthetic held-out samples (seed 2028), which v3 had never seen. Full table: [docs/EVALUATION.md](docs/EVALUATION.md).

| Seed 2028, 200 samples | v1 | v2 | v3 (final) |
|---|---|---|---|
| provided photos (tuning set): parts agreeing, CAD-only / with reference | 64/64, 42/42 | 64/64, 42/42 | 64/64, 42/42 |
| registration failures | 0 | 0 | 0 |
| removed parts flagged (CAD-only / with ref) | 32/32 / 22/22 | 32/32 / 22/22 | 32/32 / 22/22 |
| MISSING exact recall, CAD-only | 0.62 | 0.75 | 0.75 |
| SHIFTED exact recall, CAD-only / with ref | 31/47 / 1/36 | 37/47 / 36/36 | 37/47 / 36/36 |
| scribbles flagged, CAD-only / with ref | 1/21 / 1/7 | 3/21 / 3/7 | 3/21 / 3/7 |
| good parts with a hard false alarm, CAD-only (of 1,869) | 9 | 5 | 5 |
| good parts with a hard false alarm, with ref (of 1,313) | 24 | 19 | 19 |
| blur: images with a hard false alarm | 6/15 | 1/15 | 1/15 |
| S2 AUC (ANOMALY) | 0.903 | 0.937 | 0.937 |

**What changed.**
- **v1 → v2:**
  - status precedence (moved parts reported as SHIFTED, not ANOMALY);
  - S2 thresholds from good-part score percentiles;
  - S1 no longer decides ANOMALY;
  - a cleaner washer crop and a 1 px pre-blur;
  - a finer hex rotation sweep.
- **v2 → v3:** the finer hex sweep was reverted. It made nut 25 lock 22 px off its position on a provided photo. Everything else is unchanged.

**What the numbers say.**
- MISSING is solid in both modes.
- SHIFTED is solid with a golden sample: 36/36 at 0.95 precision. CAD-only reaches 0.79 recall at 0.93 precision.
- ANOMALY without a reference is weak: 3/21 flagged.
- WRONG_SIZE rests on 3 samples, so no rate is claimed.
- There are no new real photos, so there is no real-photo accuracy yet.

## Known limitations

Each limitation is detailed, with its production remedy, in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

- **ANOMALY without a golden sample is weak**, and impossible for parts with fewer than 2 peers (side views, unique parts). Defects shared by all peers are invisible to the peer comparison.
- **WRONG_SIZE is weak on hex heads.** The locator locks onto the round chamfer inside the hexagon. Only size errors ≥ 15 % (nuts) and ≥ 10 % (washers) are detectable.
- **Location is checked on the front face only.** Side-view parts are PRESENT with "location not checked".
- **mm values are approximate:** valid only on the front plane, and resting on an assumed across-flats size.
- **One viewpoint.** Parts hidden from the CAD viewpoint are NOT_VISIBLE, and out-of-plane camera tilt is not handled. In-plane rotation is.
- **Registration has a tested working range,** outside which it fails safely. Case 2 alignment is certain only to about 10 px.
- **With a golden sample, harmless changes are flagged too:** a nut turned half a revolution, or a sub-threshold move.
- **JPEG compression** still causes hard false alarms in 3/17 heavily compressed images.
- **Accuracy is synthetic.** The held-out samples are edits of two photos, and there are no independent real photos yet.
- **Review loop:** the demo has only simulated reviews, so there is no measured override rate. The 10 % audit cannot yet estimate a miss rate.

## Production path

Each step below addresses limitations measured in the prototype. They are ordered by how much they change.

1. **Golden-sample station.**
   - A fixed camera, fixed lighting and a fixed fixture.
   - One golden-sample photo per product variant, re-captured when the station changes.
   - Registration becomes a calibration done once per station, plus a fast per-photo check that the gate still passes. Most of the prototype's run time disappears, and the with-reference mode becomes the default.
   - PNG or high-quality JPEG capture removes the compression false alarms.
2. **CAD-trained part detector.**
   - Render every part from the CAD under randomised pose, lighting, material, blur and compression. Train a per-part-class detector / verifier that compares each part with what it should look like, not with its neighbours.
   - This fixes ANOMALY for parts without peers, systematic defects shared by all peers, and wrong part types.
   - The prototype's signals stay as explainable cross-checks, and its frozen version becomes the baseline every new model must beat.
3. **6-DoF pose and multi-view for hidden parts and true dimensions.**
   - Fit each part's 3D pose, or its keypoints, against the CAD model, instead of matching a 2D outline.
   - That gives true positions and sizes in mm on every plane, not only the front face. It also fixes the hex-chamfer size bias.
   - A second calibrated camera, or a turntable, covers parts that are NOT_VISIBLE from one viewpoint.
4. **Out-of-plane viewpoint via the 3D CAD.**
   - Today the CAD render fixes the viewpoint, and only in-plane rotation is handled.
   - With the 3D CAD, render the expected view for the estimated camera pose, and the matching mask, at run time. Tilted or different viewpoints then get their own expected image instead of failing registration.
5. **Operator feedback → retraining loop.**
   - The review queue built here becomes the station's feedback channel: flagged parts, an audit sample and operator decisions, exported as human-labelled data.
   - Retraining, plus re-validation on a fresh seed and held-out real photos, produces a new frozen version only when it improves without regressions ([above](#operator-review-loop)).
   - Raise the audit rate while the station is new, so the escape rate becomes measurable.
6. **Unexpected-object detection.**
   - The prototype ignores everything outside the expected parts.
   - Production should flag foreign objects: tools, loose screws, debris. Use the difference to the golden sample outside part regions, and an open-set detector for objects not in the CAD.
7. **Operations.**
   - A model registry (settings + weights + lock files).
   - The verdict and per-part status go to the line control / MES.
   - Per-version monitoring of override and escape rates, with an alert when the override rate drifts.

## Latency budget

**Measured in the prototype.** CPU laptop, 4032 × 3024 photos.

| Stage | Time per photo |
|---|---|
| registration, fresh (rotation search adds 1–15 s) | most of the 25–50 s total; 39–47 s alone on case 1 TestImage |
| DINOv2 load (once per process) | 7 s |
| everything with a cached registration (presence with DINOv2 on CPU, location, report) | 13–30 s |
| end to end, fresh registration | 25–50 s (case 1 TestImage: 72 s) |

**Target for a production station.**

> These figures are design targets for an edge PC with a mid-range GPU. **They have not been measured.**

| Stage | Budget | How |
|---|---|---|
| capture + transfer | 100 ms | fixed camera, wired |
| registration check | 100 ms | calibrated H per station; gate check on downscaled edges, full search only if the gate fails |
| part detector / verifier, all parts batched | 300 ms | GPU, crops from the calibrated regions |
| pose / size per front-face part | 200 ms | keypoints from the detector + PnP against the CAD |
| decision, report, overlay | 100 ms | as now, without figure rendering on the critical path |
| margin | 200 ms | |
| **total** | **≈ 1 s per view** | review queue and export are off the critical path |

Whether this budget holds has to be measured on the station hardware, against the line's cycle time, before the design is fixed.
