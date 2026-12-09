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
| 5 | Reports, overlays, CLI | ✅ done |
| 6 | Evaluation (real + synthetic defects); final detector = frozen v3; in-plane rotation support (registration) | ✅ done |
| 7 | 7a notebook walkthrough, 7b Streamlit app (overlay labels outside the parts, with leader lines) | ✅ 7a + 7b done, awaiting review |
| 7 | 7c operator review queue (review cards, SQLite/JSONL store, labelled-dataset export, override-rate panel) | ✅ done, awaiting review |
| 7 | 7d ARCHITECTURE.md, README restructure into docs/ | planned |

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

### Phase 6: evaluation (frozen settings)

**Protocol.** Settings are frozen in `configs/frozen_v<N>.yaml`. Each comes with a lock file (sha256, time, git commit); evaluation refuses to run on a modified file. Results are always split into three groups: the provided photos (tuning set), synthetic held-out samples, and new real photos.

The synthetic samples are generated after freezing from the two known-good photos, deterministically from (seed, index), half case 1 and half case 2. Defects:
- removing a stack, with a patch of nearby bare plate shading-matched over the hole;
- moving a whole stack below or above its SHIFTED threshold;
- scaling a whole stack, hex body included, by 0.8–1.2;
- scribbles.

Non-defect variants:
- a hex face turned 180° (no resampling);
- lighting changes;
- blur;
- JPEG compression.

Seeds:
- **2026:** development set; v2's S2 thresholds were set on it, from OK-part scores only.
- **2027:** held-out v1-vs-v2 comparison (`outputs/eval/compare_seed2027.md`).
- **2028:** held-out comparison of all three versions; v3 is evaluated for the first time here.

**Versions.** **v3 is the final detector version.** No further threshold or rule changes.

v1 → v2:
1. **Status precedence:** MISSING > SHIFTED / WRONG_SIZE (when the location is confident) > ANOMALY > UNCERTAIN.
2. **S2 thresholds:** 0.626 / 0.735, the 0.5th and 2nd percentiles of 919 OK-part scores, blur, JPEG, lighting and rotation variants included.
3. **S1** no longer decides ANOMALY; it is kept for the hole rule.
4. **Part 6:**
   - The washer's appearance crop now excludes the whole nut, not only its top face, so the nut's side faces seen in perspective are gone from it.
   - A 1 px pre-blur is applied before S0, S2 and S4.
5. **Hex parts** get a 3° rotation sweep over the full 60° period.

v2 → v3: change 5 reverted, nothing else. On the provided photos, the finer sweep had let nut 25 lock 22 px off its position; `test_case1_location` fails under v2 and passes under v3.

**Held-out results (seed 2028, the same 200 samples for every version).** "Hard" = a defect status on a good part. "Review" = UNCERTAIN, which sends the part to a person.

| | v1 | v2 | v3 |
|---|---|---|---|
| **1. Provided images (tuning set)** | | | |
| parts agreeing, CAD-only | 64/64 | 64/64 | 64/64 |
| parts agreeing, with reference | 42/42 | 42/42 | 42/42 |
| **2. Synthetic held-out (seed 2028)** | | | |
| samples / registration failed | 200 / 0 | 200 / 0 | 200 / 0 |
| MISSING recall, exact / any defect (CAD-only) | 20/32 (0.62) / 32/32 (1.00) | 24/32 (0.75) / 32/32 (1.00) | 24/32 (0.75) / 32/32 (1.00) |
| MISSING precision (CAD-only) | 20/21 (0.95) | 24/26 (0.92) | 24/26 (0.92) |
| ANOMALY recall, exact / any defect (CAD-only) | 0/21 (0.00) / 1/21 (0.05) | 1/21 (0.05) / 3/21 (0.14) | 1/21 (0.05) / 3/21 (0.14) |
| ANOMALY precision (CAD-only) | 0/19 (0.00) | 1/10 (0.10) | 1/10 (0.10) |
| SHIFTED recall, exact / any defect (CAD-only) | 31/47 (0.66) / 38/47 (0.81) | 37/47 (0.79) / 39/47 (0.83) | 37/47 (0.79) / 39/47 (0.83) |
| SHIFTED precision (CAD-only) | 31/32 (0.97) | 37/40 (0.93) | 37/40 (0.93) |
| WRONG_SIZE recall, exact / any defect (CAD-only) | 0/3 (0.00) / 1/3 (0.33) | 0/3 (0.00) / 1/3 (0.33) | 0/3 (0.00) / 1/3 (0.33) |
| WRONG_SIZE precision (CAD-only) | 0/1 (0.00) | 0/1 (0.00) | 0/1 (0.00) |
| good parts flagged: hard defect / review (CAD-only) | 9 / 14 of 1869 | 5 / 32 of 1869 | 5 / 30 of 1869 |
| MISSING recall, exact / any defect (with ref (case 1)) | 10/22 (0.45) / 22/22 (1.00) | 14/22 (0.64) / 22/22 (1.00) | 14/22 (0.64) / 22/22 (1.00) |
| MISSING precision (with ref (case 1)) | 10/10 (1.00) | 14/14 (1.00) | 14/14 (1.00) |
| ANOMALY recall, exact / any defect (with ref (case 1)) | 0/7 (0.00) / 1/7 (0.14) | 1/7 (0.14) / 3/7 (0.43) | 1/7 (0.14) / 3/7 (0.43) |
| ANOMALY precision (with ref (case 1)) | 0/71 (0.00) | 1/26 (0.04) | 1/26 (0.04) |
| SHIFTED recall, exact / any defect (with ref (case 1)) | 1/36 (0.03) / 36/36 (1.00) | 36/36 (1.00) / 36/36 (1.00) | 36/36 (1.00) / 36/36 (1.00) |
| SHIFTED precision (with ref (case 1)) | 1/1 (1.00) | 36/38 (0.95) | 36/38 (0.95) |
| WRONG_SIZE recall, exact / any defect (with ref (case 1)) | 0/3 (0.00) / 2/3 (0.67) | 0/3 (0.00) / 2/3 (0.67) | 0/3 (0.00) / 2/3 (0.67) |
| WRONG_SIZE precision (with ref (case 1)) | 0/1 (0.00) | 0/1 (0.00) | 0/1 (0.00) |
| good parts flagged: hard defect / review (with ref (case 1)) | 24 / 10 of 1313 | 19 / 27 of 1313 | 19 / 25 of 1313 |
| non-defect variants: OK parts flagged (CAD-only) | 0.0332 | 0.0398 | 0.0365 |
| blur: images with a HARD false alarm / review only (CAD-only) | 6/15 / 0/15 | 1/15 / 4/15 | 1/15 / 2/15 |
| jpeg: images with a HARD false alarm / review only (CAD-only) | 2/17 / 5/17 | 3/17 / 5/17 | 3/17 / 5/17 |
| lighting: images with a HARD false alarm / review only (CAD-only) | 0/17 / 2/17 | 0/17 / 3/17 | 0/17 / 3/17 |
| rotate180: images with a HARD false alarm / review only (CAD-only) | 0/23 / 0/23 | 0/23 / 0/23 | 0/23 / 0/23 |
| shift_sub: images with a HARD false alarm / review only (CAD-only) | 0/16 / 0/16 | 0/16 / 0/16 | 0/16 / 0/16 |
| blur: images with a HARD false alarm / review only (with ref) | 6/10 / 0/10 | 1/10 / 4/10 | 1/10 / 2/10 |
| jpeg: images with a HARD false alarm / review only (with ref) | 2/6 / 3/6 | 3/6 / 3/6 | 3/6 / 3/6 |
| lighting: images with a HARD false alarm / review only (with ref) | 0/10 / 2/10 | 0/10 / 3/10 | 0/10 / 3/10 |
| rotate180: images with a HARD false alarm / review only (with ref) | 9/9 / 0/9 | 9/9 / 0/9 | 9/9 / 0/9 |
| shift_sub: images with a HARD false alarm / review only (with ref) | 4/7 / 0/7 | 4/7 / 0/7 | 4/7 / 0/7 |
| NOT_VISIBLE reported as MISSING | 0 | 0 | 0 |
| WRONG_SIZE, scale up (s > 1) (CAD-only) | exact 0/1, any defect 0/1 | exact 0/1, any defect 0/1 | exact 0/1, any defect 0/1 |
| WRONG_SIZE, scale down (s < 1) (CAD-only) | exact 0/2, any defect 1/2 | exact 0/2, any defect 1/2 | exact 0/2, any defect 1/2 |
| shift error vs applied, median / p90 px | 5.1 / 25.5 | 6.1 / 24.5 | 5.4 / 24.4 |
| AUC S0 emptiness (MISSING) | 1.0 | 1.0 | 1.0 |
| AUC S1 edge match (ANOMALY, low = defect) | 0.2501 | 0.2501 | 0.2501 |
| AUC S2 peer appearance (ANOMALY, low = defect) | 0.9032 | 0.9365 | 0.9365 |
| AUC S4 reference change (MISSING/ANOMALY) | 0.9872 | 0.9874 | 0.9874 |
| AUC shift / threshold (SHIFTED) | 0.9986 | 0.9987 | 0.9988 |
| AUC |scale-1| / tolerance (WRONG_SIZE) | 0.8247 | 0.8329 | 0.8242 |
| **3. New real photos** | none provided (add data/new_photos/<case>/) | none provided (add data/new_photos/<case>/) | none provided (add data/new_photos/<case>/) |

Full metrics, ROC curves, threshold sweeps and failure galleries are in `outputs/eval/synthetic/<version>_seed<seed>/`.

### Operating modes: use a golden-sample reference photo

**Recommended: with reference.** Take one photo of a known-good assembly from the station's fixed camera, and pass it with `--reference`. S4 then compares every part with that photo, on top of the CAD checks. On seed 2028 (case 1, v3):

| | with reference | CAD-only |
|---|---|---|
| removed parts flagged | 22/22 | 32/32 |
| moved parts reported SHIFTED | **36/36** | 37/47 |
| scribbled parts flagged | **3/7** | 3/21 |
| good parts flagged: hard / review | 19 / 25 of 1,313 | 5 / 30 of 1,869 |

Case 2 has no separate good photo, so its with-reference numbers are case 1 only.

The reference catches what the CAD-only checks cannot. A part with no peer to compare with, such as a side view or a unique part, can still be flagged ANOMALY: it differs from the golden sample. Moved parts are classified correctly.

The cost: any visible change counts as a change. A nut turned by half a revolution is flagged in 9/9 images, and a stack moved below the SHIFTED threshold in 4/7. Set up the station so that harmless variation is controlled (fixed camera, same lighting), and treat with-reference ANOMALYs as "differs from the golden sample: check".

**Fallback: CAD-only.** Use it when no golden sample exists. It is robust to harmless variation (0 false alarms after a 180° turn or a sub-threshold shift) and finds missing and moved parts. It cannot judge the appearance of parts without peers; see the limitations below.

**What the evaluation shows (v3):**
- **MISSING:** every removed stack is flagged, in both modes; S0 AUC is 1.00.
- **SHIFTED:** 36/36 with a reference; 79 % recall at 93 % precision CAD-only. The location signal separates well (AUC 1.00); the misses are parts whose outline match becomes unreliable after the move.
- **ANOMALY without a reference is weak:** 1/21 exact, 3/21 flagged. See the limitations.
- **WRONG_SIZE:** the held-out set contains only 3 scaled parts (0 exact, 1 flagged as some defect), too few to claim a rate. It is weak in practice; see the limitations.
- **Image quality:** blur now triggers a hard false alarm in 1/15 images (v1: 6/15); JPEG in 3/17. 180° turns and sub-threshold shifts cause no false alarms CAD-only. No NOT_VISIBLE part is ever reported MISSING.
- **New real photos:** none yet. Put them in `data/new_photos/<case>/`, optionally with an `expected.yaml`, and run `python -m eval.evaluate new --version v3`.

### Photos taken with the camera rotated (in-plane rotation)

Photos of the same face taken with the camera rotated by any angle are supported, in both cases. Only registration changed; the detector (frozen v3) is untouched.

- **EXIF orientation** is applied on load for every photo (`read_image`). OpenCV does not apply it: `IMREAD_UNCHANGED` ignores the tag. All 8 orientations are tested against PIL's `exif_transpose`.
- **Rotation search** (`registration.rotation_search`):
  1. The photo is tried at 0/90/180/270°, each followed by the existing silhouette search over ±45°, so every angle is covered.
  2. Each pose is scored by how much of the CAD outline has a photo edge of the same orientation nearby. The score includes the box outline and the interior structure (slots, hardware layout); the interior is what separates 0° from 180°.
  3. If a pose more than 20° away scores within 15 % of the best, the photo is **REGISTRATION_FAILED** instead of guessed. On the five provided photos the runner-up scores at most 0.51 of the best.
  4. The frozen registration then runs on the photo turned upright.
- **Analysis frame.** The detector analyses the photo turned upright: an exact pixel turn for multiples of 90°, otherwise one bilinear warp. Its appearance signals (DINOv2 crops) are not rotation-invariant, and it was frozen on upright photos. Part positions and angles are therefore relative to the registered frame, with the global rotation subtracted. The report gives `rotation_deg` and `rotation_path` (identity, rot90xK, warp or failed); its `H` and part coordinates refer to the upright photo.
- **Upright photos are unaffected:** on all 5 provided photos the path is "identity" and H is bit-identical (max corner difference 0.0000 px). The rotation search adds 1–15 s per photo.

**Test results** (BG_00 of both cases, `pytest --runslow tests/test_rotation.py`). Checks: the gate passes, the recovered angle is within 3°, edge RMSE stays within 1 px of upright, the statuses match the unrotated photo (strict), and hex part angles agree within 7° (mod 60). Hex angles are informational. 7° is the locator's measured jitter on the unrotated photo: it measures angle in 6° steps, and a mild blur alone moves an angle by up to 7°.

| rotation | case 1 | case 2 |
|---|---|---|
| 90°, 180°, 270° (exact turn) | pass | pass |
| 30° (canvas expanded) | pass | pass |
| −37° (canvas expanded) | xfail: washer 9 OK → UNCERTAIN (S2 0.732 vs 0.735) | pass |
| blank photo, assembly at 40 % scale | REGISTRATION_FAILED (safe) | |

At angles that are not multiples of 90° the photo is resampled. In the test it is resampled twice: once to simulate the rotation, once to turn it back. That moves near-threshold values. Washer 9 drops just under the S2 review threshold: a review, never a hard defect. The test is marked xfail for this reason; a real rotated photo is resampled only once. Hex angles move by one step of the locator's 6° coarse sweep.

### Known limitations

- **Registration has a tested working range.** Perturbation tests shift the good photo by up to ±200 px, rotate it by up to ±5° and scale it by up to ±10 %. Most of these are recovered. One combination, +150 / −120 px with +4° and ×1.08, is not: the coarse search doesn't find that pose, so registration reports `REGISTRATION_FAILED` and no part statuses are produced. It fails safely and never gives wrong results silently.
- **Case 2 registration is uncertain by about 10 px.** The plate in case 2 is a raised plane with faint edges, so the alignment is only certain to about 8–10 px. Shifting the photo 200 px sideways passes the gate with a 10.0 px part error, exactly at the 10 px tolerance. Part regions are padded by at least 40 px, and Phase 4 corrects positions from the front-face hardware, so this doesn't affect part statuses.
- **Registration is frozen** apart from the in-plane rotation search added after Phase 6. That search wraps the unchanged registration; upright photos keep a bit-identical H.
- **TestImage2's CAD-only ANOMALY comes from editing artefacts, not a physical defect.** Without a reference photo, the rotated washer and nut stack is flagged ANOMALY because its appearance differs from the other stacks in the photo (DINOv2 peer score 0.52–0.55, against 0.72 or more for normal parts). That difference comes from the resampling blur, the jagged paste edge and the dark halo left by the edit. A real nut that turned on its bolt would not show these, and CAD-only mode would correctly call it OK (see below). Both outcomes are accepted for TestImage2 in CAD-only mode, so this result shouldn't be read as the system detecting a rotated nut.
- **The peer comparison assumes most parts of a kind are correct.** S2 compares each part with the other parts of the same type and view in the same photo. A defect that affects all of them in the same way, such as every nut being the wrong type, is invisible to it. Such systematic defects are out of scope for this prototype; in the production architecture they are handled by a detector trained on CAD-rendered parts, which compares each part with what the part should look like rather than with its neighbours. S2 also needs at least two healthy peers (see "ANOMALY without a reference photo" above).
- **ANOMALY without a reference photo works only for parts with at least 2 peers.** S2 compares a part with the other parts of the same type and view in the photo. Side views and unique parts, such as case 2's two bolt heads (one peer each), get no appearance check in CAD-only mode and are PRESENT if occupied. Even with peers, S2's threshold is set from good parts only (0.5th percentile), and most scribbles stay above it and go UNCERTAIN (review).
  *Production remedy:* a detector trained on CAD-rendered parts, which compares each part with what it should look like, plus a golden-sample reference photo at a fixed station.
- **JPEG sensitivity.** Strong JPEG compression (quality 25–60) still causes hard false alarms in 3/17 images, mostly washer 6, whose S2 drops to about 0.60 against a threshold of 0.626.
  *Production remedy:* a fixed station that saves PNG or high-quality JPEG; a CAD-trained detector trained with compression augmentation.
- **Part 8 sits at the S2 review threshold.** Its peer score lands at about 0.735 (= s2_hi) whenever a neighbouring stack changes, so it can go UNCERTAIN (review), never a hard defect.
  *Production remedy:* the CAD-trained detector (no dependence on peers); a golden sample.
- **WRONG_SIZE is weak on hex heads.** The locator locks onto the round chamfer edge inside the hexagon, so the measured scale barely follows a real size change. The held-out set has only 3 scaled parts, so no rate is claimed. Washers do better when they grow. When they shrink, the synthetic image keeps a faint ghost of the old outline.
  *Production remedy:* size from 3D pose (fitted hex prism or keypoints from the CAD-trained detector), or a calibrated fixed station.
- **A nut on a removed washer is reported ANOMALY, not MISSING.** Once its washer is gone, the nut's "bare surface around it" was the washer, so the emptiness test has no valid reference. The washer itself is MISSING, so the stack is flagged; only the nut's class is wrong.
  *Production remedy:* a stack rule (a child of a MISSING part whose region matches the surrounding surface is MISSING), or the CAD-trained detector.
- **Rotated photos at angles that are not multiples of 90°** are resampled once before analysis. Near-threshold parts can then move to review (washer 9 at −37°), and hex angles can move by one 6° step.
  *Production remedy:* a fixed station with the camera mounted upright.
- **With reference, every visible change is flagged**, harmless ones included: a nut turned by half a revolution, or a stack moved below the SHIFTED threshold.
  *Production remedy:* a fixed station and a golden sample matching the expected assembly state.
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

### Streamlit app (main demo)

```bash
python -m pip install -r requirements-app.txt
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

Parts that need a person go into a review queue. Reviews never change pipeline results.

- **Sending parts.** In the app, press "Send N parts to review". From the CLI, add `--enqueue` to `run.py`. Re-sending the same run adds nothing, because the run id is a hash of the report.
- **Which parts are sent** (`configs/review.yaml`), by priority:
  1. UNCERTAIN parts;
  2. defects (MISSING / ANOMALY / SHIFTED / WRONG_SIZE);
  3. parts where CAD-only and with-reference disagree;
  4. a deterministic 10% audit of parts called OK, to measure escapes.
- **Reviewing.** Use the app's "review queue" page. Each card shows annotated, raw and CAD crops and the pipeline's reason, and the operator picks a label (OK, MISSING, ANOMALY, SHIFTED, WRONG_SIZE or UNSURE) with an optional note. Decisions are confirm, override, resolve (the pipeline said UNCERTAIN) or unsure.
- **Storage.** Reviews are stored in `outputs/reviews/reviews.db` (SQLite) and appended to `reviews.jsonl`. SQLite triggers stop runs and queue items from ever being changed, and make reviews append-only. A re-review is a new row; the latest one counts.
- **Override-rate panel.** Shows the override rate overall, by pipeline status, by queue reason and by part class, plus a confusion matrix and the escape rate on audited OK parts.
- **Export.** Use the page's Export tab, or run `python -m vizexpert.review.export --out DIR [--with-images]`. It writes `labels.jsonl`, `labels.csv`, raw and CAD crops, and `manifest.json`, with one sample per reviewed part (latest review, UNSURE excluded).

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

# Phase 6: evaluation with the FROZEN settings (configs/frozen_v<N>.yaml; refuses to run if it was edited)
#   v3 = the final detector version; evaluate takes --version v1|v2|v3 (default v3)
python -m eval.freeze --version v3          # done once: wrote configs/frozen_v3.yaml + .lock.json (sha256, time, commit)
python -m eval.evaluate tuning --version v3                 # the 5 provided photos (= tuning set)
python -m eval.evaluate synth --version v3 --seed 2028 --limit 200 --workers 4   # synthetic held-out set; resumable
python -m eval.evaluate new --version v3                    # optional: data/new_photos/<case>/*.png|jpg (+ expected.yaml)
python -m eval.evaluate report --version v3 --seed 2028     # metrics.json, roc.png, threshold_sweeps.json, failure_gallery.png
python -m eval.evaluate compare --seed 2028 --versions v1,v2,v3   # outputs/eval/compare_seed2028.md

# In-plane rotation: EXIF, rotation search, rotated BG_00 photos (slow, about 7 min)
python -m pytest -v --runslow tests/test_rotation.py

# Tests (tests that need the sample data are skipped if it is missing)
python -m pytest -q              # default run, under 1 min: skips tests marked slow
python -m pytest -q --runslow    # everything, including DINOv2, full registration, the CLI, rotated photos and the app (about 30 min on CPU)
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
├── registration/     coarse silhouette search, guided SIFT, ECC, edge-ICP, oriented-edge QA, gate,
│                     in-plane rotation search (rotation.py)
├── presence/         S0 emptiness + hole, S1 edge match, S2 DINOv2 peer appearance, S4 reference change, decisions
└── viz/              overlays and label placement (overlay.py), result overlay / panel / zoom tiles (result.py),
                      per-stage figures and tables shared by the notebook and app (stages.py)
run.py                command-line interface
app.py                Streamlit app (thin wrapper over vizexpert.pipeline + vizexpert.viz)
notebooks/            pipeline_walkthrough.ipynb
eval/                 evaluation scripts per phase
configs/              default + per-case settings
data/expected/        ground truth for the sample cases
tests/                pytest suite
```
