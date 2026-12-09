# Evaluation

How well the detector works, and on what evidence. The detector is **frozen v3** (`configs/frozen_v3.yaml`); no thresholds or rules change after it. Limitations are in [LIMITATIONS.md](LIMITATIONS.md), rotated photos in [ROTATION.md](ROTATION.md).

Results come in three groups that are never mixed:
1. **the 5 provided photos**, which are the tuning set (every threshold was chosen on them);
2. **synthetic held-out samples**, generated after freezing (seed 2028 for the final comparison);
3. **new real photos**: none provided yet.

## 1. Tuning-set results (the 5 provided photos)

> **These are tuning-set results.** Every threshold was chosen by looking at these 5 provided photos, so the scores below show the method works on the data it was tuned on, not how well it generalises. Phase 6 freezes the thresholds and evaluates on synthetic defects generated afterwards, with leave-one-case-out validation and, if available, new real photos (thresholds frozen in `configs/frozen_v1.yaml` before evaluation; tuning-set, synthetic and new-photo results reported separately).

- **Visibility:** a part is checked only if its largest connected mask region is at least 2,000 px. Case 1 has 14 checkable parts and 18 not visible; case 2 has 8 checkable and 24 not visible.
- **Registration:** coarse silhouette search + ECC + orientation-aware edge-ICP (with restarts). All 5 photos pass the gate, with box/plate edge RMSE of 2.3 px in case 1 and 1.8 px in case 2. The four case-1 photos give the same homography to within 1.7 px.
- **Robustness:** perturbing the good photo (±200 px, ±5°, ±10 %, combinations) either recovers it (case 1: ≤ 3.8 px part error) or returns `REGISTRATION_FAILED`. One borderline case remains: case 2 shifted by 200 px passes with a 10.0 px error, right at the 10 px tolerance.
- **Part regions:** every checkable part in both good photos lies inside its padded region.
- **Presence (Phase 3, tuning set):** both good photos have no false alarms. The painted-over washer and nut in TestImage are MISSING, and the two empty bolt holes in case 2 are MISSING, not ANOMALY. The scribbled nut in TestImage3 is ANOMALY even without a reference photo, while its washer stays PRESENT; DINOv2 compares each part with the other parts of its kind in the same photo. With the reference photo, the edited TestImage2 stack is also ANOMALY.
- **Location & size (Phase 4, tuning set):** each present part's CAD outline is searched for in the photo, only inside its own padded region and with other parts' regions masked out. On the front face, the parts sit 13 px (median) off their CAD positions because they are closer to the camera than the registered box. A similarity transform fitted on the front-face washers and nuts only (never the box) brings the median residual down to 4.0 px on case 1 and 4.6 px on case 2. Every residual is below 0.3 × that part's SHIFTED threshold, and no part on any provided photo is SHIFTED or WRONG_SIZE. The scale is about 0.10 mm/px (case 1, assuming 16 mm nuts) and 0.12 mm/px (case 2, 13 mm bolt heads).
- **Runtime:** with fresh registration and DINOv2 on, an image takes 25–50 s, except case 1 TestImage at 72 s (its registration alone takes 39–47 s). DINOv2 takes 7 s to load, once. With a cached registration, every image takes 13–30 s.
- **TestImage2:** the edited stack is rotated about 70.5° about its own centre. The washer moves about 10 px and the nut 13 px, below the SHIFTED thresholds of 43 and 50 px, so the expected status is ANOMALY.

## 2. Frozen evaluation (Phase 6)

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

## Operating modes: with a golden-sample reference photo, or CAD-only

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

**Fallback: CAD-only.** Use it when no golden sample exists. It is robust to harmless variation (0 false alarms after a 180° turn or a sub-threshold shift) and finds missing and moved parts. It cannot judge the appearance of parts without peers; see [LIMITATIONS.md](LIMITATIONS.md).

**What the evaluation shows (v3):**
- **MISSING:** every removed stack is flagged, in both modes; S0 AUC is 1.00.
- **SHIFTED:** 36/36 with a reference; 79 % recall at 93 % precision CAD-only. The location signal separates well (AUC 1.00); the misses are parts whose outline match becomes unreliable after the move.
- **ANOMALY without a reference is weak:** 1/21 exact, 3/21 flagged. See [LIMITATIONS.md](LIMITATIONS.md).
- **WRONG_SIZE:** the held-out set contains only 3 scaled parts (0 exact, 1 flagged as some defect), too few to claim a rate. It is weak in practice; see [LIMITATIONS.md](LIMITATIONS.md).
- **Image quality:** blur now triggers a hard false alarm in 1/15 images (v1: 6/15); JPEG in 3/17. 180° turns and sub-threshold shifts cause no false alarms CAD-only. No NOT_VISIBLE part is ever reported MISSING.
- **New real photos:** none yet. Put them in `data/new_photos/<case>/`, optionally with an `expected.yaml`, and run `python -m eval.evaluate new --version v3`.

## Review loop: demonstrated with simulated reviews

The operator review queue (see the README) is demonstrated end to end, but **no operator has reviewed anything yet**, so there is **no measured override rate**.

- The demo queue holds the parts selected from the 5 provided photos and from 8 held-out synthetic samples (seed 2028), filled by `python eval/simulate_reviews.py`.
- The synthetic samples' parts are answered automatically from the generator's ground truth. These reviews are stored with `source = simulated` and reviewer "demo (ground truth)". They show the loop working (queue → decision → override panel → labelled export); they are not operator judgements.
- The app's override-rate panel and its export count **human reviews only** by default; a clearly labelled sidebar toggle includes the simulated ones. The CLI export includes both unless given `--human-only`. Every exported record carries its `source`, and the manifest counts human and simulated labels separately.
- **The 10 % audit sample is too small to estimate a miss rate.** Two known pipeline errors on the synthetic samples never reach the queue, because the audit does not sample them: sample 109 part 19 (a scribble the pipeline called PRESENT) and sample 7 part 29 (a moved part called OK). The 7 audited synthetic parts show 0 escapes, which says nothing about the miss rate at this sample size. Miss rates come from the frozen evaluation above, not from the audit.

## Reproducing

```bash
#   v3 = the final detector version; evaluate takes --version v1|v2|v3 (default v3)
python -m eval.freeze --version v3          # done once: wrote configs/frozen_v3.yaml + .lock.json (sha256, time, commit)
python -m eval.evaluate tuning --version v3                 # the 5 provided photos (= tuning set)
python -m eval.evaluate synth --version v3 --seed 2028 --limit 200 --workers 4   # synthetic held-out set; resumable
python -m eval.evaluate new --version v3                    # optional: data/new_photos/<case>/*.png|jpg (+ expected.yaml)
python -m eval.evaluate report --version v3 --seed 2028     # metrics.json, roc.png, threshold_sweeps.json, failure_gallery.png
python -m eval.evaluate compare --seed 2028 --versions v1,v2,v3   # outputs/eval/compare_seed2028.md

# In-plane rotation: EXIF, rotation search, rotated BG_00 photos (slow, about 7 min)
python -m pytest -v --runslow tests/test_rotation.py
```

Each `evaluate` run refuses to start if `configs/frozen_v<N>.yaml` no longer matches its lock file.

