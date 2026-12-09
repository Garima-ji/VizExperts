# Known limitations

What the frozen v3 prototype cannot do, and how the production design addresses it (see [ARCHITECTURE.md](../ARCHITECTURE.md#production-path)). The numbers behind these statements are in [EVALUATION.md](EVALUATION.md).

## Detector and registration

- **Registration has a tested working range.** Perturbation tests shift the good photo by up to ±200 px, rotate it by up to ±5° and scale it by up to ±10 %. Most of these are recovered. One combination, +150 / −120 px with +4° and ×1.08, is not: the coarse search doesn't find that pose, so registration reports `REGISTRATION_FAILED` and no part statuses are produced. It fails safely and never gives wrong results silently.
- **Case 2 registration is uncertain by about 10 px.** The plate in case 2 is a raised plane with faint edges, so the alignment is only certain to about 8–10 px. Shifting the photo 200 px sideways passes the gate with a 10.0 px part error, exactly at the 10 px tolerance. Part regions are padded by at least 40 px, and Phase 4 corrects positions from the front-face hardware, so this doesn't affect part statuses.
- **Registration is frozen** apart from the in-plane rotation search added after Phase 6. That search wraps the unchanged registration; upright photos keep a bit-identical H.
- **TestImage2's CAD-only ANOMALY comes from editing artefacts, not a physical defect.** Without a reference photo, the rotated washer and nut stack is flagged ANOMALY because its appearance differs from the other stacks in the photo (DINOv2 peer score 0.52–0.55, against 0.72 or more for normal parts). That difference comes from the resampling blur, the jagged paste edge and the dark halo left by the edit. A real nut that turned on its bolt would not show these, and CAD-only mode would correctly call it OK (see "Why CAD-only mode can't flag TestImage2" below). Both outcomes are accepted for TestImage2 in CAD-only mode, so this result shouldn't be read as the system detecting a rotated nut.
- **The peer comparison assumes most parts of a kind are correct.** S2 compares each part with the other parts of the same type and view in the same photo. A defect that affects all of them in the same way, such as every nut being the wrong type, is invisible to it. Such systematic defects are out of scope for this prototype; in the production architecture they are handled by a detector trained on CAD-rendered parts, which compares each part with what the part should look like rather than with its neighbours. S2 also needs at least two healthy peers (see the next item).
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

## Review queue

- **The audit sample cannot estimate a miss rate yet.** The queue audits 10 % of passed parts. In the demo, two known errors on synthetic samples (109 part 19, a scribble called PRESENT; 7 part 29, a moved part called OK) were not sampled, so they never reached a reviewer. Hundreds of audited parts are needed before the audit says anything about escapes.
  *Production remedy:* a higher audit rate while the station is new, and the golden-sample / CAD-trained checks that catch these classes directly.
- **The override rate shown in the demo is not measured.** Every decision in the demo store is simulated from ground truth or still pending. Only human reviews count by default.

## Why CAD-only mode can't flag TestImage2

In `BG_00_TestImage2.png` the top-right washer + nut stack was cut out, **rotated 70.5° about its own centre** and pasted back. The parts did not move: their centres shift by only 10 and 13 px, far below the SHIFTED thresholds.

Comparing the photo with the CAD alone, this is indistinguishable from a correctly assembled part:

- **The washer is rotationally symmetric.** A rotated washer looks exactly like an unrotated one.
- **A hex nut repeats every 60°.** 70.5° is the same as 10.5°, and a nut can legitimately sit at any angle on its bolt, so the CAD says nothing about its rotation.
- **The CAD doesn't model the real nut's markings.** The embossed "PAYAL" text that betrays the rotation isn't in the CAD.

The only evidence of the edit is in the pixels: the resampling blockiness and the dark halo. Those are editing artefacts, not assembly defects. So without a reference photo, the pipeline may report this stack as OK or ANOMALY, and both are accepted.

When a **known-good reference photo** of the same assembly is supplied, the optional reference-change signal (S4) compares the two photos inside each part's region. It sees that the stack's appearance changed, and escalates the parts to ANOMALY, which is then required. S4 can only escalate PRESENT or UNCERTAIN → ANOMALY. It never decides MISSING or OK on its own and never changes a MISSING part, so the primary decision is always CAD vs photo.

