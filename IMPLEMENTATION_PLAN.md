# Implementation Plan: CAD-vs-Real Part Verification

Status: **v3, approved (with the changes in Section 9, items 10–14). Building the MVP tier (Section 6.0); Phase 0 in progress.**
Data location: `data/AI_sample_CAD/` (extracted from `AI_sample_CAD-20261208T074710Z-1-001.zip`).
Version control: you will run `git init` yourself. I will not initialise or commit.

---

## 1. Problem summary

**PS1: presence.** We get a CAD render of an assembly, a per-pixel part-label mask for that render, a JSON that names each label, and a photo of the real assembly taken from about the same viewpoint. For every part in the JSON, the system decides whether the part is present in the photo. It draws the parts found in both images in one colour and the parts missing from the photo in another. Parts that the CAD view itself hides can't be checked from this image, so they are reported as `NOT_VISIBLE` and never as missing.

**PS2: location and dimensions.** For each part that is present, the system also checks whether it sits where the CAD says it should and whether its apparent size matches. It reports a location error (px, and approximate mm), a size ratio and an angle error. Each part then gets exactly one status: `OK`, `MISSING`, `SHIFTED`, `WRONG_SIZE`, `ANOMALY` or `NOT_VISIBLE`. The submission includes a working prototype of PS1 and PS2, a step-by-step notebook, a Streamlit demo and `ARCHITECTURE.md`, which shows how this scales to production.

### Status definitions (final)

| Status | Meaning |
|---|---|
| `OK` | Present, appearance matches CAD, location and size within tolerance |
| `MISSING` | Expected region is **empty**: it looks like the bare parent surface or background, **or** shows an empty-hole signature (dark circular blob smaller than the part) with low CAD match |
| `SHIFTED` | Part found, but centroid shift > `max(k_reg × registration RMSE, k_size × equivalent diameter)` |
| `WRONG_SIZE` | Part found at the right place, but scale outside tolerance |
| `ANOMALY` | Region is **occupied** but doesn't match the CAD appearance (scribbled, damaged, wrong part, or changed in place) |
| `NOT_VISIBLE` | Part's largest visible mask component is below the minimum visible area, so it can't be verified from this view |

---

## 2. Data analysis (verified)

### 2.1 Files

| File | Size / format | What it is |
|---|---|---|
| `FG_00.png` | 4032×3024, 32-bit ARGB | CAD render: teal box, dark nuts on a black background |
| `BG_00.png` | 4032×3024, 32-bit ARGB | Real photo: grey-painted box, shiny zinc washers and nuts, patterned bedsheet background |
| `Mask_00_00.bmp` | 4032×3024, 32bpp RGB | Part labels. **Red channel = StencilValue**. G and B are 0 for every pixel (checked) |
| `0000.json` | key `"Mask_00_00.bmp"` | 32 entries `{NodeId, Name, StencilValue}`, values 1–32 |
| `BG_00_TestImage{,2,3}.png` | 4032×3024 | Edited copies of `BG_00.png` (see 2.4) |
| `TestCase2/FG_00.png`, `BG_00.png`, `Mask_00_00.bmp` | 2902×2176 | Second assembly: view of the side with the mounting plate |
| `TestCase2/0000.json` | key **`"0000_00.bmp"`** | 32 entries. The key does **not** match the mask filename |

**Loader rule for the JSON key:** use the key equal to the mask filename if there is one. Otherwise, if the JSON has exactly one key, use that key. Otherwise raise an error.

### 2.2 Visual observations

- **Case 1:** front face of the box with 5 washer + hex-nut stacks (TL, TR, centre, BL, BR), one bolt + nut inside the box at top right, and a nut seen edge-on on the left side. The real photo is close to aligned with the CAD (box silhouette x≈1254–3074, y≈193–2120 in both). The real photo also contains things the CAD doesn't: a dark base or plate under the box, an extra nut on the back wall, and a busy patterned background. These are **ignored** (decision 6).
- **Case 2:** the side of the box with a rectangular plate held by 4 M8 bolts, plus 2 M10 bolt heads seen edge-on at the left edge. CAD plate pink and bolts gold; in the real photo everything is grey. **Only the bottom 2 plate bolts are present**; the top 2 holes are empty.
- **Domain gap:** CAD and real colours don't correspond, the real metal is specular, and the real nuts carry embossed "PAYAL" markings. Comparison must be colour-invariant.

### 2.3 Visibility rule and per-part areas

Many IDs consist only of hundreds of 1–30 px fragments scattered along part boundaries. For example, `side_cover` has 4,333 px in total, but in 925 fragments whose largest is 181 px. Total pixel count is therefore **not** used.

**Rule (configurable):** a part is verifiable if its **largest 8-connected component** in the mask has
`area ≥ max(min_visible_px, min_visible_frac × assembly_area)`,
with defaults `min_visible_px = 2000` and `min_visible_frac = 0.0005`. `assembly_area` is the number of non-zero mask pixels: 2,916,341 in case 1 and 2,292,258 in case 2. With these defaults the effective threshold is **2,000 px in both cases** (0.069% / 0.087% of the assembly). Only the largest component is used as the part's region; the fragments are discarded.

**Result: the rule gives exactly the outcome you asked for.** `.003` (3,107 px) and both M10 bolts (4,079 / 4,715 px) are checked, and `side_cover` (181 px) is NOT_VISIBLE. The margin is large: the smallest verifiable part is 3,107 px, and the largest non-verifiable component is 181 px (case 1) or 40 px (case 2). Any threshold between ~200 and ~3,000 px gives the same split.

**Case 1: 14 verifiable parts, 18 NOT_VISIBLE**

| Stencil | Name | Largest CC (px) | Fragments | Decision | Location |
|---|---|---|---|---|---|
| 2 | box | 2,672,169 | 1 | verify | whole box |
| 25 | hex nut .017 | 31,493 | 1 | verify | TL stack |
| 24 | hex nut .021 | 30,683 | 54 | verify | TR stack |
| 7 | large_washer_4 | 25,289 | 166 | verify | TL stack |
| 23 | hex nut .020 | 24,811 | 1 | verify | centre stack |
| 10 | large_washer_1 | 23,418 | 1 | verify | TR stack |
| 22 | hex nut .019 | 20,258 | 1 | verify | BR stack |
| 26 | hex nut .018 | 20,102 | 1 | verify | BL stack |
| 9 | large_washer_2 | 17,071 | 71 | verify | centre stack |
| 6 | large_washer_5 | 13,905 | 334 | verify | BL stack |
| 8 | large_washer_3 | 12,537 | 153 | verify | BR stack |
| 16 | M8_nuts_3 | 6,480 | 225 | verify | inner bolt (top right, inside box) |
| 32 | hex nut .028 | 5,565 | 1 | verify | inner bolt nut |
| 27 | hex nut .003 | 3,107 | 1 | verify | left side, edge-on |
| 1 | side_cover | 181 | 925 | NOT_VISIBLE | silhouette fragments |
| 3, 4, 5, 11–15, 17–21, 28 | slanted_plate, small washers, M10_nuts_1–5, M8_nuts 1/2/4/5/6, hex nut .004 | 3–28 | many | NOT_VISIBLE | fragments |
| 29, 30, 31 | hex nut .001, .002, .027 | 0 | 0 | NOT_VISIBLE | fully hidden |

**Case 2: 8 verifiable parts, 24 NOT_VISIBLE**

| Stencil | Name | Largest CC (px) | Fragments | Decision | Location |
|---|---|---|---|---|---|
| 32 | Box | 1,683,406 | 1 | verify | side panel |
| 2 | Side cover-1 | 543,870 | 1 | verify | rectangular plate |
| 31 | Bolts_M8_1 | 12,333 | 1 | verify | plate top-right |
| 30 | Bolts_M8_2 | 12,172 | 1 | verify | plate top-left |
| 28 | Bolts_M8_4 | 11,900 | 7 | verify | plate bottom-left |
| 29 | Bolts_M8_3 | 11,580 | 7 | verify | plate bottom-right |
| 19 | Bolts_M10_1 | 4,715 | 7 | verify | left edge, top, edge-on |
| 15 | Bolts_M10_5 | 4,079 | 138 | verify | left edge, bottom, edge-on |
| 4, 5, 7, 8, 9, 11, 14, 16, 17, 21–25 | washers, M10 nuts, M10 bolts 3/4, M8 nuts | 3–40 | many | NOT_VISIBLE | fragments |
| 1, 3, 6, 10, 12, 13, 18, 20, 26, 27 | various | 0 | 0 | NOT_VISIBLE | fully hidden |

**Note on stacks:** a washer's visible region is a ring partly covered by its nut, so its centroid is biased toward the uncovered side. The location check compares the CAD-visible region with the same region found in the photo (template displacement), so this bias cancels (Section 3, decision 2).

### 2.4 What the test edits actually are (pixel diff vs `BG_00.png`)

| Image | Changed region (px) | What it shows on inspection |
|---|---|---|
| `BG_00_TestImage.png` | x 2608–2951, y 874–1143 | TR washer + nut painted over with plate grey. Both gone; the region is empty plate |
| `BG_00_TestImage2.png` | x 2608–3022, y 849–1186 | TR stack cut, **rotated 70.5° clockwise about (almost) its own centre**, resampled (blocky) and re-pasted with a dark halo. **Measured in Phase 1** (rigid fit, NCC 0.995): washer centre shift **9.9 px**, nut centre shift **13.1 px** (±~8 px from centre-fit uncertainty) |
| `BG_00_TestImage3.png` | x 1425–1635, y 964–1163 | TL **nut .017** scribbled over in brown; the washer underneath is intact |

**SHIFTED threshold applied to TestImage2.** Equivalent diameters (`d = √(4A/π)`, from the largest component): `large_washer_1` 172.7 px, so `0.25·d` = **43.2 px**; `hex nut .021` 197.7 px, so `0.25·d` = **49.4 px**. A shift of ~10 px is far below that, so under your rule TestImage2 is **not SHIFTED**. **Phase 1 confirmed it**: 9.9 / 13.1 px against thresholds of 44.0 / 50.4 px (`3 × RMSE` = 13.2 px). The expected status is `ANOMALY` (changed in place).

### 2.5 Expected ground truth (verifiable parts only; every other part is `NOT_VISIBLE`)

| Image | Expected non-OK parts | Everything else |
|---|---|---|
| Case 1 `BG_00.png` | none | 14 verifiable parts OK |
| Case 1 `TestImage` | **MISSING**: large_washer_1 (10), hex nut .021 (24) | OK |
| Case 1 `TestImage2` | **ANOMALY**: large_washer_1 (10), hex nut .021 (24). Shift confirmed sub-threshold in Phase 1; see the risk note in Section 8 | OK |
| Case 1 `TestImage3` | **ANOMALY**: hex nut .017 (25) | large_washer_4 (7) OK; rest OK |
| Case 2 `BG_00.png` | **MISSING**: Bolts_M8_2 (30), Bolts_M8_1 (31) | 6 parts OK |

Stored as `data/expected/*.yaml` and used by tests and evaluation.

---

## 3. Architecture

```mermaid
flowchart LR
    subgraph IN[Inputs]
        CAD[CAD render]
        MSK[Mask BMP<br/>red = StencilValue]
        JS[Parts JSON]
        REAL[Real photo]
        REF[(Optional known-good<br/>reference photo)]
    end
    subgraph P0[Data layer]
        L[Loader: decode mask, resolve JSON key,<br/>largest CC, visibility rule]
    end
    subgraph A[A. Registration]
        PRE[Domain-invariant preprocessing<br/>gray+CLAHE, edges]
        KP[Keypoint matching<br/>SIFT/ORB → LoFTR optional]
        H[RANSAC homography H<br/>+ ECC refine / fallbacks]
        Q[Registration QA:<br/>RMSE, inliers, edge Chamfer]
        AR[Assembly region =<br/>warped mask foreground]
    end
    subgraph B[B. ROI projection]
        W[Warp part regions with H]
        G[Expected centroid, bbox,<br/>area, eq. diameter, angle]
        NV{largest CC ≥<br/>min visible area?}
    end
    subgraph C[C. Presence & appearance — CAD vs real]
        S0[Emptiness score + hole signature:<br/>ROI vs bare parent surface,<br/>dark circle smaller than part]
        S1[Edge/structure score vs CAD]
        S2[DINOv2 similarity vs CAD]
        S3[Local keypoint matches<br/>deferred: add if eval needs it]
        S4[Change vs reference<br/>secondary, deferred]
        F[Decision:<br/>MISSING / ANOMALY / PRESENT / UNCERTAIN]
    end
    subgraph D[D. Location & size]
        SR[Local multi-scale, multi-angle<br/>edge template search]
        M[Measure dx, dy, scale, angle]
        SC[px→mm from hex-nut<br/>across-flats reference]
        ST[SHIFTED if shift > max k_reg·RMSE, k_size·d<br/>WRONG_SIZE if scale out of tol]
    end
    subgraph E[E. Outputs]
        RES[PipelineResult<br/>all intermediates]
        RP[JSON + CSV report]
        OV[Overlays + CAD/Real/Result panel]
        NB[Notebook walkthrough]
        UI[Streamlit app]
        CLI[CLI run.py]
    end
    CAD & MSK & JS --> L
    L --> PRE
    REAL --> PRE
    PRE --> KP --> H --> Q
    H --> AR
    H --> W --> G --> NV
    NV -- no --> NVS[NOT_VISIBLE]
    NV -- yes --> S0 & S1 & S2 & S3
    REF -.-> S4
    S0 & S1 & S2 & S3 & S4 --> F
    F -- PRESENT/UNCERTAIN --> SR --> M --> SC --> ST
    F -- MISSING/ANOMALY --> RES
    NVS --> RES
    ST --> RES
    Q --> RES
    RES --> RP & OV
    RES --> NB & UI & CLI
```

### Module contracts

| Module | Inputs | Outputs |
|---|---|---|
| **Loader** (`io/`, `parts/`) | mask, JSON, CAD paths; config | `PartSpec[]`: stencil, name, largest-CC mask, CC area, fragment count, `visible`, CAD-space geometry |
| **[A] Registration** | CAD image, real image, CAD assembly mask | `H` (CAD→real), `RegistrationReport` (method, matches, inliers, **RMSE px**, edge Chamfer, `ok`), warped assembly region |
| **[B] ROI projection** | `PartSpec[]`, `H` | `PartROI[]`: warped mask, expected centroid/bbox/area, **equivalent diameter**, angle, symmetry class, padded crop box |
| **[C] Presence/appearance** | CAD crop + mask (warped frame), real crop, parent-surface sample, optional reference crop | per-part signal scores, `emptiness`, `cad_match`, decision `MISSING / ANOMALY / PRESENT / UNCERTAIN` |
| **[D] Geometry** | CAD part edge template, real search window, registration RMSE, config | `dx, dy, shift_px, shift_mm`, `scale`, `w/h ratio`, `angle_err`, `match_conf`, final status |
| **[E] Pipeline result** | all of the above | `PipelineResult` dataclass holding every intermediate (preprocessed images, matches, warped mask, crops, scores, statuses). The notebook, Streamlit and CLI **only render this**; they contain no pipeline logic |

### Key design decisions

1. **The primary decision is always CAD vs real** (decision 5). The reference photo only contributes the secondary signal `S4` and is used to build ground truth and evaluation data. The pipeline runs identically when no reference is given, and every acceptance test is run in both modes.
2. **Measure shift as a template displacement in the warped CAD frame**, not a raw centroid difference, so occlusion bias on washers cancels. The reported "centroid shift" is the expected centroid moved by the measured displacement, minus the expected centroid.
3. **MISSING vs ANOMALY** (decision 2). Two separate questions:
   - *Is the region empty?* Compare the real ROI with a ring of bare parent surface around it (same part of the box face, outside all part masks). High similarity to bare surface, low edge density and no part-like structure → `MISSING`.
   - *Is it an empty hole?* A missing bolt or nut can leave a visible hole (case 2: dark circular edges where Bolts_M8_1/2 should be), which the bare-surface test alone would read as "occupied" and send to ANOMALY. **Hole signature:** inside the ROI there is a dark, roughly circular blob or a Hough circle that is near the expected centre and whose diameter is clearly smaller than the part's equivalent diameter (default `0.25–0.8 × d_eq`, configurable). **Low CAD match + hole signature → `MISSING`.**
   - *If occupied, does it match the CAD?* Fuse edge, DINOv2 and keypoint signals. High → `PRESENT`; low → `ANOMALY`; in between → `UNCERTAIN` (shown as "review"; counted as not-OK in evaluation).
   - The MVP uses S0, S1 and S2 only. S3 (keypoints) and S4 (reference) are added only if the Phase 6 evaluation shows they are needed.
   - `S4` (reference change), if added, can escalate `PRESENT` → `ANOMALY` but can never turn a part into `MISSING` or `OK` on its own.
4. **SHIFTED rule** (decision 1): `shift_px > max(k_reg × reg_RMSE, k_size × d_eq)`, with `k_reg = 3.0` and `k_size = 0.25` in config. A measured but sub-threshold shift is still reported numerically and drawn as an arrow. A global residual offset (median displacement of anchor parts) is subtracted first.
5. **Symmetry-aware angles.** Washers: angle not reported. Hex nuts and bolt heads: angle mod 60°, informational only, since nuts rotate freely.
6. **Restrict analysis to the assembly region** (decision 6). Everything outside the warped CAD foreground (dilated by a small margin) is ignored, including the extra base plate and the extra nut in case 1.

---

## 4. Tech stack

**Compute:** this machine has an **Intel Arc integrated GPU and no NVIDIA/CUDA GPU**, so the plan defaults to **CPU** everywhere. A `device: auto` setting uses CUDA if present. Intel XPU acceleration is not pursued. Model downloads are approved.

| Library | Role | Required? | Notes |
|---|---|---|---|
| Python 3.11 | runtime | **Required** | 3.11.9 at `%LOCALAPPDATA%\Programs\Python\Python311` (not on PATH, no packages). Create `.venv` from it |
| NumPy | arrays | **Required** | |
| OpenCV (`opencv-contrib-python`) | I/O, SIFT/ORB, MAGSAC homography, ECC, Canny, template matching, CCs, moments, inpainting / seamlessClone (synthetic defects), drawing | **Required** | CPU baseline for every stage |
| scikit-image | SSIM, regionprops | **Required** | |
| PyYAML, pandas | config, CSV/tables | **Required** | |
| PyTorch + torchvision (CPU wheels) | DINOv2 / LoFTR backend | **Required** (for DINOv2) | CPU wheels only |
| DINOv2 ViT-S/14 | colour-invariant appearance similarity | **Required** for the fused score; edge-only fallback if unavailable | about 85 MB; on CPU only crops (224², ~30 per image) are embedded, taking a few seconds |
| kornia (LoFTR) | stronger cross-domain matching | **Optional** | used only if SIFT registration fails QA; ¼-res on CPU |
| SAM2 (tiny) | boundary refinement for size | **Optional** | slow on CPU; off by default |
| Jupyter + ipywidgets | step-by-step walkthrough notebook | **Required** (deliverable) | |
| Streamlit | main demo app | **Required** (deliverable) | |
| matplotlib | notebook figures, eval plots | **Required** | |
| pytest | tests | **Required (dev)** | |

---

## 5. Project structure

```
VizExpert/
├── IMPLEMENTATION_PLAN.md
├── ARCHITECTURE.md             # Mermaid diagrams + production extension (Phase 7)
├── README.md
├── requirements.txt            # core CV (Phase 0+)
├── requirements-dl.txt         # CPU torch/torchvision for DINOv2 (Phase 3)
├── requirements-app.txt        # jupyter + streamlit (Phase 7)
├── requirements-optional.txt   # kornia/LoFTR (stretch)
├── pyproject.toml              # package metadata + pytest config
├── .gitignore                  # .venv, outputs/, model caches (no git init by me)
├── run.py                      # CLI: thin wrapper over vizexpert.pipeline
├── app.py                      # Streamlit: thin wrapper over vizexpert.pipeline + viz
├── configs/
│   ├── default.yaml            # visibility rule, SHIFTED factors, size tol, score thresholds, device
│   ├── case1.yaml              # paths, scale reference (hex nuts, 16 mm)
│   └── case2.yaml              # paths, scale reference (see Section 9, item A)
├── data/AI_sample_CAD/         # provided data (read-only)
├── data/expected/              # ground truth from Section 2.5
├── vizexpert/
│   ├── io/loader.py            # mask decode, JSON key resolution
│   ├── parts/spec.py           # PartSpec, largest CC, visibility rule
│   ├── parts/roi.py            # warp, expected geometry, eq. diameter, symmetry
│   ├── registration/           # preprocess, keypoints, homography, quality
│   ├── presence/               # emptiness, edge, deep (DINOv2), keypoint, change, decision
│   ├── geometry/               # search, measure, scale (px→mm), status rules
│   ├── report/writer.py        # JSON/CSV
│   ├── viz/                    # overlays, panels, per-stage figures (shared by notebook + app)
│   ├── config.py               # load/merge YAML
│   └── pipeline.py             # run(...) -> PipelineResult (all intermediates)
├── eval/
│   ├── synth_defects.py        # remove / shift / scale / rotate / scribble generator
│   └── evaluate.py             # metrics vs expected
├── notebooks/
│   └── pipeline_walkthrough.ipynb   # step-by-step, every stage's intermediates
├── tests/
└── outputs/                    # generated (ignored)
```

**No-duplication rule:** the notebook and `app.py` import `vizexpert.pipeline` and `vizexpert.viz` only. Any figure the notebook shows comes from a `viz` function, so the app can show the same figure. There is a test that `app.py` and the notebook contain no OpenCV calls beyond image display/encoding.

---

## 6. Phase-wise implementation plan

### 6.0 Scope tiers

**MVP (built first, end to end):**
- Phases 0–3: loader, registration, ROI projection, presence with S0 (emptiness + hole), S1 (edge) and S2 (DINOv2).
- Basic Phase 4: edge template search, SHIFTED / WRONG_SIZE rules, px→mm.
- Core Phase 5: `PipelineResult`, JSON/CSV report, overlay + panel, CLI.
- Phase 6 on the 5 real images plus a ~200-sample synthetic set.
- Phase 7a: the notebook.
- A basic Streamlit app (upload → overlay, table, JSON/CSV download) only after all of the above works.

**Stretch (only after the MVP passes):**
- LoFTR registration fallback
- SAM2 refinement
- S3 keypoint signal and S4 reference signal, unless Phase 6 shows they're needed
- full ~1,300-sample synthetic set
- ablations
- the no-OpenCV-in-app test
- byte-for-byte app/CLI parity
- Streamlit polish

### Phase 0: environment + data loader (≈0.5 day)
- **Goal:** load either case reliably and know exactly which parts are verifiable.
- **Tasks:** create `.venv` and install `requirements.txt`. Mask decoder (red channel; assert G = B = 0). JSON key resolution. Largest-CC extraction. Visibility rule from config. Visibility table output (stencil, name, largest CC, fragments, threshold, decision). `data/expected/*.yaml`. `.gitignore`.
- **Files:** `requirements.txt`, `.gitignore`, `configs/*.yaml`, `vizexpert/config.py`, `vizexpert/io/loader.py`, `vizexpert/parts/spec.py`, `tests/test_loader.py`, `data/expected/*.yaml`.
- **Deliverable:** `python -m vizexpert.parts.spec --config configs/case1.yaml` prints the visibility table.
- **Acceptance:** reproduces Section 2.3 exactly: 14 verifiable in case 1, 8 in case 2; `.003` and the M10 bolts verified; `side_cover` NOT_VISIBLE; the case 2 JSON key is resolved. Tests pass.

### Phase 1: registration + TestImage2 shift measurement (≈1 day)
- **Goal:** a CAD→real homography with a known RMSE, plus the actual TestImage2 shift (decision 1).
- **Tasks:**
  1. Preprocess: gray → CLAHE → Canny/gradient magnitude at ¼ resolution. CAD keypoints restricted to the dilated mask foreground; real keypoints to the CAD silhouette bbox + 15% margin.
  2. SIFT (+ ORB fallback), ratio 0.75 + cross-check, MAGSAC homography. Sanity limits: scale within ±15%, rotation < 10°.
  3. ECC refinement on gradient images at ½ → full resolution.
  4. Fallbacks: ECC from identity → box-silhouette quad alignment → identity + warning (marks `ok=false`).
  5. **RMSE definition:** RMS distance between warped CAD box-outline edge points and the nearest real Canny edges (robust: trimmed at the 90th percentile), plus the inlier reprojection RMSE. Report both; the SHIFTED rule uses the edge RMSE.
  6. Compute the assembly region (warped foreground, dilated 2%).
  7. **TestImage2 measurement:** template-match `large_washer_1` and `hex nut .021` from BG_00 into TestImage2. This is real-to-real, so the shift is accurate and is used **only for ground truth**. Report `dx, dy, |shift|`, compare with `max(3·RMSE, 0.25·d)` and **report the result to you**. If it is ~10 px, the expected status stays `ANOMALY`; otherwise we revisit 2.5.
- **Files:** `vizexpert/registration/*.py`, `tests/test_registration.py`, `eval/measure_testimage2.py`.
- **Deliverable:** warped-mask-outline overlay per image, a registration QA JSON, and the TestImage2 shift report.
- **Registration gate:** edge RMSE < 5 px = pass (target); 5–10 px = pass with a warning shown in the report and overlay; > 10 px or failed sanity limits = `REGISTRATION_FAILED` (no per-part statuses).
- **As built (Phase 1 findings):**
  - **Global SIFT failed:** 0–1 matches. The smooth CAD render has ~665 keypoints, while the photo has 20k, mostly on background texture.
  - **Registration is coarse-to-fine:** ECC from identity on gradient magnitude, masked to the assembly. Then SIFT guided by that estimate (local ratio test within 40 px), then ECC again; the lowest anchor edge RMSE wins. ECC won on all 5 images.
  - **Guided SIFT is only a check:** it yields 100–250 local matches but <15 RANSAC inliers, so it isn't a reliable homography on its own (LoFTR is the stretch upgrade). It is reported as "matches agreeing with the final H".
  - **Edge RMSE is measured on anchor parts only** (box and plate outlines). Small-part outlines are excluded because their deviation is what Phase 4 measures; the all-parts value is reported for information.
  - **Case 1 parts sit 15–25 px off their CAD outlines in the good photo** (parallax of parts protruding from the front face; all-parts edge RMSE 13.4 px vs anchor 4.3 px). Phase 4's residual correction and search window must absorb this.
- **Acceptance:** both cases pass the gate at < 5 px (target), or at worst with a warning; all four case 1 photos give nearly the same H (corner difference < 2 px); TestImage2 shift reported.

### Phase 2: per-part ROI projection + NOT_VISIBLE (≈0.5 day)
- **Goal:** expected region and geometry in real-image space for every verifiable part.
- **Tasks:** warp the largest-CC masks (nearest-neighbour). Compute centroid, bbox, area, equivalent diameter `d = √(4A/π)` and `minAreaRect` angle. Padding of `max(0.25·bbox side, 20 px)`. Symmetry class from config (default by name pattern: `washer` → circular, `nut`/`bolt` → hex-60°, else none; overridable per stencil). Re-check the visible area after warping.
- **Files:** `vizexpert/parts/roi.py`, `tests/test_roi.py`.
- **Acceptance:** every verifiable part's ROI contains the real part in `BG_00.png` (both cases).

### Phase 3: presence & appearance (PS1 + ANOMALY) (≈2 days). **Milestone: PS1 complete**
- **Goal:** `MISSING / ANOMALY / PRESENT / UNCERTAIN` per verifiable part, CAD vs real only.
- **Tasks:**
  1. **Emptiness score (`S0`):** sample a ring of bare parent surface around the ROI (outside all part masks, inside the assembly region). Compare the ROI's interior with that ring using edge density, gradient-orientation histogram distance, DINOv2 cosine similarity and texture statistics. High → empty.
  2. **Hole signature (part of `S0`):** in the ROI (CLAHE gray), find dark blobs (adaptive threshold + contour circularity ≥ 0.7) and `HoughCircles` candidates. A hole is detected when a candidate is within `0.3·d_eq` of the expected centre, has a diameter in `[0.25, 0.8]·d_eq`, and is darker than the surrounding ring. All bounds are configurable.
  3. **CAD match (`S1`, `S2`):** oriented Chamfer score and edge IoU of CAD-warped part edges vs real edges in the part mask (S1). DINOv2 ViT-S/14 cosine similarity of the masked CAD crop vs the real crop (S2), normalised against the bare-surface similarity.
  4. **Deferred:** S3 (H-consistent SIFT matches) and S4 (reference SSIM change, escalation only). Implement only if Phase 6 shows a gap.
  5. **Decision:** `emptiness ≥ t_empty` → MISSING; else **CAD match low and hole signature present → MISSING**; else fused CAD match `≥ t_hi` → PRESENT, `≤ t_lo` → ANOMALY, otherwise UNCERTAIN. Weights and thresholds are hand-set, then fitted in Phase 6 with leave-one-case-out.
  6. **Consistency rule:** a nut PRESENT on a MISSING washer → UNCERTAIN (review).
  7. Overlays: green PRESENT, red MISSING, purple ANOMALY, yellow UNCERTAIN, grey hatch NOT_VISIBLE.
- **Files:** `vizexpert/presence/*.py`, `vizexpert/viz/overlay.py`, `tests/test_presence.py`.
- **Acceptance (without a reference photo):**
  - Case 2: Bolts_M8_1/2 **MISSING, not ANOMALY** (empty-hole case; a dedicated test, `test_case2_empty_holes_are_missing`), 6 others PRESENT.
  - TestImage: washer_1 + nut .021 MISSING.
  - TestImage3: nut .017 ANOMALY (not MISSING), washer_4 PRESENT.
  - No visible part in either BG_00 is MISSING or ANOMALY.
  - TestImage2 is a stretch target without a reference (see Section 8). With a reference, washer_1 / nut .021 must be ANOMALY.

### Phase 4: location & dimension check (PS2) (≈1.5 days)
- **Goal:** for PRESENT/UNCERTAIN parts, measure shift, scale and angle; assign `OK / SHIFTED / WRONG_SIZE`.
- **Tasks:**
  1. **Search:** edge template (CAD part edges in the warped frame) matched over a window of ±1.0·d around the expected position, scales 0.8–1.25, rotations within the symmetry period (none for washers). Chamfer-style scoring on distance-transformed real edges; sub-pixel peak.
  2. **Residual correction:** subtract the median displacement of the anchor parts (box + all PRESENT parts, robust median).
  3. **Measurements:** `dx, dy, shift_px`, `scale`, `w/h ratio`, `angle_err` (mod period), `match_conf`.
  4. **Rules (config):** SHIFTED if `shift_px > max(k_reg·RMSE, k_size·d_eq)` (`k_reg=3.0`, `k_size=0.25`); WRONG_SIZE if `|scale−1| > tol_scale` (default 0.10); low `match_conf` → UNCERTAIN.
  5. **px→mm (decision 4):** `mm_per_px = across_flats_mm / measured_across_flats_px`. The measured value is the median, over the PRESENT reference hex parts, of the `minAreaRect` short side of the real part's hexagonal region (found in step 1, refined by thresholding inside the template). Defaults: case 1 front-face hex nuts (stencils 22–26, `across_flats_mm: 16`, to be replaced by your measured value); case 2 Bolts_M8 heads (stencils 28–31, whichever are PRESENT, `across_flats_mm: 13`). `across_flats_mm` is editable in config so you can enter your measured value. Each mm value carries `"approximate": true`, with the note *"mm values are approximate and valid only for parts on the front-face plane (perspective)"* in the JSON, the CSV header comment, the overlay legend and the app.
- **Files:** `vizexpert/geometry/*.py`, `tests/test_geometry.py`.
- **Acceptance:** on BG_00 (both cases), every PRESENT part is OK (shift below threshold, scale within ±5%). On synthetic shifts > threshold (Phase 6), SHIFTED recall ≥ 0.9 and shift error < 2 px. TestImage2's measured CAD-vs-real shift for washer_1 / nut .021 is reported and agrees with the Phase 1 real-to-real measurement within 3 px.

### Phase 5: reporting, visualisation & CLI (≈1 day)
- **Tasks:**
  - `PipelineResult` → `report.json` (metadata, config, registration QA, scale + caveat, per-part records) and `report.csv` (`image, stencil, name, visible, largest_cc_px, status, emptiness, cad_match, score_edge, score_dino, score_kp, score_ref, shift_px, shift_mm, dx, dy, shift_threshold_px, scale, w_ratio, h_ratio, angle_err, match_conf`).
  - Overlays with name + status labels and a legend; CAD | Real | Result panel; per-part zoom tiles for non-OK parts.
  - Stage figures in `viz/stages.py`: preprocessing, matches, warped outlines, ROIs, score bars, search heatmaps. These are used by the notebook and the app.
  - CLI: `python run.py --cad … --real … --mask … --json … [--reference …] [--config …] --out outputs/…`, plus `--batch`.
- **Files:** `vizexpert/report/writer.py`, `vizexpert/viz/*.py`, `vizexpert/pipeline.py`, `run.py`.
- **Acceptance:** CLI runs all 5 images, < 60 s each on CPU; the report validates against its schema.

### Phase 6: evaluation (≈1 day)
- **Tasks:** run against `data/expected`, with and without the reference photo. Synthetic defect set (Section 7). Leave-one-case-out threshold fitting. Ablation (edge only / DINOv2 only / fused). Failure gallery.
- **Files:** `eval/synth_defects.py`, `eval/evaluate.py`, `outputs/eval/`.
- **Acceptance:** 100% agreement with Section 2.5 on the 4 images whose expected status is firm (BG_00 ×2, TestImage, TestImage3), CAD-only mode. TestImage2 reported honestly in both modes. Synthetic: MISSING recall ≥ 0.95 at precision ≥ 0.9; ANOMALY recall ≥ 0.85; SHIFTED recall ≥ 0.9 above threshold; **zero NOT_VISIBLE parts reported as MISSING**.

### Phase 7: notebook → Streamlit → ARCHITECTURE.md (≈1.5 days)
Built in this order. Both front ends call only `vizexpert.pipeline` and `vizexpert.viz`.
- **7a. `notebooks/pipeline_walkthrough.ipynb` (first):** one section per stage with its intermediate outputs:
  1. Load data, visibility table and coloured mask.
  2. Preprocessed images.
  3. Keypoint matches, H, QA and warped outlines.
  4. ROIs and NOT_VISIBLE list.
  5. Per-part emptiness and CAD-match scores, with decisions.
  6. Search heatmaps and shift arrows.
  7. Final overlay, panel and report table.
  8. Evaluation summary.

  Runs top to bottom on case 1 TestImage and case 2 by changing one cell.
- **7b. `app.py` Streamlit (main demo):**
  - Sidebar: choose an assembly (case 1 / case 2 presets supply CAD, mask and JSON, or upload your own), **upload a real image**, optional reference upload, threshold/tolerance controls (defaults from config) and the `across_flats_mm` input.
  - Main area: overlay, CAD | Real | Result panel, per-part status table (filterable by status) and per-part zoom.
  - **Download buttons** for `report.json` and `report.csv`.
  - Registration QA badge and the mm caveat.
  - Caches DINOv2 and CAD-side features.
- **7c. `ARCHITECTURE.md`:** Mermaid diagrams (pipeline, module/data contracts, deployment). The production extension covers:
  - synthetic training data with domain randomisation → YOLOv8-seg / Mask R-CNN
  - 6-DoF pose (PnP / FoundationPose) for true 3D position and dimensions
  - calibrated fixed station + multi-view for hidden parts
  - operator feedback → retraining
  - **unexpected-object detection (future work)**
  - latency budget

  Plus limitations. **Slides are not part of these phases**; you'll make them from `ARCHITECTURE.md` at the end.
- **Acceptance:** the notebook runs clean from a fresh kernel. `streamlit run app.py` works with an uploaded real image and downloads JSON/CSV matching the CLI output for the same input byte-for-byte (excluding timestamps). README gives setup + both entry points.

**Total: ≈9 working days.**

---

## 7. Evaluation plan

### Metrics
- Per-part status accuracy over verifiable parts, plus a confusion matrix over `OK / MISSING / SHIFTED / WRONG_SIZE / ANOMALY / UNCERTAIN`.
- MISSING and ANOMALY precision/recall/F1, especially MISSING-vs-ANOMALY confusion.
- **NOT_VISIBLE safety:** hidden parts reported as MISSING must be 0.
- Shift: median / p95 error vs injected shift; SHIFTED recall vs shift / threshold ratio.
- Size: |measured − injected scale|; WRONG_SIZE recall vs scale delta.
- Registration: edge RMSE, inlier RMSE, failure rate. Runtime per stage (CPU).
- Every metric is reported **with and without** the reference signal, and real vs synthetic results are reported separately.

### Synthetic defect generator
Applied to `BG_00.png` (both cases), using each verifiable part's warped largest-CC mask, so ground truth is exact. BG_00 is used as a reference here, which decision 5 allows.
- **Remove → MISSING:** mask + 5 px dilation, inpaint (Telea) or a patch of bare parent surface.
- **Shift → SHIFTED or not:** cut, inpaint the hole, then `seamlessClone` at offsets {0.1, 0.2, 0.3, 0.5, 0.75}·d_eq × 8 directions. The label is SHIFTED only when the offset exceeds the configured threshold, so sub-threshold shifts test false-positive control.
- **Scale → WRONG_SIZE:** {0.8, 0.9, 0.95, 1.05, 1.1, 1.2}.
- **Rotate nuts** 15°/30° → must stay OK.
- **Scribble / texture overlay → ANOMALY**, at 25–100% coverage, matching the TestImage3 style.
- **Global photometric jitter** (brightness, blur, JPEG) → no status change.
- Deterministic seed; ~22 parts × ~60 variants ≈ 1,300 samples.

---

## 8. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Registration fails on clutter (bedsheet, cushion, laptop) | Keypoints restricted to the CAD silhouette ± margin; H sanity limits; ECC refine; silhouette fallback; 3-tier gate (< 5 px pass, 5–10 px warn, > 10 px or failed sanity limits → `REGISTRATION_FAILED` rather than wrong statuses) |
| Empty bolt holes read as "occupied" → ANOMALY instead of MISSING | Hole signature in S0; dedicated case 2 acceptance test |
| Specular metal | Colour-invariant signals, CLAHE, DINOv2; emptiness judged relative to bare surface |
| Symmetric parts | Symmetry-aware angles; search window ±1·d; nut rotation informational only |
| Occlusion / mask fragments | Largest-CC rule (large margin, Section 2.3); displacement by template match; washer/nut consistency rule |
| CAD/real domain gap; extra real objects | Edges + learned features; analysis restricted to the assembly region; extra objects out of scope (future work) |
| **TestImage2 may be indistinguishable from OK without a reference.** The re-pasted stack is a real washer + nut, ~10 px off and rotated, which is normal variation for a nut; only the paste halo differs | Honest reporting: expected ANOMALY is reliably reachable with the reference signal. CAD-only, it depends on whether halo/texture artefacts lower the CAD-match score. We'll show the measured shift and scores either way and **won't tune thresholds just to pass this one image** |
| MISSING vs ANOMALY confusion (scribble on bare plate vs scribble on a part) | Emptiness and CAD-match are separate tests; synthetic scribbles at several coverages; confusion reported |
| 2D vs 3D: homography exact for one plane; mm scale only valid on the front face | Local search absorbs parallax; mm flagged approximate everywhere; 6-DoF pose path in ARCHITECTURE.md |
| Threshold overfitting to 2 cases | Synthetic set, leave-one-case-out, UNCERTAIN band, thresholds and margins published in the eval report |
| CPU runtime at 12 MP (no CUDA GPU) | Register at ¼ res then refine; full res only in ROIs; DINOv2 on ~30 crops; feature caching in Streamlit |

---

## 9. Decisions log & remaining items

| # | Decision (from you) | Where applied |
|---|---|---|
| 1 | SHIFTED iff shift > `max(k_reg·RMSE, k_size·d_eq)`, `k_reg=3`, `k_size=0.25`, configurable. Measure TestImage2 in Phase 1; if ~10 px → ANOMALY and report back | §1, §2.4–2.5, §3 decision 4, Phases 1 & 4 |
| 2 | Add ANOMALY (occupied, doesn't match CAD) vs MISSING (empty). Final statuses: OK, MISSING, SHIFTED, WRONG_SIZE, ANOMALY, NOT_VISIBLE | §1, §3 decision 3, Phase 3 |
| 3 | Visibility by rule: largest CC ≥ `max(2000 px, 0.0005·assembly)`, configurable. **Verified:** `.003` and M10 bolts checked, `side_cover` NOT_VISIBLE | §2.3, Phase 0 |
| 4 | Scale from M10 hex-nut across-flats, default 16 mm, configurable; mm marked approximate and front-face-only | Phase 4, outputs |
| 5 | Reference photo allowed only as a secondary signal and for ground truth/eval; CAD-vs-real is primary; works with no reference | §3 decisions 1 & 3, Phases 3 & 6 |
| 6 | Ignore extra objects; restrict to the registered assembly region; unexpected-object detection = future work | §3 decision 6, Phase 7c |
| 7 | Downloads approved; CPU fallback everywhere. Found: Intel Arc iGPU, no CUDA → CPU default | §4 |
| 8 | Streamlit main demo (upload → overlays, table, JSON/CSV download); notebook built first; same core modules; ARCHITECTURE.md with Mermaid; slides outside this plan | §5, Phase 7 |
| 9 | No `git init` by me | header, §5 |

| 10 | Hole signature: low CAD match + dark circular blob / Hough circle smaller than the part → MISSING; acceptance test that case 2 Bolts_M8_1/2 are MISSING, not ANOMALY | §1, §3 decision 3, Phase 3 |
| 11 | Registration gate: < 5 px target; 5–10 px pass with warning; > 10 px or failed sanity limits = REGISTRATION_FAILED | Phase 1, §8 |
| 12 | Scope tiers: MVP first, end to end; listed items are stretch | §6.0 |
| 13 | Presence signals: S0 (emptiness + hole), S1, S2 first; S3/S4 only if Phase 6 shows they're needed | §3, Phase 3 |
| 14 | Scale: case 2 Bolts_M8 heads 13 mm; case 1 front nuts 16 mm default (you'll replace it with a measured value); both configurable | Phase 4, `configs/case*.yaml` |

No open items remain.
