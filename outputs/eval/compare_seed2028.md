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
