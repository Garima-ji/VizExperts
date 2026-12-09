| | v1 | v2 |
|---|---|---|
| **1. Provided images (tuning set)** | | |
| parts agreeing, CAD-only | 64/64 | 64/64 |
| parts agreeing, with reference | 42/42 | 42/42 |
| **2. Synthetic held-out (seed 2027)** | | |
| samples / registration failed | 200 / 0 | 200 / 0 |
| MISSING recall, exact / any defect (CAD-only) | 46/63 (0.73) / 63/63 (1.00) | 51/63 (0.81) / 63/63 (1.00) |
| MISSING precision (CAD-only) | 46/47 (0.98) | 51/53 (0.96) |
| ANOMALY recall, exact / any defect (CAD-only) | 0/24 (0.00) / 0/24 (0.00) | 0/24 (0.00) / 6/24 (0.25) |
| ANOMALY precision (CAD-only) | 0/32 (0.00) | 0/19 (0.00) |
| SHIFTED recall, exact / any defect (CAD-only) | 19/34 (0.56) / 22/34 (0.65) | 21/34 (0.62) / 23/34 (0.68) |
| SHIFTED precision (CAD-only) | 19/19 (1.00) | 21/23 (0.91) |
| WRONG_SIZE recall, exact / any defect (CAD-only) | 1/7 (0.14) / 3/7 (0.43) | 1/7 (0.14) / 4/7 (0.57) |
| WRONG_SIZE precision (CAD-only) | 1/1 (1.00) | 1/2 (0.50) |
| OK parts flagged (CAD-only) | 34/1852 | 49/1852 |
| MISSING recall, exact / any defect (with ref (case 1)) | 27/44 (0.61) / 44/44 (1.00) | 32/44 (0.73) / 44/44 (1.00) |
| MISSING precision (with ref (case 1)) | 27/28 (0.96) | 32/33 (0.97) |
| ANOMALY recall, exact / any defect (with ref (case 1)) | 2/9 (0.22) / 2/9 (0.22) | 2/9 (0.22) / 7/9 (0.78) |
| ANOMALY precision (with ref (case 1)) | 2/71 (0.03) | 2/37 (0.05) |
| SHIFTED recall, exact / any defect (with ref (case 1)) | 0/22 (0.00) / 22/22 (1.00) | 21/22 (0.95) / 22/22 (1.00) |
| SHIFTED precision (with ref (case 1)) | - | 21/23 (0.91) |
| WRONG_SIZE recall, exact / any defect (with ref (case 1)) | 1/7 (0.14) / 7/7 (1.00) | 1/7 (0.14) / 7/7 (1.00) |
| WRONG_SIZE precision (with ref (case 1)) | 1/1 (1.00) | 1/2 (0.50) |
| OK parts flagged (with ref (case 1)) | 40/1310 | 51/1310 |
| non-defect variants: OK parts flagged (CAD-only) | 0.0541 | 0.059 |
| lighting: images with a false alarm (CAD-only) | 0.048 | 0.19 |
| blur: images with a false alarm (CAD-only) | 0.375 | 0.375 |
| jpeg: images with a false alarm (CAD-only) | 0.684 | 0.737 |
| rotate180: images with a false alarm (CAD-only) | 0.0 | 0.0 |
| shift_sub: images with a false alarm (CAD-only) | 0.0 | 0.0 |
| NOT_VISIBLE reported as MISSING | 0 | 0 |
| WRONG_SIZE, scale up (s > 1) (CAD-only) | exact 0/3, any defect 0/3 | exact 0/3, any defect 1/3 |
| WRONG_SIZE, scale down (s < 1) (CAD-only) | exact 1/4, any defect 3/4 | exact 1/4, any defect 3/4 |
| shift error vs applied, median / p90 px | 7.5 / 30.3 | 6.9 / 30.3 |
| AUC S0 emptiness (MISSING) | 0.9999 | 0.9999 |
| AUC S1 edge match (ANOMALY, low = defect) | 0.1726 | 0.1726 |
| AUC S2 peer appearance (ANOMALY, low = defect) | 0.9451 | 0.9753 |
| AUC S4 reference change (MISSING/ANOMALY) | 0.99 | 0.9902 |
| AUC shift / threshold (SHIFTED) | 0.9975 | 0.9973 |
| AUC |scale-1| / tolerance (WRONG_SIZE) | 0.7624 | 0.645 |
| **3. New real photos** | none provided (add data/new_photos/<case>/) | none provided (add data/new_photos/<case>/) |
