# EdgeSentinel — Dataset Validation & Recovery Report

## 1. Upstream Coordinate Bug & Recovery Formula

The original `lit.zip` annotations (`101` label files, `1,118` boxes) were generated with a bounding-box encoding bug that wrote `(x1 + x2/2, y1 + y2/2, x2, y2)` instead of normalized YOLO `(xc, yc, w, h)`. As a result, **`906` of `1,118` boxes (`81.0%`)** fell outside valid `[0.0, 1.0]` bounds (for example `yc = 1.402` or `xc = 1.320` in `image_000002.txt`).

`fix_yolo_box()` in [`src/build_phase1_clean.py`](../src/build_phase1_clean.py) and [`src/preprocess_and_split.py`](../src/preprocess_and_split.py) inverts the mistake:

```text
x2 = w_bad,   x1 = xc_bad - w_bad / 2
y2 = h_bad,   y1 = yc_bad - h_bad / 2
xc = (x1 + x2) / 2,  yc = (y1 + y2) / 2,  w = x2 - x1,  h = y2 - y1
```

![RAW vs RECOVERED Bounding Boxes](images/raw_vs_recovered_comparison.png)

---

## 2. RAW vs RECOVERED Validation Metrics

| Metric | RAW (`e3c1857:Datasets/labels/`) | RECOVERED (`datasets/phase1_clean/`) | Prepared Split (`datasets/prepared_dataset/`) |
|---|---:|---:|---:|
| Label files | 101 | 100 (SHA-256 deduplicated) | 80 train / 20 val |
| Matched image/label pairs | 100 (1 unlabeled image skipped) | 100 (`0` mismatches on `.jpg` pairs) | 100 (`0` mismatches) |
| Total bounding boxes | 1,118 | 1,020 | 1,020 (`193` val GT boxes) |
| Out-of-bounds boxes | **906 (81.0%)** | **0 (0.0%)** | **0 (0.0%)** |
| Image resolution | Variable | Original deduplicated | `640×640` |
| Portable `data.yaml` path | Hardcoded desktop paths | `datasets/phase1_clean` | `datasets/prepared_dataset` |

> **Note:** `datasets/phase1_clean/images/test.png` was added separately on `feature/week2-webcam-video-qa` as a manual test image without a corresponding `.txt` label; all `100` `.jpg` dataset pairs match 1:1.

---

## 3. Class Distribution (`datasets/phase1_clean/`, 25 Defined Classes / 23 Active)

| Class ID | Class Name | Boxes | Class ID | Class Name | Boxes |
|---:|---|---:|---:|---|---:|
| 0 | `person` | 547 | 13 | `dog` | 3 |
| 1 | `bicycle` | 124 | 14 | `horse` | 3 |
| 2 | `car` | 165 | 15 | `cow` | 0 |
| 3 | `motorcycle` | 13 | 16 | `elephant` | 3 |
| 4 | `airplane` | 2 | 17 | `bottle` | 1 |
| 5 | `bus` | 12 | 18 | `cup` | 19 |
| 6 | `train` | 3 | 19 | `bowl` | 1 |
| 7 | `truck` | 18 | 20 | `pizza` | 2 |
| 8 | `traffic light` | 37 | 21 | `cake` | 1 |
| 9 | `stop sign` | 0 | 22 | `chair` | 36 |
| 10 | `bench` | 9 | 23 | `couch` | 4 |
| 11 | `bird` | 9 | 24 | `potted plant` | 5 |
| 12 | `cat` | 3 | — | **Total** | **1,020** |

---

## 4. Verification Commands

- Audit the clean dataset: `python src/audit_dataset.py`
- Rebuild clean deduplicated dataset: `python src/build_phase1_clean.py`
- Rebuild 640×640 80/20 split: `python src/preprocess_and_split.py`
- Render box verification previews: `python src/verify_boxes.py`
- Automated CI validation: `python -m src.test_environment` and `pytest -v` (enforced by [`tests/test_environment.py`](../tests/test_environment.py) and [`tests/test_dataset_pipeline.py`](../tests/test_dataset_pipeline.py)).
