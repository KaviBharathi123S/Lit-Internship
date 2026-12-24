# EdgeSentinel — Week 2 Demo Runbook (5–7 Minutes)

Target duration: **5–7 minutes**  
Branch: `feat/week2-edgesentinel-pipeline` → `main`

---

## Pre-Demo Setup Checklist
1. Ensure a clean virtual environment with dependencies installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the fresh-machine checks before sharing screen:
   ```bash
   python -m src.test_environment
   pytest -v
   ```
3. Optional: generate bounding-box verification previews from the prepared dataset:
   ```bash
   python src/verify_boxes.py
   ```
4. Have screenshots ready for the PR & slides:
   - RAW vs RECOVERED bounding-box comparison (upstream `x1+x2/2` offset vs `fix_yolo_box` repair)
   - Annotated model detections (`[PENDING TEAMMATE 2 OUTPUT]`)

---

## Timed Demo Script

### 1. Goal & Repo Structure (0:00 – 1:00)
- Introduce **EdgeSentinel**: lightweight YOLOv8-based edge object detection across 25 classes (`datasets/phase1_clean/classes.txt`), targeting Raspberry Pi deployment.
- Show clean repository layout (`datasets/`, `src/`, `tests/`, `specs/`, `docs/`, `models/`).
- Highlight removal of machine-specific paths in `data.yaml` (`datasets/prepared_dataset/data.yaml` and `datasets/phase1_clean/data.yaml`).

### 2. Fresh-Machine Verification & CI (1:00 – 2:30)
- Run live (or show GitHub Actions CI run from `.github/workflows/ci.yml`):
  - `python -m src.test_environment` — validates Python version, `cv2`/`yaml`/`pytest` imports, portable YAML paths, and dataset counts.
  - `pytest -v` — verifies coordinate recovery, SHA-256 deduplication, 80/20 splitting, audit checks, and committed dataset integrity (`80` train, `20` val, `100` clean).

### 3. Dataset Recovery: RAW vs RECOVERED (2:30 – 4:15)
- Explain the upstream annotation coordinate bug (`xc_bad = x1 + x2/2, w_bad = x2`) and show `fix_yolo_box()` in `src/preprocess_and_split.py` and `src/build_phase1_clean.py`.
- Walk through the QA gate results:
  - `datasets/phase1_clean/`: **100** unique SHA-256 deduplicated labeled images + labels + `classes.txt`.
  - `datasets/prepared_dataset/`: **80** train / **20** val (`640x640`) matched pairs.
- Show side-by-side **RAW vs RECOVERED** bounding-box visualization (`[ATTACH SCREENSHOTS ONCE GENERATED]`).

### 4. Inference, `--model` CLI Override & ONNX Export (4:15 – 5:45)
- `[PENDING TEAMMATE 2 CODE]`
- Demonstrate running inference with `--model` CLI override.
- Show annotated detection outputs and `export_to_onnx` preserving sibling `.onnx` files in `models/`.
- Walk through the extra unit tests covering `--model` override and sibling `.onnx` protection.

### 5. PR Status, `specs/tasks.md` & Next Steps (5:45 – 6:30)
- Review open/merged PR into `main` with CI green checks and attached screenshots.
- Show updated `specs/tasks.md` reflecting final Week 2 completion across Teammates 1–3 and Integration Lead.
