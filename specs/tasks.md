# EdgeSentinel Week 2 — Task Tracker

Branch: `feat/week2-edgesentinel-pipeline` → `main`

## Teammate 1 — Dataset Recovery, Validation & Preparation (`mahalakshmi342006`)
- [x] Raw dataset audit script (`src/audit_dataset.py`)
- [x] Recover corrupted YOLO bounding boxes (`fix_yolo_box`), resize to `640x640`, and create 80/20 split (`src/preprocess_and_split.py`, `datasets/prepared_dataset/`)
- [x] SHA-256 deduplication and clean dataset QA gate (`src/build_phase1_clean.py`, `datasets/phase1_clean/` with 100 unique labeled images, `data.yaml`, `classes.txt`)
- [x] Bounding-box preview verification script (`src/verify_boxes.py`)
- [ ] Populate `docs/dataset_validation.md` with RAW vs RECOVERED metrics and visual comparisons

## Teammate 2 — Model Inference, CLI & ONNX Export
- [ ] Implement model loading/inference entrypoint with `--model` CLI override
- [ ] Implement `export_to_onnx` helper (preserving sibling `.onnx` files)
- [ ] Generate annotated detection outputs and document Raspberry Pi setup in `docs/raspberry_pi_setup.md`

## Teammate 3 — Architecture Specs, Integration & Baseline Tests
- [ ] Complete `specs/spec.md`, `specs/plan.md`, and `README.md`
- [ ] Add baseline pipeline/inference unit tests in `tests/` and update `requirements.txt` if model packages (e.g. `ultralytics`, `onnxruntime`) are introduced

## Week 2 Integration, Code Review & Demo Lead (`Stewartsson`)
- [x] Organize & push `datasets/prepared_dataset/`, `datasets/phase1_clean/`, and dataset scripts (`c47ba34`, `03c48d8`)
- [x] Create `feat/week2-edgesentinel-pipeline` with `.gitignore`, `requirements.txt`, `pytest.ini`, and `src/test_environment.py`
- [x] Add automated tests (`tests/test_dataset_pipeline.py`, `tests/test_environment.py`) and GitHub Actions CI (`.github/workflows/ci.yml`)
- [x] Draft 5–7 minute Week 2 demo runbook (`docs/week2_demo_notes.md`)
- [ ] Pull/integrate Teammates 2 & 3 changes onto `feat/week2-edgesentinel-pipeline` and verify `python -m src.test_environment` + `pytest -v` on a fresh machine
- [ ] Add 2–3 extra tests covering `--model` CLI override and `export_to_onnx` not overwriting sibling `.onnx` files
- [ ] Open PR into `main` with screenshots of RAW vs RECOVERED dataset visualizations and annotated detections, pass CI, and merge into `main`
