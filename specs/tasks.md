# EdgeSentinel Week 2 — Task Tracker

Branch: `feat/week2-edge-benchmark` (integrating `feature/week2-webcam-video-qa` + `feat/week2-edgesentinel-pipeline`) → `main`

## Teammate 1 — Dataset Recovery, Validation & Preparation (`mahalakshmi342006`)
- [x] Raw dataset audit script (`src/audit_dataset.py`)
- [x] Recover corrupted YOLO bounding boxes (`fix_yolo_box`), resize to `640x640`, and create 80/20 split (`src/preprocess_and_split.py`, `datasets/prepared_dataset/`)
- [x] SHA-256 deduplication and clean dataset QA gate (`src/build_phase1_clean.py`, `datasets/phase1_clean/` with 100 unique labeled images, `data.yaml`, `classes.txt`)
- [x] Bounding-box preview verification script (`src/verify_boxes.py`)
- [x] Populate `docs/dataset_validation.md` with RAW vs RECOVERED metrics (`906/1,118` raw out-of-bounds → `0/1,020` clean) and visual comparison (`docs/images/raw_vs_recovered_comparison.png`)

## Teammate 2 — Model Inference, Webcam/Video QA & ONNX Export (`lakshanadevi70`)
- [x] Export baseline ONNX artifacts (`models/yolov8n.onnx`, `src/lakshana/export_onnx.py`) and sample video (`datasets/videos/outdoor.mp4`)
- [x] Implement video & webcam detection pipelines (`src/lakshana/video_detection.py`, `src/lakshana/webcam_detection.py`)
- [x] Document M3/Week 2 testing reports (`docs/M3_TEST_REPORT.md`, `docs/week2_testing_report.md`, `docs/EdgeSentinel_Annotation_Guide.md`)

## Teammate 3 — Performance, Optimization & Edge Prep (`Stewartsson`)
- [x] Export genuine `320×320` (`models/yolov8n_320.onnx`) and `416×416` (`models/yolov8n_416.onnx`) ONNX models safely without overwriting siblings (`src/export_edge_models.py`)
- [x] Add `configs/edgesentinel.yaml` with `runtime.intra_op_threads: [1, 2, 4]` and Phase 2 KPIs (`>= 15 FPS`, `< 65 ms`)
- [x] Run 500-frame ONNX Runtime CPU benchmark (`src/benchmark_onnx.py`) comparing `320 / 416 / 640` × `threads 1, 2, 4` (`outputs/benchmark.csv`) and validation recall (`outputs/val_metrics.csv`)
- [x] Verify `model.export(format="ncnn")` for 416×416 (`outputs/ncnn_benchmark.csv`) and prepare Raspberry Pi 5 script (`scripts/deploy_rpi5.sh`)
- [x] Document 320 / 416 / 640, thread tuning, and NCNN/RPi5 setup in `docs/raspberry_pi_setup.md` and `docs/testing_report.md`
- [ ] *(Hardware-dependent)* Run `scripts/deploy_rpi5.sh` on physical Raspberry Pi 5 hardware to populate `outputs/rpi5_benchmark.csv`

## Integration, CI & Demo Prep
- [x] Fresh-machine environment verifier (`src/test_environment.py`), `requirements.txt`, `pytest.ini`, and `.gitignore`
- [x] Unit and dataset/model integrity tests (`tests/test_dataset_pipeline.py`, `tests/test_environment.py`, `tests/test_edge_optimization.py`) covering `--model` CLI override, sibling `.onnx` protection, and model shape checks
- [x] GitHub Actions CI (`.github/workflows/ci.yml`), benchmark workflow (`.github/workflows/edge_benchmark.yml`), and visual generator (`.github/workflows/generate_visuals.yml`)
- [x] Complete `specs/spec.md`, `specs/plan.md`, `README.md`, and `docs/week2_demo_notes.md`
- [x] Generate RAW vs RECOVERED and 320/416/640 detection visual comparisons (`docs/images/`) and merge PR into `main`

---

# EdgeSentinel Week 4 — Zone Detection & Event Integration

Branch: `feat/week4-m5-event-receiver` → `main`

- [ ] **M1 (Event Integration):** Design event pipeline wiring detection + zone output to `POST /events`
- [ ] **M2 (Dataset & Testing):** Collect zone-related images/videos and positive/negative test scenarios
- [ ] **M3 (Detection Processing):** Extract bounding boxes, class names, confidence scores, and anchor coordinates
- [ ] **M4 (Zone Detection):** Implement polygon drawing and point-in-polygon zone entry detection
- [x] **M5 (Backend Development — `Stewartsson`):** Define JSON event schema (`schemas/zone_event.schema.json`, `src/backend/schemas.py`), build FastAPI event receiver (`src/backend/app.py`, `src/backend/storage.py`), document API (`docs/week4_event_api.md`), and add tests (`tests/test_event_receiver.py`)
