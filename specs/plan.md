# EdgeSentinel — Implementation & Verification Plan

## 1. Architecture & Module Layout
- **`configs/edgesentinel.yaml`**: Central configuration for `320 / 416 / 640` ONNX variants, `runtime.intra_op_threads` sweep (`[1, 2, 4]`), 500-frame benchmark video, and Phase 2 KPIs (`>= 15.0 FPS`, `< 65.0 ms`).
- **`src/` (Core Pipeline & Optimization)**:
  - Dataset recovery & validation: `audit_dataset.py`, `build_phase1_clean.py`, `preprocess_and_split.py`, `verify_boxes.py`
  - Environment verification: `test_environment.py`
  - Safe model export: `export_edge_models.py` (`export_to_onnx`, `export_to_ncnn` using isolated temp directories)
  - Benchmarking & recall evaluation: `benchmark_onnx.py` (`create_onnx_session`, `benchmark_variant`, `evaluate_val_recall`, `postprocess_yolov8`)
  - Visualization generator: `generate_visuals.py`
- **`src/lakshana/`**: Video, webcam, and baseline YOLO QA scripts (`video_detection.py`, `webcam_detection.py`, `export_onnx.py`, `test_yolo.py`, `test_webcam.py`, `verify_image_label_pairs.py`).
- **`scripts/deploy_rpi5.sh`**: Automated Raspberry Pi 5 venv setup, environment check, 500-frame ONNX sweep (`outputs/rpi5_benchmark.csv`), NCNN export/verification, and SoC thermal readout.
- **`tests/` & `.github/workflows/`**:
  - `tests/test_dataset_pipeline.py`, `tests/test_environment.py`, `tests/test_edge_optimization.py`
  - `.github/workflows/ci.yml` (`python -m src.test_environment` + `pytest -v`)
  - `.github/workflows/edge_benchmark.yml` (reproducible ONNX/NCNN export & 500-frame CPU benchmark)
  - `.github/workflows/generate_visuals.yml` (automated screenshot generation)

## 2. Verification Gates
1. **Fresh-machine gate:** `pip install -r requirements.txt && python -m src.test_environment` passes all checks (`16/16`).
2. **Test suite gate:** `pytest -v` passes all unit, dataset integrity, CLI override (`--model`), sibling-safety (`export_to_onnx`), and model-resolution assertions (`19/19`).
3. **Benchmark gate:** `outputs/benchmark.csv`, `outputs/val_metrics.csv`, and `outputs/ncnn_benchmark.csv` capture real 500-frame metrics across `320 / 416 / 640` and `intra_op_threads: 1, 2, 4`.
4. **Hardware follow-up (Phase 2 on-device):** Execute `./scripts/deploy_rpi5.sh` on physical Raspberry Pi 5 hardware to record `outputs/rpi5_benchmark.csv`.
