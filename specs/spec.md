# EdgeSentinel — System Specification

## 1. Overview
**EdgeSentinel** is a lightweight YOLOv8 computer-vision pipeline designed for multi-class object detection across **25 target classes** (`person`, `bicycle`, `car`, `motorcycle`, `airplane`, `bus`, `train`, `truck`, `traffic light`, `stop sign`, `bench`, `bird`, `cat`, `dog`, `horse`, `cow`, `elephant`, `bottle`, `cup`, `bowl`, `pizza`, `cake`, `chair`, `couch`, `potted plant`), targeting edge deployment on **Raspberry Pi 5**.

## 2. Phase Scope & Functional Requirements
1. **Phase 1 — Dataset Audit, Recovery & Splitting**
   - Audit raw image/label pairs and normalized YOLO coordinates (`src/audit_dataset.py`).
   - Deduplicate images via SHA-256 and invert upstream coordinate-conversion offsets (`fix_yolo_box`) into valid normalized `[0.0, 1.0]` labels (`src/build_phase1_clean.py`).
   - Resize and split recovered data deterministically (`80/20`, `640×640`) with portable repo-relative `data.yaml` paths (`src/preprocess_and_split.py`) and visual box verification (`src/verify_boxes.py`).
2. **Phase 2 — Edge Inference, Model Export & Optimization**
   - Support sibling-safe ONNX (`320×320`, `416×416`, `640×640`) and NCNN (`416×416`) export (`src/export_edge_models.py`).
   - Provide configurable ONNX Runtime CPU benchmarking with `intra_op_threads` tuning (`1, 2, 4`) and CLI overrides (`--model`, `--imgsz`, `--threads`, `--frames`, `--output`) via `configs/edgesentinel.yaml` and `src/benchmark_onnx.py`.
   - Maintain video/webcam QA tools (`src/lakshana/video_detection.py`, `src/lakshana/webcam_detection.py`) and one-command Raspberry Pi 5 deployment (`scripts/deploy_rpi5.sh`).
3. **Verification & Portability**
   - Pass fresh-machine setup checks (`python -m src.test_environment`) and unit/integration tests (`pytest -v`) via GitHub Actions CI.
   - Prohibit hardcoded machine-specific paths in repository configs and `data.yaml` files.

## 3. Target Performance KPIs (Phase 2 Edge Target)
- **Throughput:** `>= 15.0 FPS` over **500 frames**
- **Latency:** `< 65.0 ms` average per frame over **500 frames**
- **Recommended default variant:** `models/yolov8n_416.onnx` (`416×416`), balancing speed (`59.56 FPS` / `16.79 ms` at 2 threads on x86_64 CPU) and validation recall (`0.3782`, `91.25%` of 640's true positives).
