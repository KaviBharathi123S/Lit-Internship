# EdgeSentinel — Week 2 Demo Runbook (5–7 Minutes)

Target duration: **5–7 minutes**  
Branch: `feat/week2-edge-benchmark` → `main`

---

## Pre-Demo Setup Checklist
1. Install runtime dependencies in a clean virtual environment:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the fresh-machine checks before sharing screen:
   ```bash
   python -m src.test_environment
   pytest -v
   ```
3. Keep measured benchmark logs and reports open for walkthrough:
   - `outputs/benchmark.csv` & `outputs/val_metrics.csv`
   - `docs/testing_report.md` & `docs/raspberry_pi_setup.md`
   - `runs/video_qa/outdoor_annotated.mp4` and `datasets/preview_verified/`

---

## Timed Demo Script

### 1. Goal & Repo Structure (0:00 – 1:00)
- Introduce **EdgeSentinel**: lightweight YOLOv8 edge detection across 25 target classes (`datasets/phase1_clean/classes.txt`), bridging CPU benchmarks toward the Phase 2 Raspberry Pi 5 KPI (`>= 15 FPS`, `< 65 ms` over 500 frames).
- Show clean repository layout (`configs/edgesentinel.yaml`, `datasets/`, `models/`, `src/`, `scripts/deploy_rpi5.sh`, `tests/`, `docs/`).

### 2. Fresh-Machine Verification & CI (1:00 – 2:00)
- Show `python -m src.test_environment` and `pytest -v` (or GitHub Actions `EdgeSentinel CI` run).
- Highlight portable relative paths in `data.yaml` and automated checks preventing hardcoded paths or wrong-resolution `.onnx` exports.

### 3. Dataset Recovery: RAW vs RECOVERED (2:00 – 3:15)
- Explain the upstream bounding-box bug (`xc_bad = x1 + x2/2, w_bad = x2`) fixed by `fix_yolo_box()` in `src/preprocess_and_split.py` and `src/build_phase1_clean.py`.
- Show `datasets/phase1_clean/` (100 deduplicated images/labels, `0` out-of-bounds boxes down from `906/1,118` raw) and `datasets/prepared_dataset/` (80 train / 20 val), plus `docs/images/raw_vs_recovered_comparison.png` and `docs/dataset_validation.md`.

### 4. Performance, 416×416 Trade-Off, Thread Tuning & Edge Prep (3:15 – 5:30)
- Explain fixing `models/yolov8n_320.onnx` (which previously contained a 640×640 graph) and exporting genuine `models/yolov8n_416.onnx` safely via `src/export_edge_models.py` (without clobbering sibling `.onnx` files).
- Present the measured 500-frame comparison (`datasets/videos/outdoor.mp4`, x86_64 CPU) from `outputs/benchmark.csv` and `outputs/val_metrics.csv`:
  - **320×320 (`yolov8n_320.onnx`):** `99.43 FPS` (`10.06 ms`) at 2 threads, recall `0.3005` (`58/193` TP)
  - **416×416 (`yolov8n_416.onnx`, default):** **`59.56 FPS` (`16.79 ms`)** at 2 threads, recall **`0.3782`** (`73/193` TP, precision `0.6460`) — recovers 91.25% of 640's true positives at **2.24×** 640's speed
  - **640×640 (`yolov8n.onnx`):** `26.60 FPS` (`37.59 ms`) at 2 threads, recall `0.4145` (`80/193` TP)
- Highlight **thread tuning (`runtime.intra_op_threads: 1, 2, 4`):** matching physical core count (`2` threads on 2-core/4-vCPU CPU) beats both `1` and `4` threads (`59.56` vs `39.27` and `58.30 FPS` at 416).
- Show `--model` CLI override (`python -m src.benchmark_onnx --model models/yolov8n_416.onnx --threads 2 --frames 500`), `docs/images/resolution_detections_comparison.png` (`7` vs `12` vs `16` detections), verified NCNN 416 export (`47.23 FPS` in `outputs/ncnn_benchmark.csv`), and `scripts/deploy_rpi5.sh` ready for `outputs/rpi5_benchmark.csv`.

### 5. PR Status & Next Steps (5:30 – 6:30)
- Review `specs/tasks.md` and `docs/testing_report.md`.
- Next step: run `./scripts/deploy_rpi5.sh` once Raspberry Pi 5 hardware is available and merge the final Week 2 PR into `main`.
