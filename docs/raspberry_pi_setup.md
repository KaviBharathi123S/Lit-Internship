# EdgeSentinel — Raspberry Pi 5 Setup & Edge Deployment Guide

Target KPI for Phase 2 Raspberry Pi 5 deployment:
- **Throughput:** `>= 15.0 FPS`
- **Latency:** `< 65.0 ms` per frame over **500 frames**

---

## 1. System Prerequisites (Raspberry Pi 5 — 64-bit Raspberry Pi OS Bookworm)

1. Use 64-bit Raspberry Pi OS (ARM64) with active cooling (Raspberry Pi 5 Active Cooler) to prevent thermal throttling during 500-frame runs.
2. Clone the repository and enter the project root:
   ```bash
   git clone https://github.com/KaviBharathi123S/Lit-Internship.git
   cd Lit-Internship
   ```
3. Create and activate a Python virtual environment, then install runtime dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Verify the fresh environment before benchmarking:
   ```bash
   python -m src.test_environment
   pytest -v
   ```

---

## 2. ONNX Resolution & Thread Tuning (`configs/edgesentinel.yaml`)

`configs/edgesentinel.yaml` configures three ONNX variants (`320`, `416`, `640`) and CPU thread tuning (`runtime.intra_op_threads: 1, 2, 4`):
- **`models/yolov8n_416.onnx` (416×416)** is configured as the default edge balance between `320×320` (fastest, lower recall) and `640×640` (highest recall, slowest).
- **Thread-tuning finding:**
  - On a 2-physical-core / 4-vCPU x86_64 CPU (`Intel Xeon 6975P-C`), `intra_op_threads=2` outperformed `1` and `4` across all resolutions because matching `intra_op_threads` to physical cores avoids hyper-threading synchronization overhead (e.g., 416×416 achieved **59.56 FPS / 16.79 ms** at 2 threads vs **58.30 FPS / 17.15 ms** at 4 threads and **39.27 FPS / 25.46 ms** at 1 thread).
  - On **Raspberry Pi 5** (quad-core Cortex-A76, **4 physical cores, no SMT**), keep `intra_op_threads: 4` as default and sweep `[1, 2, 4]` to confirm peak throughput on-device.

Run the 500-frame ONNX benchmark on any machine:
```bash
python -m src.benchmark_onnx \
  --config configs/edgesentinel.yaml \
  --video datasets/videos/outdoor.mp4 \
  --frames 500 \
  --threads 1 2 4 \
  --output outputs/rpi5_benchmark.csv
```

To test a single model override via CLI:
```bash
python -m src.benchmark_onnx --model models/yolov8n_416.onnx --threads 4 --frames 500
```

---

## 3. NCNN Export & Raspberry Pi 5 Deployment

NCNN is optimized for ARM64 NEON SIMD on Raspberry Pi 5. Install export dependencies (`requirements-export.txt`) and export `models/yolov8n_416_ncnn_model`:

```bash
pip install -r requirements-export.txt
python -m src.export_edge_models --weights yolov8n.pt --output-dir models --imgsz 416 --format ncnn
```

Direct Ultralytics Python command:
```python
from ultralytics import YOLO
YOLO("yolov8n.pt").export(format="ncnn", imgsz=416)
```

> **Note on sibling `.onnx` safety:** Always use `src/export_edge_models.py` (`export_to_onnx` / `export_to_ncnn`) rather than exporting into `models/` directly, so sibling `.onnx` models (`yolov8n_320.onnx`, `yolov8n_416.onnx`, `yolov8n.onnx`) are never overwritten.

---

## 4. Automated One-Command Pi 5 Runbook (`scripts/deploy_rpi5.sh`)

Run the prepared deployment & 500-frame benchmark script directly on a Raspberry Pi 5:
```bash
chmod +x scripts/deploy_rpi5.sh
./scripts/deploy_rpi5.sh
```

What `scripts/deploy_rpi5.sh` performs:
1. Checks Python version and pre-run SoC temperature (`vcgencmd measure_temp`).
2. Sets up `.venv`, installs `requirements.txt`, and runs `python -m src.test_environment`.
3. Runs the 500-frame ONNX sweep (`320 / 416 / 640` × `intra_op_threads: 1, 2, 4`) and writes `outputs/rpi5_benchmark.csv`.
4. If `ultralytics` is installed, exports `models/yolov8n_416_ncnn_model` (`format="ncnn"`) and runs a 500-frame NCNN verification pass.
5. Prints post-benchmark SoC temperature to check for thermal throttling.

**Hardware status:** No physical Raspberry Pi 5 was connected during Week 2 CI verification; `outputs/rpi5_benchmark.csv` will be populated once `scripts/deploy_rpi5.sh` is executed on a Pi 5 unit.
