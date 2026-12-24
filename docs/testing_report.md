# EdgeSentinel — Performance, Thread Tuning & Edge Optimization Testing Report

## 1. Objective & KPI Target
Bridge CPU inference performance toward the Phase 2 Raspberry Pi 5 KPI:
- **Throughput:** `>= 15.0 FPS`
- **Latency:** `< 65.0 ms` per frame over **500 frames**

---

## 2. Test Environment & Methodology
- **Benchmark script:** `src/benchmark_onnx.py` (direct `onnxruntime.InferenceSession` with `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, explicit `intra_op_num_threads` tuning, letterbox preprocessing, and OpenCV NMS postprocessing)
- **Config file:** `configs/edgesentinel.yaml`
- **Video benchmark input:** `datasets/videos/outdoor.mp4` (`500` measured frames after `10` warmup frames; `conf=0.25`, `iou=0.45`)
- **Validation recall input:** `datasets/prepared_dataset/images/val` (`20` images, `193` ground-truth boxes across 25 classes, class-name-matched at `IoU >= 0.50`)
- **Measured CPU hardware (`outputs/runner_cpu.txt`):** `Intel(R) Xeon(R) 6975P-C` (`x86_64`, 2 physical cores / 4 vCPUs, Ubuntu 26.04.1 LTS, Python 3.11.18, `onnxruntime`, `opencv-python-headless`)

### Important Defect Caught & Fixed During Benchmarking
During initial benchmarking, `models/yolov8n_320.onnx` (from the earlier `feature/week2-webcam-video-qa` commit) reported an ONNX input tensor shape of `[1, 3, 640, 640]` (`12.23 MB`, identical `205` detections and `0.4145` recall as `models/yolov8n.onnx`), because `src/lakshana/export_onnx.py` had picked up a stale `640x640` `yolov8n.onnx` artifact.
We resolved this via `src/export_edge_models.py` (isolated temp directory export that protects sibling `.onnx` files), re-exported genuine `320×320` (`models/yolov8n_320.onnx`) and `416×416` (`models/yolov8n_416.onnx`) models, and added an automated resolution assertion in `tests/test_edge_optimization.py`.

---

## 3. Resolution Comparison (`320` vs `416` vs `640`) & Thread Tuning (`1, 2, 4`)

### 3.1 Measured 500-Frame ONNX Runtime Logs (`outputs/benchmark.csv`)

| Model | Input Size | Model Size (MB) | `intra_op_threads` | Avg Latency (ms) | Infer-Only (ms) | P50 (ms) | P95 (ms) | FPS | Detections (500 frames) | KPI (`>=15 FPS`, `<65 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `yolov8n_320` | 320×320 | 12.11 | 1 | 15.44 | 14.56 | 15.42 | 15.92 | 64.78 | 133 | Pass |
| `yolov8n_320` | 320×320 | 12.11 | **2** | **10.06** | **9.22** | **10.00** | **10.46** | **99.43** | 133 | Pass |
| `yolov8n_320` | 320×320 | 12.11 | 4 | 10.13 | 9.28 | 9.99 | 10.68 | 98.72 | 133 | Pass |
| `yolov8n_416` | 416×416 | 12.14 | 1 | 25.46 | 23.94 | 25.37 | 26.11 | 39.27 | 162 | Pass |
| `yolov8n_416` | 416×416 | 12.14 | **2** | **16.79** | **15.30** | **16.78** | **17.26** | **59.56** | 162 | Pass |
| `yolov8n_416` | 416×416 | 12.14 | 4 | 17.15 | 15.52 | 17.03 | 17.70 | 58.30 | 162 | Pass |
| `yolov8n_640` | 640×640 | 12.23 | 1 | 61.73 | 58.47 | 61.62 | 62.72 | 16.20 | 205 | Pass |
| `yolov8n_640` | 640×640 | 12.23 | **2** | **37.59** | **34.31** | **37.48** | **38.37** | **26.60** | 205 | Pass |
| `yolov8n_640` | 640×640 | 12.23 | 4 | 39.72 | 36.00 | 39.49 | 42.49 | 25.18 | 205 | Pass |

### 3.2 Accuracy / Recall Comparison on `datasets/prepared_dataset/images/val` (`outputs/val_metrics.csv`)

| Model | Input Size | GT Boxes | Matched Predictions | True Positives (`IoU>=0.50`) | Precision | Recall | Best Measured FPS (ONNX, 2 threads) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n_320` | 320×320 | 193 | 92 | 58 | 0.6304 | 0.3005 | 99.43 FPS |
| `yolov8n_416` | 416×416 | 193 | 113 | **73** | **0.6460** | **0.3782** | **59.56 FPS** |
| `yolov8n_640` | 640×640 | 193 | 136 | 80 | 0.5882 | 0.4145 | 26.60 FPS |

![320 vs 416 vs 640 Detections](images/resolution_detections_comparison.png)

### 3.3 NCNN 416×416 & Raspberry Pi 5 Summary (`outputs/ncnn_benchmark.csv`)

| Target / Backend | Model | Input Size | Frames | Avg Latency (ms) | FPS | Detections | Source Log |
|---|---|---:|---:|---:|---:|---:|---|
| x86_64 Linux CPU (`onnxruntime`, 2 threads) | `yolov8n_416.onnx` | 416×416 | 500 | 16.79 | 59.56 | 162 | `outputs/benchmark.csv` |
| x86_64 Linux CPU (`ultralytics` NCNN) | `yolov8n_416_ncnn_model` | 416×416 | 500 | 21.17 | 47.23 | 180 | `outputs/ncnn_benchmark.csv` |
| Raspberry Pi 5 (ARM64 Cortex-A76) | `yolov8n_416.onnx` / NCNN | 416×416 | 500 | *Pending RPi 5 hardware* | *Pending* | *Pending* | `outputs/rpi5_benchmark.csv` (`scripts/deploy_rpi5.sh`) |

---

## 4. Key Findings & Recommendations
1. **`416×416` (`models/yolov8n_416.onnx`) is the recommended default for EdgeSentinel:**
   - Delivers **+25.9% higher validation recall** (`0.3782` vs `0.3005`, `73` vs `58` true positives) and highest precision (`0.6460`) over `320×320`.
   - Retains **91.25% of `640×640`'s recall** (`73/80` true positives) while running **2.24× faster** (`59.56 FPS` / `16.79 ms` vs `26.60 FPS` / `37.59 ms` at 2 threads).
   - On `outdoor.mp4` (500 frames), `416×416` captures `162` detections vs `133` (`320`) and `205` (`640`).
2. **Thread Tuning (`runtime.intra_op_threads`):**
   - Increasing `intra_op_threads` from `1` → `2` delivered a **+51.7% to +64.2% FPS jump** across all three resolutions (`416`: `39.27` → `59.56 FPS`).
   - Increasing further from `2` → `4` on a 2-physical-core / 4-vCPU hyper-threaded CPU slightly **reduced** throughput (`59.56` → `58.30 FPS` at 416; `26.60` → `25.18 FPS` at 640) and increased P95 tail latency due to SMT contention.
   - **Rule of thumb:** Set `intra_op_threads` equal to **physical CPU cores** (`2` on 2-core SMT laptops/VMs; `4` on Raspberry Pi 5's 4 physical Cortex-A76 cores).
3. **NCNN Export & Raspberry Pi 5 Readiness:**
   - `model.export(format="ncnn", imgsz=416)` is verified end-to-end via `src/export_edge_models.py` and benchmarked over 500 frames (`47.23 FPS` on x86_64).
   - Physical Raspberry Pi 5 execution is packaged in `scripts/deploy_rpi5.sh` to generate `outputs/rpi5_benchmark.csv` once run on Pi 5 hardware.
