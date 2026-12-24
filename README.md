# EdgeSentinel

Lightweight YOLOv8 object detection and edge optimization pipeline targeting **Raspberry Pi 5** (`>= 15 FPS`, `< 65 ms` latency over 500 frames) across 25 target classes.

---

## Project Structure

```text
EdgeSentinel/
├── .github/workflows/        # CI, benchmark/export, and visual comparison workflows
├── configs/
│   ├── config.yaml           # Legacy baseline config
│   └── edgesentinel.yaml     # Model variants (320/416/640), thread sweep (1/2/4), KPIs
├── datasets/
│   ├── phase1_clean/         # 100 SHA-256 deduplicated images, labels, data.yaml, classes.txt
│   ├── prepared_dataset/     # 640x640 80/20 train/val split (80 train, 20 val)
│   ├── phase1_test/          # Phase 1 test directory placeholders
│   └── videos/outdoor.mp4    # 647-frame benchmark/QA video
├── docs/
│   ├── dataset_validation.md # RAW vs RECOVERED audit & box repair metrics
│   ├── testing_report.md     # 320/416/640 + thread-tuning + NCNN benchmark report
│   ├── raspberry_pi_setup.md # Raspberry Pi 5 setup & deployment guide
│   ├── week2_demo_notes.md   # 5–7 minute Week 2 demo runbook
│   └── images/               # RAW vs RECOVERED and 320/416/640 visual comparisons
├── models/
│   ├── yolov8n_320.onnx      # 320x320 ONNX (12.11 MB)
│   ├── yolov8n_416.onnx      # 416x416 ONNX (12.14 MB, recommended edge default)
│   └── yolov8n.onnx          # 640x640 ONNX (12.23 MB)
├── outputs/                  # Measured benchmark CSVs & runner CPU info
├── scripts/deploy_rpi5.sh    # Automated Raspberry Pi 5 benchmark & NCNN script
├── specs/                    # spec.md, plan.md, tasks.md
├── src/                      # Dataset prep, environment check, ONNX/NCNN export & benchmark
└── tests/                    # Automated pytest suite (19 tests)
```

---

## Quickstart (Fresh Machine)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.test_environment
pytest -v
```

---

## Usage

- **Run 500-frame ONNX benchmark across `320 / 416 / 640` and `intra_op_threads: 1, 2, 4`:**
  ```bash
  python -m src.benchmark_onnx --config configs/edgesentinel.yaml
  ```
- **Override a single model & thread count via CLI:**
  ```bash
  python -m src.benchmark_onnx --model models/yolov8n_416.onnx --threads 2 --frames 500
  ```
- **Export ONNX and NCNN safely without overwriting sibling `.onnx` files:**
  ```bash
  pip install -r requirements-export.txt
  python -m src.export_edge_models --weights yolov8n.pt --output-dir models --imgsz 416 --format both
  ```
- **Deploy & benchmark on Raspberry Pi 5:**
  ```bash
  chmod +x scripts/deploy_rpi5.sh
  ./scripts/deploy_rpi5.sh
  ```

---

## Measured Week 2 Summary (x86_64 CPU, 500 Frames)

| Model | Resolution | Best Thread Setting | Avg Latency | Throughput | Val Recall (`IoU>=0.50`) |
|---|---:|---:|---:|---:|---:|
| `yolov8n_320.onnx` | 320×320 | 2 threads | 10.06 ms | 99.43 FPS | 0.3005 (58/193 TP) |
| **`yolov8n_416.onnx`** | **416×416** | **2 threads** | **16.79 ms** | **59.56 FPS** | **0.3782 (73/193 TP)** |
| `yolov8n.onnx` | 640×640 | 2 threads | 37.59 ms | 26.60 FPS | 0.4145 (80/193 TP) |

See [`docs/testing_report.md`](docs/testing_report.md) and [`docs/dataset_validation.md`](docs/dataset_validation.md) for full logs and visual comparisons.
