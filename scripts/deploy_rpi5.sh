#!/usr/bin/env bash
set -euo pipefail

# EdgeSentinel Phase 2 - Raspberry Pi 5 Deployment & Benchmark Script
# Run from repository root on Raspberry Pi 5 (64-bit Raspberry Pi OS / Bookworm).

VENV_DIR="${VENV_DIR:-.venv}"
IMGSZ="${IMGSZ:-416}"
FRAMES="${FRAMES:-500}"
THREADS="${THREADS:-4}"
WEIGHTS="${WEIGHTS:-yolov8n.pt}"
RPI5_CSV="${RPI5_CSV:-outputs/rpi5_benchmark.csv}"
VIDEO_PATH="${VIDEO_PATH:-datasets/videos/outdoor.mp4}"

echo "=== EdgeSentinel Raspberry Pi 5 Setup ==="
python3 --version
if command -v vcgencmd >/dev/null 2>&1; then
  echo "SoC Temperature: $(vcgencmd measure_temp)"
fi

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip
pip install -r requirements.txt

echo "=== Verifying Fresh Environment ==="
python -m src.test_environment

echo "=== Running ONNX 500-Frame Benchmark (320 / 416 / 640 x threads 1,2,4) ==="
python -m src.benchmark_onnx \
  --config configs/edgesentinel.yaml \
  --video "$VIDEO_PATH" \
  --frames "$FRAMES" \
  --threads 1 2 4 \
  --output "$RPI5_CSV"

echo "=== Optional NCNN Export & Benchmark (requires ultralytics + ncnn) ==="
if python -c "import ultralytics" >/dev/null 2>&1; then
  python -m src.export_edge_models --weights "$WEIGHTS" --output-dir models --imgsz "$IMGSZ" --format ncnn
  python - "$IMGSZ" "$VIDEO_PATH" "$FRAMES" <<'PY'
import sys, time
import cv2
from ultralytics import YOLO

imgsz = int(sys.argv[1])
video = sys.argv[2]
max_frames = int(sys.argv[3])
ncnn_dir = f"models/yolov8n_{imgsz}_ncnn_model"
model = YOLO(ncnn_dir, task="detect")

cap = cv2.VideoCapture(video)
frames = []
while len(frames) < max_frames:
    ok, frame = cap.read()
    if not ok:
        break
    frames.append(frame)
cap.release()

for frame in frames[:10]:
    model.predict(frame, imgsz=imgsz, conf=0.25, verbose=False)

t0 = time.perf_counter()
for frame in frames:
    model.predict(frame, imgsz=imgsz, conf=0.25, verbose=False)
elapsed = time.perf_counter() - t0
fps = len(frames) / elapsed
ms = (elapsed / len(frames)) * 1000.0
print(f"NCNN {ncnn_dir} | frames={len(frames)} | fps={fps:.2f} | avg_ms={ms:.2f}")
PY
else
  echo "Note: ultralytics not installed; install ultralytics to run model.export(format='ncnn')."
  echo "Command: python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='ncnn', imgsz=416)\""
fi

if command -v vcgencmd >/dev/null 2>&1; then
  echo "Post-Benchmark SoC Temperature: $(vcgencmd measure_temp)"
fi
echo "Done. Saved benchmark logs to $RPI5_CSV"
