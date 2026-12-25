import cv2

from pathlib import Path

if __package__:
    from .inference_utils import (
        create_detector,
        draw_detections,
        draw_metrics,
    )
else:
    from inference_utils import (
        create_detector,
        draw_detections,
        draw_metrics,
    )

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Input image
IMAGE_PATH = BASE_DIR / "datasets" / "phase1_clean" / "images" / "image_000002.jpg"

# Output directory
OUTPUT_DIR = BASE_DIR / "runs" / "detect" / "phase1_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = BASE_DIR / "models" / "yolov8n_320.onnx"
IMGSZ = 320
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
CONF = 0.25
ORT_INTRA_OP_THREADS = 2
ORT_INTER_OP_THREADS = 1
TARGET_FPS = 15
MAX_LATENCY_MS = 65

print("Checking image...")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

print("Image found:", IMAGE_PATH)

print("Loading YOLOv8n 320 model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

detector = create_detector(
    MODEL_PATH,
    IMGSZ,
    CONF,
    ORT_INTRA_OP_THREADS,
    ORT_INTER_OP_THREADS,
)

print("YOLOv8n 320 loaded successfully!")

frame = cv2.imread(str(IMAGE_PATH))

if frame is None:
    raise RuntimeError(f"Could not read image: {IMAGE_PATH}")

frame = cv2.resize(
    frame,
    (FRAME_WIDTH, FRAME_HEIGHT),
    interpolation=cv2.INTER_AREA
)

detector.warm_up(frame)
detections, inference_time = detector.detect(frame)
inference_latency_ms = inference_time * 1000
inference_fps = 1 / inference_time if inference_time > 0 else 0

annotated_frame = draw_detections(
    frame,
    detections,
)

annotated_frame = draw_metrics(
    annotated_frame,
    inference_fps,
    inference_latency_ms,
)

output_path = OUTPUT_DIR / IMAGE_PATH.name

if not cv2.imwrite(str(output_path), annotated_frame):
    raise RuntimeError(f"Could not save image: {output_path}")

print("Detection completed!")
print("Images processed:", 1)
print("FPS:", round(inference_fps, 2))
print("Latency:", round(inference_latency_ms, 2), "ms")
print(
    "KPI:",
    "PASS" if (
        inference_fps >= TARGET_FPS
        and inference_latency_ms < MAX_LATENCY_MS
    ) else "NOT MET"
)
print("Output image:", output_path)