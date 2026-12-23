from ultralytics import YOLO
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Input image
IMAGE_PATH = BASE_DIR / "datasets" / "phase1_clean" / "images" / "image_000002.jpg"

# Output directory
OUTPUT_DIR = BASE_DIR / "runs" / "detect"

print("Checking image...")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

print("Image found:", IMAGE_PATH)

print("Loading YOLOv8n model...")

model = YOLO("yolov8n.pt")

print("YOLOv8n loaded successfully!")

results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    save=True,
    project=str(OUTPUT_DIR),
    name="phase1_test",
    exist_ok=True
)

print("Detection completed!")
print("Images processed:", len(results))
print("Output folder:", OUTPUT_DIR / "phase1_test")