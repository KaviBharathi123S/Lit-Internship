
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "yolov8n.pt"
OUTPUT_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

exports = [
    (320, "yolov8n_320.onnx"),
    (640, "yolov8n.onnx")
]

for size, filename in exports:

    print(f"\nExporting {size}x{size} model...")

    # Use a separate temporary directory for each export
    temp_dir = OUTPUT_DIR / f"temp_{size}"
    temp_dir.mkdir(exist_ok=True)

    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=size,
            simplify=False,
            project=str(temp_dir),
            name="export",
            exist_ok=True
        )
    )

    destination = OUTPUT_DIR / filename

    if destination.exists():
        print(f"Already exists: {destination}")
        print("Skipping to protect existing file.")
        continue

    destination.write_bytes(exported_path.read_bytes())

    print("Saved:", destination)

print("\nExport process finished!")
