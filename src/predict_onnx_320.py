
from ultralytics import YOLO

MODEL_PATH = "models/yolov8n_320_verified.onnx"
IMAGE_DIR = "datasets/phase1_clean/images"

model = YOLO(MODEL_PATH, task="detect")

model.predict(
    source=IMAGE_DIR,
    imgsz=320,
    save=True,
    project="runs/onnx_test",
    name="test_320"
)
