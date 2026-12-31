
from ultralytics import YOLO

MODEL_PATH = "models/yolov8n.onnx"
IMAGE_DIR = "datasets/phase1_clean/images"

model = YOLO(MODEL_PATH, task="detect")

model.predict(
    source=IMAGE_DIR,
    imgsz=640,
    save=True,
    project="runs/onnx_test",
    name="test_640"
)
