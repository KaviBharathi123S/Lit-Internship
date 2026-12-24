
import cv2
import csv
import time
from pathlib import Path
from collections import Counter
from ultralytics import YOLO


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

# Choose model: 320 or 640
MODEL_SIZE = 640

if MODEL_SIZE == 320:
    MODEL_PATH = BASE_DIR / "models" / "yolov8n_320.onnx"
    IMGSZ = 320
else:
    MODEL_PATH = BASE_DIR / "models" / "yolov8n.onnx"
    IMGSZ = 640

CONF = 0.25

# Choose: living, non_living,
# living_and_non_living, all
TARGET_GROUP = "all"

OUTPUT_DIR = BASE_DIR / "runs" / "webcam_qa"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / (
    f"webcam_{MODEL_SIZE}_{TARGET_GROUP}.csv"
)


# ==========================================
# 2. OBJECT GROUPS
# ==========================================

LIVING_CLASSES = [
    "person", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "potted plant"
]

NON_LIVING_CLASSES = [
    "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "chair", "couch",
    "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster",
    "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush", "bottle", "cup", "fork",
    "knife", "spoon", "bowl", "backpack",
    "umbrella", "handbag", "tie", "suitcase",
    "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard",
    "tennis racket", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog",
    "pizza", "donut", "cake"
]


# ==========================================
# 3. SELECT CLASSES
# ==========================================

if TARGET_GROUP == "living":
    selected_names = LIVING_CLASSES

elif TARGET_GROUP == "non_living":
    selected_names = NON_LIVING_CLASSES

elif TARGET_GROUP == "living_and_non_living":
    selected_names = LIVING_CLASSES + NON_LIVING_CLASSES

elif TARGET_GROUP == "all":
    selected_names = None

else:
    raise ValueError("Invalid target group")

print("Loading YOLO ONNX model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

model = YOLO(str(MODEL_PATH), task="detect")

if selected_names is None:
    class_ids = None
else:
    class_ids = [
        class_id
        for class_id, name in model.names.items()
        if name in selected_names
    ]

print("Model loaded:", MODEL_PATH.name)
print("Target group:", TARGET_GROUP)


# ==========================================
# 4. OPEN WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Webcam not found!")

print("\nWebcam started.")
print("Press Q to quit.")
print("Press S to save screenshot.")


# ==========================================
# 5. CSV AND PERFORMANCE VARIABLES
# ==========================================

csv_rows = []
class_counts = Counter()

frame_count = 0
total_inference_time = 0
fps_values = []

start_time = time.perf_counter()


# ==========================================
# 6. LIVE DETECTION LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read webcam frame.")
        break

    inference_start = time.perf_counter()

    results = model.predict(
        source=frame,
        imgsz=IMGSZ,
        conf=CONF,
        classes=class_ids,
        verbose=False
    )

    inference_time = (
        time.perf_counter() - inference_start
    )

    total_inference_time += inference_time

    inference_fps = (
        1 / inference_time
        if inference_time > 0 else 0
    )

    fps_values.append(inference_fps)

    result = results[0]

    annotated_frame = result.plot()

    frame_count += 1

    # Extract detected objects
    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            class_name = model.names[class_id]

            class_counts[class_name] += 1

            x1, y1, x2, y2 = (
                box.xyxy[0].tolist()
            )

            csv_rows.append({
                "frame": frame_count,
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            })

    # Display FPS and detection information
    cv2.putText(
        annotated_frame,
        f"FPS: {inference_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Model: {MODEL_SIZE} | Group: {TARGET_GROUP}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.imshow(
        "EdgeSentinel - Live Webcam Detection",
        annotated_frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        screenshot_path = (
            SCREENSHOT_DIR /
            f"webcam_{MODEL_SIZE}_{TARGET_GROUP}.jpg"
        )

        cv2.imwrite(
            str(screenshot_path),
            annotated_frame
        )

        print("Screenshot saved:", screenshot_path)

    elif key == ord("q"):
        break


# ==========================================
# 7. RELEASE RESOURCES
# ==========================================

cap.release()
cv2.destroyAllWindows()


# ==========================================
# 8. SAVE CSV
# ==========================================

fieldnames = [
    "frame", "class_name", "confidence",
    "x1", "y1", "x2", "y2"
]

with open(
    CSV_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(csv_rows)


# ==========================================
# 9. FINAL PERFORMANCE RESULTS
# ==========================================

total_time = time.perf_counter() - start_time

average_inference_fps = (
    frame_count / total_inference_time
    if total_inference_time > 0 else 0
)

average_loop_fps = (
    frame_count / total_time
    if total_time > 0 else 0
)

print("\n========== WEBCAM QA RESULTS ==========")

print("Model:", MODEL_SIZE)
print("Target group:", TARGET_GROUP)
print("Confidence:", CONF)
print("Processed frames:", frame_count)

print("Average inference FPS:",
      round(average_inference_fps, 2))

print("Average loop FPS:",
      round(average_loop_fps, 2))

print("Total detection records:", len(csv_rows))

print("\nDetected classes:")

for name, count in class_counts.items():
    print(name, ":", count)

print("\nCSV saved:", CSV_PATH)
print("Screenshots folder:", SCREENSHOT_DIR)
print("Webcam detection stopped.")
