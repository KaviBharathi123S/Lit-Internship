
import cv2
import csv
import time
from pathlib import Path
from collections import Counter

HEADLESS = any(
    "GUI:" in line.upper() and "NONE" in line.upper()
    for line in cv2.getBuildInformation().splitlines()
)

if __package__:
    from .inference_utils import (
        COCO80_NAMES,
        create_detector,
        draw_detections,
        resolve_class_ids,
    )
else:
    from inference_utils import (
        COCO80_NAMES,
        create_detector,
        draw_detections,
        resolve_class_ids,
    )


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

# Use the low-resolution model for edge performance.
MODEL_SIZE = 320
MODEL_PATH = BASE_DIR / "models" / "yolov8n_320.onnx"
IMGSZ = 320

CONF = 0.25
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
TARGET_FPS = 15
MAX_LATENCY_MS = 65
ORT_INTRA_OP_THREADS = 2
ORT_INTER_OP_THREADS = 1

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

detector = create_detector(
    MODEL_PATH,
    IMGSZ,
    CONF,
    ORT_INTRA_OP_THREADS,
    ORT_INTER_OP_THREADS,
)

class_ids = resolve_class_ids(selected_names)

print("Model loaded:", MODEL_PATH.name)
print("Target group:", TARGET_GROUP)


# ==========================================
# 4. OPEN WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Webcam not found!")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

print("\nWebcam started.")
print("Press Q to quit.")
print("Press S to save screenshot.")

WINDOW_NAME = "EdgeSentinel - Live Webcam Detection"
if not HEADLESS:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_ASPECT_RATIO,
        cv2.WINDOW_FREERATIO,
    )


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

    frame = cv2.resize(
        frame,
        (FRAME_WIDTH, FRAME_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    if frame_count == 0:
        detector.warm_up(frame)

    detections, inference_time = detector.detect(frame)
    inference_latency_ms = inference_time * 1000

    total_inference_time += inference_time

    inference_fps = (
        1 / inference_time
        if inference_time > 0 else 0
    )

    fps_values.append(inference_fps)

    annotated_frame = draw_detections(
        frame,
        detections,
        class_ids,
        draw_labels=False,
    )

    frame_count += 1

    # Extract detected objects
    for class_id, confidence, box in detections:
        if class_ids is not None and class_id not in class_ids:
            continue

        class_name = COCO80_NAMES[class_id]
        class_counts[class_name] += 1
        x1, y1, x2, y2 = box

        csv_rows.append({
            "frame": frame_count,
            "class_name": class_name,
            "confidence": round(confidence, 4),
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2)
        })

    _, _, window_width, window_height = cv2.getWindowImageRect(WINDOW_NAME)
    display_frame = cv2.resize(
        annotated_frame,
        (window_width, window_height),
        interpolation=cv2.INTER_LINEAR,
    )

    scale_x = window_width / FRAME_WIDTH
    scale_y = window_height / FRAME_HEIGHT

    for class_id, confidence, box in detections:
        if class_ids is not None and class_id not in class_ids:
            continue

        x1, y1, _, _ = map(int, box)
        label = f"{COCO80_NAMES[class_id]} {confidence:.2f}"
        cv2.putText(
            display_frame,
            label,
            (
                max(10, int(x1 * scale_x)),
                max(20, int(y1 * scale_y) - 5),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    cv2.putText(
        display_frame,
        f"FPS: {inference_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        display_frame,
        f"Latency: {inference_latency_ms:.1f} ms",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        display_frame,
        f"Model: {MODEL_SIZE} | Group: {TARGET_GROUP}",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
    )

    key = -1
    if not HEADLESS:
        cv2.imshow(
            WINDOW_NAME,
            display_frame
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
if not HEADLESS:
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

average_latency_ms = (
    total_inference_time * 1000 / frame_count
    if frame_count > 0 else 0
)

print("Average latency:",
      round(average_latency_ms, 2), "ms")

print(
    "KPI:",
    "PASS" if (
        average_inference_fps >= TARGET_FPS
        and average_latency_ms < MAX_LATENCY_MS
    ) else "NOT MET"
)

print("Total detection records:", len(csv_rows))

print("\nDetected classes:")

for name, count in class_counts.items():
    print(name, ":", count)

print("\nCSV saved:", CSV_PATH)
print("Screenshots folder:", SCREENSHOT_DIR)
print("Webcam detection stopped.")
