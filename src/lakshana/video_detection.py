
import cv2
import csv
import json
import time

from pathlib import Path
from collections import Counter

if __package__:
    from .inference_utils import (
        COCO80_NAMES,
        create_detector,
        draw_detections,
        draw_metrics,
        resolve_class_ids,
    )
else:
    from inference_utils import (
        COCO80_NAMES,
        create_detector,
        draw_detections,
        draw_metrics,
        resolve_class_ids,
    )


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

VIDEO_PATH = BASE_DIR / "datasets" / "videos" / "outdoor.mp4"

MODEL_PATH = BASE_DIR / "models" / "yolov8n_320.onnx"

# Change this for each experiment:
# living
# non_living
# living_and_non_living
# all

TARGET_GROUP = "living"

CONF = 0.35
IMGSZ = 320
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
TARGET_FPS = 15
MAX_LATENCY_MS = 65
ORT_INTRA_OP_THREADS = 2
ORT_INTER_OP_THREADS = 1


# =====================================================
# 2. OBJECT CLASS GROUPS
# =====================================================

# Humans and animals
LIVING_CLASSES = [
    "person",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe"
]

# Non-living objects
NON_LIVING_CLASSES = [
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "chair",
    "couch",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
    "bottle",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "potted plant"
]


# =====================================================
# 3. SELECT TARGET GROUP
# =====================================================

if TARGET_GROUP == "living":

    selected_names = LIVING_CLASSES

elif TARGET_GROUP == "non_living":

    selected_names = NON_LIVING_CLASSES

elif TARGET_GROUP == "living_and_non_living":

    selected_names = LIVING_CLASSES + NON_LIVING_CLASSES

elif TARGET_GROUP == "all":

    selected_names = None

else:

    raise ValueError("Invalid TARGET_GROUP")


# =====================================================
# 4. OUTPUT CONFIGURATION
# =====================================================

OUTPUT_DIR = (
    BASE_DIR
    / "runs"
    / "video_qa"
    / TARGET_GROUP
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "annotated_video.mp4"

OUTPUT_CSV = OUTPUT_DIR / "detections.csv"

OUTPUT_JSON = OUTPUT_DIR / "detection_summary.json"


# =====================================================
# 5. CHECK FILES
# =====================================================

if not VIDEO_PATH.exists():

    raise FileNotFoundError(
        f"Input video not found: {VIDEO_PATH}"
    )

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


# =====================================================
# 6. LOAD YOLO MODEL
# =====================================================

print("\nLoading YOLO model...")

detector = create_detector(
    MODEL_PATH,
    IMGSZ,
    CONF,
    ORT_INTRA_OP_THREADS,
    ORT_INTER_OP_THREADS,
)

print("Model loaded successfully!")

print("Target group:", TARGET_GROUP)


class_ids = resolve_class_ids(selected_names)

print("Selected class IDs:", class_ids)


# =====================================================
# 7. OPEN VIDEO
# =====================================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():

    raise RuntimeError(
        f"Could not open video: {VIDEO_PATH}"
    )


width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

input_fps = cap.get(
    cv2.CAP_PROP_FPS
)

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

if input_fps <= 0:
    input_fps = 12


print("\nVideo information")
print("-----------------")
print("Width:", width)
print("Height:", height)
print("Input FPS:", input_fps)
print("Total frames:", total_frames)


# =====================================================
# 8. CREATE VIDEO WRITER
# =====================================================

fourcc = cv2.VideoWriter_fourcc(
    *"mp4v"
)

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    fourcc,
    max(input_fps, TARGET_FPS),
    (FRAME_WIDTH, FRAME_HEIGHT)
)

if not writer.isOpened():

    cap.release()

    raise RuntimeError(
        "Could not create output video."
    )


# =====================================================
# 9. PROCESS VIDEO
# =====================================================

csv_rows = []

class_counts = Counter()

processed_frames = 0
total_inference_time = 0

start_time = time.perf_counter()

print("\nStarting video detection...\n")


while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.resize(
        frame,
        (FRAME_WIDTH, FRAME_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    if processed_frames == 0:
        detector.warm_up(frame)

    detections, inference_time = detector.detect(frame)
    total_inference_time += inference_time

    inference_latency_ms = inference_time * 1000
    inference_fps = (
        1 / inference_time
        if inference_time > 0 else 0
    )

    annotated_frame = draw_detections(
        frame,
        detections,
        class_ids,
    )

    annotated_frame = draw_metrics(
        annotated_frame,
        inference_fps,
        inference_latency_ms,
    )

    writer.write(annotated_frame)

    processed_frames += 1

    # Extract detections
    for class_id, confidence, box in detections:
        if class_ids is not None and class_id not in class_ids:
            continue

        class_name = COCO80_NAMES[class_id]
        class_counts[class_name] += 1
        x1, y1, x2, y2 = box

        timestamp = (
            (processed_frames - 1) / input_fps
        )

        csv_rows.append({

            "frame": processed_frames,

            "timestamp_seconds": round(
                timestamp, 3
            ),

            "class_id": class_id,

            "class_name": class_name,

            "confidence": round(
                confidence, 4
            ),

            "x1": round(x1, 2),

            "y1": round(y1, 2),

            "x2": round(x2, 2),

            "y2": round(y2, 2)

        })

    if processed_frames % 50 == 0:

        print(
            f"Processed {processed_frames}/{total_frames} frames"
        )


# =====================================================
# 10. RELEASE VIDEO RESOURCES
# =====================================================

cap.release()

writer.release()

elapsed_time = (
    time.perf_counter() - start_time
)


# =====================================================
# 11. SAVE CSV
# =====================================================

fieldnames = [

    "frame",
    "timestamp_seconds",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2"

]

with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    csv_writer.writeheader()

    csv_writer.writerows(csv_rows)


# =====================================================
# 12. SAVE JSON SUMMARY
# =====================================================

total_detections = len(csv_rows)

processing_fps = (
    processed_frames / elapsed_time
    if elapsed_time > 0
    else 0
)

average_latency_ms = (
    total_inference_time * 1000 / processed_frames
    if processed_frames > 0 else 0
)

summary = {

    "input_video": str(VIDEO_PATH),

    "model": str(MODEL_PATH),

    "target_group": TARGET_GROUP,

    "confidence_threshold": CONF,

    "image_size": IMGSZ,

    "total_frames": total_frames,

    "processed_frames": processed_frames,

    "processing_time_seconds": round(
        elapsed_time, 2
    ),

    "average_processing_fps": round(
        processing_fps, 2
    ),

    "total_detections": total_detections,

    "detections_by_class": dict(
        class_counts
    ),

    "annotated_video": str(
        OUTPUT_VIDEO
    ),

    "csv_file": str(
        OUTPUT_CSV
    )

}


with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# =====================================================
# 13. FINAL RESULTS
# =====================================================

print("\n================================")
print("VIDEO DETECTION COMPLETED")
print("================================")

print("Target group:", TARGET_GROUP)

print("Processed frames:", processed_frames)

print("Total detections:", total_detections)

print("Processing time:", round(elapsed_time, 2), "seconds")

print("Processing FPS:", round(processing_fps, 2))
print("Average latency:", round(average_latency_ms, 2), "ms")
print(
    "KPI:",
    "PASS" if (
        processing_fps >= TARGET_FPS
        and average_latency_ms < MAX_LATENCY_MS
    ) else "NOT MET"
)

print("\nDetections by class:")

for name, count in class_counts.items():

    print(f"{name}: {count}")


print("\nOutput files:")

print("Annotated video:", OUTPUT_VIDEO)

print("CSV:", OUTPUT_CSV)

print("JSON:", OUTPUT_JSON)

print("\nAll tasks completed!")
