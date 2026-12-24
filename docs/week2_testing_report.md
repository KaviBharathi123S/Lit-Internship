# EdgeSentinel — Week 2 Video & Webcam QA Report

## 1. Objective

Evaluate YOLOv8n ONNX object detection (`models/yolov8n.onnx` and `models/yolov8n_320.onnx`) on recorded outdoor video (`datasets/videos/outdoor.mp4`) and live webcam captures, reviewing confidence thresholds, living/non-living class filtering, and detection logs.

*(For the full 500-frame multi-resolution `320 / 416 / 640` and `intra_op_threads: 1, 2, 4` CPU benchmark and validation recall comparison, see [`docs/testing_report.md`](testing_report.md).)*

---

## 2. Environment

- **Operating System:** Windows (webcam/video QA runs) & Ubuntu Linux x86_64 CI
- **Language:** Python
- **Detection Framework:** Ultralytics YOLO + ONNX Runtime (`CPUExecutionProvider`)
- **Video Processing:** OpenCV (`cv2`)

---

## 3. Model Configurations Tested

| Model | Input Resolution | Status | Notes |
|---|---:|---|---|
| `models/yolov8n_320.onnx` | 320×320 | Verified | Re-exported with genuine `320×320` input graph in [`src/export_edge_models.py`](../src/export_edge_models.py) |
| `models/yolov8n_416.onnx` | 416×416 | Recommended default | Added in Week 2 optimization ([`docs/testing_report.md`](testing_report.md)) |
| `models/yolov8n.onnx` | 640×640 | Verified | Used for baseline video/webcam QA logs |

---

## 4. Video Input Verification (`datasets/videos/outdoor.mp4`)

- **Input video:** `datasets/videos/outdoor.mp4` (`768 × 432`, `12` input FPS, `647` frames, ~`53.9` seconds)
- **OpenCV verification:** Passed

### Measured Video QA Runs (`647` frames, `yolov8n.onnx` 640×640)

| Run / Log | Target Group | Confidence | Processing Time | Avg FPS | Total Detections | Class Breakdown |
|---|---|---:|---:|---:|---:|---|
| `runs/video_qa/detection_summary.json` | `all` | 0.45 | 38.07 s | 17.00 FPS | 306 | `person` (176), `car` (62), `bicycle` (54), `cell phone` (10), `boat` (4) |
| `runs/video_qa/living/detection_summary.json` | `living` | 0.35 | 49.09 s | 13.18 FPS | 192 | `person` (192) |

---

## 5. Webcam Capture Verification (`runs/webcam_qa/webcam_640_all.csv`)

- **Run configuration:** `yolov8n.onnx` (`640×640`), `TARGET_GROUP = "all"`, `CONF = 0.25` via `src/lakshana/webcam_detection.py`.
- **Measured log (`runs/webcam_qa/webcam_640_all.csv`):** **`430` detections** recorded across **`247` frames** spanning **16 detected COCO classes** (top classes: `person`: 256, `donut`: 48, `cell phone`: 42, `tie`: 20, `remote`: 14, `dining table`: 13, `umbrella`: 10, `chair`: 6, `car`: 4, `dog`: 4).
- **Hardware timing note:** Live webcam FPS and manual false-positive/missed-object counts were not logged to `webcam_640_all.csv` (the CSV records frame, class, confidence, and bounding box coordinates only). Deterministic multi-resolution latency and FPS are measured in `outputs/benchmark.csv`.

---

## 6. Resolution Detection Comparison (`320` vs `416` vs `640`)

![320 vs 416 vs 640 Detections](images/resolution_detections_comparison.png)

---

## 7. Generated Outputs

- Annotated videos: `runs/video_qa/outdoor_annotated.mp4`, `runs/video_qa/living/annotated_video.mp4`
- Detection logs & summaries: `runs/video_qa/detections.csv`, `runs/video_qa/detection_summary.json`, `runs/video_qa/living/detections.csv`, `runs/video_qa/living/detection_summary.json`, `runs/webcam_qa/webcam_640_all.csv`
- Single-image detection sample: `runs/detect/phase1_test-3/image_000002.jpg`

---

## 8. Issues and Limitations

- Detection quality depends on lighting, object scale, and motion blur.
- Pretrained `yolov8n.onnx` predicts 80 COCO classes; `living` / `non_living` filters map subsets by class name.
- Detection counts alone do not capture localization accuracy; ground-truth precision/recall on `datasets/prepared_dataset/images/val` is reported in [`outputs/val_metrics.csv`](../outputs/val_metrics.csv) and [`docs/testing_report.md`](testing_report.md).
