
# EdgeSentinel – Week 2 Testing Report

## 1. Objective

To evaluate YOLOv8n ONNX object detection using live webcam and recorded video inputs, comparing model resolution, confidence thresholds, and object-category filtering.

## 2. Environment

- Operating System: Windows
- Language: Python
- Detection Framework: Ultralytics YOLO
- Model: YOLOv8n ONNX
- Video Processing: OpenCV

## 3. Model Configuration

| Model | Input Resolution |
|---|---|
| yolov8n_320.onnx | 320x320 |
| yolov8n.onnx | 640x640 |

## 4. Webcam Testing

| Test | Model | Detection Result | FPS |
|---|---|---|---|
| 1 | 320 ONNX | [Your observation] | [Measured FPS] |
| 2 | 640 ONNX | [Your observation] | [Measured FPS] |

## 5. Video Input Verification

- Input video: outdoor.mp4
- Resolution: 768 x 432
- Input FPS: 12
- Total frames: 647
- Duration: Approximately 53.9 seconds
- OpenCV verification: Passed

## 6. Confidence Threshold Testing

| Confidence | Total Detections | False Positives | Missed Objects |
|---|---|---|---|
| 0.25 | [Actual result] | [Manual count] | [Manual count] |
| 0.35 | [Actual result] | [Manual count] | [Manual count] |
| 0.45 | [Actual result] | [Manual count] | [Manual count] |

## 7. Living and Non-Living Detection

| Target Group | Detections | Observation |
|---|---|---|
| Living | [Actual result] | [Observation] |
| Non-living | [Actual result] | [Observation] |
| Living + Non-living | [Actual result] | [Observation] |
| All | [Actual result] | [Observation] |

## 8. Generated Outputs

- Annotated video: annotated_video.mp4
- Detection records: detections.csv
- Detection summary: detection_summary.json

## 9. Issues and Limitations

- Detection results depend on lighting, distance, and object visibility.
- COCO-pretrained YOLOv8n supports only its trained classes.
- Living/non-living groups are custom class filters.
- Detection counts alone do not represent accuracy.

## 10. Conclusion

The webcam and video testing pipeline was implemented to evaluate YOLOv8n ONNX models under different configurations. Final performance observations and recommended confidence threshold will be reported based on measured results.
