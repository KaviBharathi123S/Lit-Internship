# EdgeSentinel – Member 2 Review Report

## 1. Scope
Review of Member 2's webcam, image/video detection, dataset pairing and ONNX export work, from the perspective of integration and code review. This report records observed tests and outstanding issues; it does not certify the full system.

## 2. Components reviewed
- `src/lakshana/test_webcam.py` – webcam access test
- `src/lakshana/test_yolo.py` – image detection test
- `src/lakshana/webcam_detection.py` – live webcam detection
- `src/lakshana/video_detection.py` – video detection and output logging
- `src/lakshana/verify_image_label_pairs.py` – image/label filename pairing
- `src/lakshana/export_onnx.py` – ONNX model export

## 3. Test results

| Test | Result | Notes |
|---|---|---|
| Webcam access | Passed | Camera opened successfully during review. |
| Live detection | Passed | Object detection ran on webcam input. |
| Video detection | Passed | Video detection and output generation ran. |
| Image detection | Passed | Detection ran on the Phase 1 images. |
| ONNX export | Passed with issue | Both export operations succeeded; existing destination files were skipped. |
| 320 ONNX input shape | Passed after separate export | Verified model input: `[1, 3, 320, 320]`. |
| Original `yolov8n_320.onnx` | Issue | Input shape was `[1, 3, 640, 640]`, inconsistent with its filename. |
| 640 ONNX inference | Passed | Processed 100/100 images on CPU. |

## 4. ONNX performance comparison

| Metric | 320 model | 640 model |
|---|---:|---:|
| Images processed | 100 | 100 |
| Preprocessing per image | 1.3 ms | 4.5 ms |
| Inference per image | 17.8 ms | 69.6 ms |
| Postprocessing per image | 1.6 ms | 39.9 ms |
| Total reported per image (sum) | 20.7 ms | 114.0 ms |

The 640 model took approximately 3.9 times as long for inference in this run. The tests were performed on a Windows laptop using ONNX Runtime CPU inference, not on Raspberry Pi 5. Timings are run-specific and may vary. The summed times exclude other overhead such as saving images. Detection outputs were visually checked on a few 320-model images and appeared usable but imperfect. No formal accuracy metrics (precision, recall, mAP) were calculated, so no accuracy superiority is claimed.

## 5. Issues and recommendations

### Issue 1 – Incorrectly named 320 model
The original `models/yolov8n_320.onnx` reported a 640 × 640 input. A separately exported `models/yolov8n_320_verified.onnx` was checked and used for the 320 test. The original was not overwritten. Member 2 should confirm the intended model and replace or rename the original after agreement.

### Issue 2 – Export destination and overwrite handling
In the observed run, Ultralytics exported to the project root despite the `project` and `name` arguments. The 640 export replaced the root ONNX export from the 320 run. Both existing files in `models/` were skipped by the script, so neither was updated. The export script should check the actual returned path and handle destination conflicts explicitly. Verify input shapes after copying models.

### Issue 3 – Path handling
The reviewed export script uses `Path(__file__).resolve().parents[2]` to locate the project root. Keep paths explicit and verify output locations; the first 320 prediction run saved outside the project before its results were copied into the project folder. The 640 run used an absolute output path and saved inside the project.

## 6. Result locations
- `models/yolov8n_320_verified.onnx` – separately verified 320 model
- `models/yolov8n_320.onnx` – original model, flagged for mismatch
- `models/yolov8n.onnx` – 640 model tested
- `runs/onnx_test/test_320/` – copied 320 prediction results
- `runs/onnx_test/test_640/` – 640 prediction results

## 7. Review conclusion
Member 2's core detection and export workflows ran successfully in the reviewed laptop environment. The 320 model was faster in the observed test, while the original 320 filename/input mismatch and export path handling require team attention. The review can be handed over with these issues recorded. No changes to the original teammate models are required for this report.

## 8. Deferred / outside this review
- Visual inspection of flagged dataset annotations is deferred.
- Formal detection accuracy evaluation and Raspberry Pi performance benchmarking were not performed.
- Full system integration review is separate from this Member 2 report.
- No video demo is included.
