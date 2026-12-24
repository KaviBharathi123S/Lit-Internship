# EdgeSentinel – Week 2 Review and Testing Report

**Date:** 24 December 2026  
**Project:** EdgeSentinel – Intelligent Offline AI Surveillance System  
**Scope:** Dataset preparation, webcam and video detection, ONNX export, laptop benchmarking, configuration and test review.  
**Status:** Initial review completed; further validation pending.

## 1. Objective

Review the existing implementation, verify available functionality, document issues and prepare for future Raspberry Pi 5 deployment.

## 2. Member 1 – Dataset preparation and validation

Reviewed `audit_dataset.py`, `verify_boxes.py`, `build_phase1_clean.py` and `preprocess_and_split.py`.

| Check | Result |
|---|---|
| Dataset | `datasets/phase1_clean` |
| Images | 100 |
| Corresponding labels | 100 |
| Exact duplicates | None identified |
| Flagged bounding boxes | 19 |
| Images with flagged boxes | 16 |

The flagged boxes exceeded strict boundary checks by very small amounts, within approximately 0.000001 tolerance. Floating-point rounding may explain these flags. Visual inspection is still needed before deciding whether to correct any annotations.

## 3. Member 2 – Detection and ONNX export

Webcam, live detection, video detection, ONNX export and inference on the prepared dataset were tested successfully on the laptop. Some detections were imperfect; accuracy has not been quantitatively established.

### Model resolution issue

`models/yolov8n_320.onnx` was named as a 320 × 320 model but actually had 640 × 640 input dimensions. A new model, `models/yolov8n_320_verified.onnx`, was exported and verified at 320 × 320. The original was preserved.

The export script generated `yolov8n.onnx` in the project root rather than directly using the intended destination. It also skips existing destination files. Explicit destination handling and input dimension checks are recommended.

## 4. ONNX performance comparison

Both configurations were tested on 100 images using the laptop CPU.

| Parameter | 320 × 320 | 640 × 640 |
|---|---:|---:|
| Images tested | 100 | 100 |
| Preprocessing per image | 1.3 ms | 4.5 ms |
| Inference per image | 17.8 ms | 69.6 ms |
| Postprocessing per image | 1.6 ms | 39.9 ms |
| Sum of reported times | 20.7 ms | 114.0 ms |

The 320 × 320 configuration had approximately 3.91 times faster inference (74.4% less inference time). This is a laptop benchmark, not a Raspberry Pi result. Smaller input resolution may affect detection quality, especially for small objects; accuracy must be measured before final model selection.

Results saved in `runs/onnx_test/test_320` and `runs/onnx_test/test_640`.

## 5. Configuration review

`configs/config.yaml` has formatting and structure issues: some keys lack a space after the colon, and the `detection` section appears empty with settings at the top level. The dataset path references `phase1_test` while the reviewed dataset is `phase1_clean`. Image and label paths need verification. The 25-class dataset mapping must be checked against the pretrained COCO model's class IDs (normally 80 classes).

## 6. Automated test review

- `src/test_environment.py` is intended for environment checking; the local implementation was previously observed to be empty. The file inside `src` was executed, but its terminal output was not provided.
- `tests/test_environment.py` is the automated test file reviewed from the branch. Its pytest result has not been confirmed.
- `test_dataset_pipeline.py` covers bounding-box handling, class names, splitting, deduplication, previews and auditing. Full passing status is unconfirmed.
- `test_edge_optimization.py` includes model dimension and benchmark checks. Broader Member 3 work is outside this review's scope.

## 7. Conclusion

Initial dataset review and laptop detection testing are complete. The incorrect ONNX resolution was identified and a verified 320 × 320 model was created. The smaller configuration was faster on the laptop. Dataset quality, class mapping, automated tests, detection accuracy and Raspberry Pi performance still require validation before production readiness can be assessed.

See `week2_pending_work.md` for the separate continuation checklist.