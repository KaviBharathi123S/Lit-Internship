# M3 – YOLOv8n Setup and Object Detection

## 1. Introduction

My task in M3 is to set up the Python environment and test the YOLOv8n object detection model.

The main goal is to check whether YOLO can detect objects in an image and draw bounding boxes around them.

## 2. Tools Used

- Python
- VS Code
- OpenCV
- PyTorch
- Ultralytics
- YOLOv8n

## 3. Environment Setup

First, I created a Python virtual environment.

```bash
python -m venv .venv
```

Then I activated it:

```powershell
.\.venv\Scripts\Activate.ps1
```

I installed the required libraries:

```bash
pip install opencv-python
pip install torch torchvision
pip install ultralytics
```

## 4. What is YOLOv8n?

YOLOv8n is a pretrained object detection model.

It helps to:
- Detect objects in images.
- Draw bounding boxes around objects.
- Show object names.
- Display confidence scores.

## 5. Testing YOLOv8n

I selected one sample image from the dataset.

**Input image:**

`datasets/phase1_clean/images/image_000002.jpg`

I created a Python file called `test_yolo.py` and loaded the YOLOv8n model.

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="datasets/phase1_clean/images/image_000002.jpg",
    conf=0.25,
    save=True
)

print("Detection completed!")
```

## 6. Detection Results

YOLOv8n successfully processed the sample image.

The terminal reported these detected objects:

| Object | Count |
|---|---:|
| Person | 1 |
| Cup | 1 |
| Knife | 1 |
| Bowl | 1 |
| Cake | 1 |
| Chair | 1 |
| Dining table | 1 |

The model generated bounding boxes around the detected objects.

## 7. Output Location

The generated output image was saved inside:

`runs/detect/phase1_test-3/`

I ran the detection script multiple times, so YOLO created three output folders:

- `phase1_test`
- `phase1_test-2`
- `phase1_test-3`

## 8. Next Steps

- Check whether the bounding boxes are correctly drawn.
- Test YOLOv8n with all 100 test images.
- Save the detection results.
- Verify the output images.

## 9. Conclusion

I successfully installed the required libraries and tested the YOLOv8n model with one sample image.

The model detected objects and generated bounding boxes.

The next step is to test the model with 100 images and verify the results.

**M3 Status:** Initial setup and single-image detection completed. Batch testing and final output verification are pending.
