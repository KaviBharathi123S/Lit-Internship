# EdgeSentinel: Image Annotation Guide

This guide explains three ways to create YOLO-format labels:

1.  **Manual annotation** --- draw boxes yourself with Python and
    OpenCV.
2.  **Automatic annotation** --- use a pretrained YOLO model to propose
    boxes and labels.
3.  **Hybrid annotation** --- generate proposals automatically, then
    review and correct them manually.

> **Important:** Annotation labels are ground-truth data used for
> training and evaluation. YOLO confidence scores are model predictions
> produced during inference. A standard YOLO detection label file does
> **not** contain a confidence score.

------------------------------------------------------------------------

## 1. YOLO dataset structure

Use one consistent folder name. This guide uses `labels` (plural), the
standard YOLO convention.

``` text
EdgeSentinel/
├── datasets/
│   └── phase1_clean/
│       ├── images/
│       │   ├── test.png
│       │   ├── image_0001.jpg
│       │   └── image_0002.jpg
│       ├── labels/
│       │   ├── test.txt
│       │   ├── image_0001.txt
│       │   └── image_0002.txt
│       └── classes.txt
├── manual_annotate.py
├── auto_annotate.py
└── validate_labels.py
```

Each image has a corresponding text file with the same filename stem:
`images/test.png` pairs with `labels/test.txt`.

An image with no objects of interest can have an **empty** `.txt` file.
This is different from a missing label file: create an empty label
intentionally only when the image is a verified negative example.

### YOLO label format

Each object occupies one line:

``` text
class_id x_center y_center width height
```

The four box values are normalized to the range 0--1 relative to the
image width and height.

Example (illustrative coordinates only):

``` text
0 0.50 0.45 0.20 0.60
1 0.70 0.65 0.30 0.25
```

### Define the class mapping first

Create `datasets/phase1_clean/classes.txt`, with one class name per
line. The line order determines the class ID.

Example mapping for a small practice dataset:

``` text
person
car
motorcycle
bus
truck
```

    Class ID Class name
  ---------- ------------
           0 person
           1 car
           2 motorcycle
           3 bus
           4 truck

Use the exact class list approved for your project. These five example
classes are not automatically your project's 25 classes.

------------------------------------------------------------------------

## 2. Common setup

Install the packages in the Python environment you intend to use:

``` bash
python -m pip install opencv-python ultralytics
```

If Windows blocks PyTorch with an Application Control policy error, do
not disable or bypass the policy. Use an approved environment such as
Kaggle Notebook, or ask the device administrator to review the block.

Create the folders:

``` python
from pathlib import Path

base = Path("datasets/phase1_clean")
(base / "images").mkdir(parents=True, exist_ok=True)
(base / "labels").mkdir(parents=True, exist_ok=True)
```

------------------------------------------------------------------------

# Method 1 --- Manual annotation with Python + OpenCV

## 3. What manual annotation does

For each image, the annotator opens the image, draws a rectangle around
an object, enters its class name, repeats for other objects, and presses
**S** to save the YOLO label file.

This is useful for learning the annotation format and carefully
labelling a small set of images. Manually drawing boxes for 1,000 images
can take substantial time.

## 4. Manual annotation code

Save as `manual_annotate.py` in the project root. Update `IMAGE_PATH`
for each image you want to annotate.

``` python
import cv2
from pathlib import Path

IMAGE_PATH = Path("datasets/phase1_clean/images/test.png")
LABEL_PATH = Path("datasets/phase1_clean/labels/test.txt")
CLASSES_PATH = Path("datasets/phase1_clean/classes.txt")

# Read class names in order. Their line numbers are their class IDs.
class_names = [
    line.strip()
    for line in CLASSES_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
class_to_id = {name: idx for idx, name in enumerate(class_names)}

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

height, width = image.shape[:2]
LABEL_PATH.parent.mkdir(parents=True, exist_ok=True)

annotations = []
start_point = None
drawing = False
display = image.copy()


def redraw():
    # Redraw all accepted boxes and class IDs.
    canvas = image.copy()
    for class_id, x1, y1, x2, y2 in annotations:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            canvas, class_names[class_id], (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )
    return canvas


def mouse_callback(event, x, y, flags, param):
    global start_point, drawing, display

    if event == cv2.EVENT_LBUTTONDOWN:
        start_point = (x, y)
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        display = redraw()
        cv2.rectangle(display, start_point, (x, y), (255, 0, 0), 2)

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        x1, x2 = sorted([start_point[0], x])
        y1, y2 = sorted([start_point[1], y])

        if x2 - x1 < 2 or y2 - y1 < 2:
            print("Box too small; draw it again.")
            display = redraw()
            return

        print("\\nAvailable classes:")
        for class_id, name in enumerate(class_names):
            print(f"  {class_id}: {name}")

        name = input("Enter exact class name: ").strip()
        if name not in class_to_id:
            print("Unknown class. Box was not saved.")
            display = redraw()
            return

        class_id = class_to_id[name]
        annotations.append((class_id, x1, y1, x2, y2))
        display = redraw()
        print(f"Added {name} (class ID {class_id}).")


cv2.namedWindow("Manual annotation", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Manual annotation", mouse_callback)

print("Draw a box with the left mouse button.")
print("Press S in the image window to save; press Q to quit without saving.")

while True:
    cv2.imshow("Manual annotation", display)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("s"):
        lines = []
        for class_id, x1, y1, x2, y2 in annotations:
            x_center = ((x1 + x2) / 2) / width
            y_center = ((y1 + y2) / 2) / height
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height
            lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} "
                f"{box_width:.6f} {box_height:.6f}"
            )

        LABEL_PATH.write_text(
            "\\n".join(lines) + ("\\n" if lines else ""),
            encoding="utf-8"
        )
        print(f"Saved {len(lines)} annotations to {LABEL_PATH}")
        break

    elif key == ord("q"):
        print("Quit without saving.")
        break

cv2.destroyAllWindows()
```

Run:

``` bash
python manual_annotate.py
```

### Manual annotation example

Suppose `test.png` contains a person and a car. After drawing the two
boxes and entering `person` and `car`, the output might look like this:

`datasets/phase1_clean/labels/test.txt`

``` text
0 0.303532 0.385576 0.182416 0.486716
1 0.548445 0.404888 0.212919 0.397450
```

These coordinates are examples, not measured coordinates for a
particular image.

------------------------------------------------------------------------

# Method 2 --- Automatic annotation with pretrained YOLO

## 5. What automatic annotation does

A pretrained object-detection model predicts a class ID, bounding-box
coordinates, and a confidence score. The script can write the predicted
class and box into a YOLO `.txt` file. The confidence score is kept
separately in a review report because standard YOLO detection labels
contain five values, not six.

**Important limitations:**

-   `yolov8n.pt` is pretrained on COCO classes, not an arbitrary custom
    25-class list.
-   It cannot reliably label custom classes it was not trained to
    detect.
-   Automatic predictions are provisional labels. Review them before
    using them as ground truth.
-   A confidence threshold filters detections; it does not guarantee
    correctness.

## 6. Automatic annotation code

This example uses a pretrained COCO model. It saves copies of images,
predicted YOLO labels, and a CSV confidence report.

Save as `auto_annotate.py`.

``` python
from pathlib import Path
import csv
import shutil
from ultralytics import YOLO

SOURCE_DIR = Path("datasets/raw_dataset")  # Change to your raw image folder
OUTPUT_IMAGES = Path("datasets/phase1_clean/images")
OUTPUT_LABELS = Path("datasets/phase1_clean/labels")
REPORT_PATH = Path("datasets/phase1_clean/auto_annotation_report.csv")

MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.25

OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_NAME)
extensions = {".jpg", ".jpeg", ".png", ".webp"}
report_rows = []

image_paths = sorted(
    p for p in SOURCE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
)

for index, image_path in enumerate(image_paths, start=1):
    # Unique output names avoid overwriting same-named files in subfolders.
    output_stem = f"image_{index:05d}"
    output_image = OUTPUT_IMAGES / f"{output_stem}{image_path.suffix.lower()}"
    output_label = OUTPUT_LABELS / f"{output_stem}.txt"

    results = model.predict(
        source=str(image_path),
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )
    result = results[0]
    shutil.copy2(image_path, output_image)

    label_lines = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        x_center, y_center, box_width, box_height = box.xywhn[0].tolist()

        label_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )
        report_rows.append({
            "image": output_image.name,
            "class_id": class_id,
            "class_name": model.names[class_id],
            "confidence": confidence
        })

    # An empty file is written if no object passes the threshold.
    output_label.write_text(
        "\\n".join(label_lines) + ("\\n" if label_lines else ""),
        encoding="utf-8"
    )
    print(f"{image_path.name}: {len(label_lines)} detections")

with REPORT_PATH.open("w", newline="", encoding="utf-8") as csv_file:
    fields = ["image", "class_id", "class_name", "confidence"]
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(report_rows)

print(f"Processed {len(image_paths)} images.")
print(f"Confidence report: {REPORT_PATH}")
```

Run:

``` bash
python auto_annotate.py
```

### Automatic annotation output

``` text
phase1_clean/
├── images/
│   ├── image_00001.jpg
│   └── image_00002.jpg
├── labels/
│   ├── image_00001.txt
│   └── image_00002.txt
└── auto_annotation_report.csv
```

Example confidence report (illustrative values):

``` csv
image,class_id,class_name,confidence
image_00001.jpg,0,person,0.94
image_00001.jpg,2,car,0.87
```

------------------------------------------------------------------------

# Method 3 --- Hybrid annotation: automatic prediction + manual review

## 7. What hybrid annotation does

Hybrid annotation combines automatic proposals with human review:

1.  Run a suitable pretrained or custom YOLO model over the images.
2.  Save predicted bounding boxes and class IDs as provisional labels.
3.  Open the predictions in an annotation tool such as CVAT.
4.  Correct wrong classes and inaccurate boxes.
5.  Add missed objects and remove false detections.
6.  Export the reviewed labels in YOLO format.

For a custom EdgeSentinel class list, a model trained on a
representative, manually annotated starter set is usually more
appropriate than a generic COCO model.

## 8. Hybrid code --- generate proposals and save review images

This code produces provisional YOLO labels and visual previews. A person
must review and correct the labels before training.

Save as `hybrid_annotate.py`.

``` python
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

SOURCE_DIR = Path("datasets/raw_dataset")
OUTPUT_IMAGES = Path("datasets/hybrid_review/images")
OUTPUT_LABELS = Path("datasets/hybrid_review/labels")
PREVIEW_DIR = Path("datasets/hybrid_review/previews")
REPORT_PATH = Path("datasets/hybrid_review/review_report.csv")

# For custom project classes, replace with your own trained weights.
MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.25

for folder in (OUTPUT_IMAGES, OUTPUT_LABELS, PREVIEW_DIR):
    folder.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_NAME)
extensions = {".jpg", ".jpeg", ".png", ".webp"}
report_rows = []

image_paths = sorted(
    p for p in SOURCE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
)

for index, image_path in enumerate(image_paths, start=1):
    stem = f"image_{index:05d}"
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Skipping unreadable image: {image_path}")
        continue

    result = model.predict(
        source=image,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )[0]

    label_lines = []
    preview = image.copy()

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        x_center, y_center, box_width, box_height = box.xywhn[0].tolist()

        label_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        class_name = model.names[class_id]

        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            preview, f"{class_name} {confidence:.2f}",
            (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

        report_rows.append({
            "image": f"{stem}{image_path.suffix.lower()}",
            "class_id": class_id,
            "class_name": class_name,
            "confidence": confidence,
            "review_status": "PENDING"
        })

    output_image = OUTPUT_IMAGES / f"{stem}{image_path.suffix.lower()}"
    output_label = OUTPUT_LABELS / f"{stem}.txt"
    preview_path = PREVIEW_DIR / f"{stem}.jpg"

    cv2.imwrite(str(output_image), image)
    cv2.imwrite(str(preview_path), preview)
    output_label.write_text(
        "\\n".join(label_lines) + ("\\n" if label_lines else ""),
        encoding="utf-8"
    )
    print(f"Proposal created: {stem}")

with REPORT_PATH.open("w", newline="", encoding="utf-8") as csv_file:
    fields = [
        "image", "class_id", "class_name", "confidence", "review_status"
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(report_rows)

print("Provisional annotations created.")
print("Review previews and correct labels before training.")
```

### Hybrid review checklist

For every image, check:

-   Is every relevant object detected?
-   Is each bounding box tight and correctly placed?
-   Is the class ID correct?
-   Are false detections removed?
-   Are missed objects added?
-   Does the label filename match the image filename?

Use CVAT or another annotation tool to edit and export corrected YOLO
labels. The script creates proposals; it does **not** perform human
review automatically.

------------------------------------------------------------------------

## 9. Validate YOLO label files

Use this validation script after manual annotation, automatic
annotation, or hybrid review.

Save as `validate_labels.py`.

``` python
from pathlib import Path

IMAGE_DIR = Path("datasets/phase1_clean/images")
LABEL_DIR = Path("datasets/phase1_clean/labels")
CLASSES_FILE = Path("datasets/phase1_clean/classes.txt")

class_names = [
    line.strip()
    for line in CLASSES_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
num_classes = len(class_names)

image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
images = [
    p for p in IMAGE_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in image_extensions
]

missing_labels = []
invalid_labels = []
valid_labels = 0

for image_path in images:
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        missing_labels.append(image_path.name)
        continue

    errors = []
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue

        parts = line.split()
        if len(parts) != 5:
            errors.append(f"Line {line_number}: expected 5 values")
            continue

        try:
            class_value = float(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"Line {line_number}: non-numeric value")
            continue

        if not class_value.is_integer():
            errors.append(f"Line {line_number}: class ID must be integer")
            continue

        class_id = int(class_value)
        if not 0 <= class_id < num_classes:
            errors.append(f"Line {line_number}: class ID out of range")
            continue

        if not all(0 <= value <= 1 for value in (x, y, w, h)):
            errors.append(f"Line {line_number}: coordinates must be in [0, 1]")
            continue

        if w <= 0 or h <= 0:
            errors.append(f"Line {line_number}: width and height must be positive")
            continue

        if x - w / 2 < 0 or x + w / 2 > 1:
            errors.append(f"Line {line_number}: box exceeds image horizontally")
            continue

        if y - h / 2 < 0 or y + h / 2 > 1:
            errors.append(f"Line {line_number}: box exceeds image vertically")
            continue

    if errors:
        invalid_labels.append((label_path.name, errors))
    else:
        valid_labels += 1

print("Images found:", len(images))
print("Valid label files:", valid_labels)
print("Missing label files:", len(missing_labels))
print("Invalid label files:", len(invalid_labels))

for name in missing_labels:
    print("MISSING:", name)

for name, errors in invalid_labels:
    print("INVALID:", name)
    for error in errors:
        print("  -", error)
```

This checks file pairing and basic YOLO formatting. It cannot determine
whether a box surrounds the correct real-world object; that requires
visual review.

------------------------------------------------------------------------

## 10. Confidence score vs. annotation label

These are different concepts.

  -----------------------------------------------------------------------
  Item                    Created by              Purpose
  ----------------------- ----------------------- -----------------------
  Class ID                Annotator or reviewed   Identifies the object
                          model proposal          category

  Bounding box            Annotator or reviewed   Specifies the object's
                          model proposal          location

  Confidence score        Detection model         Indicates confidence in
                                                  a prediction
  -----------------------------------------------------------------------

Example prediction output:

``` text
Class: person
Class ID: 0
Confidence: 94.5%
```

The corresponding YOLO ground-truth label contains only:

``` text
0 0.50 0.45 0.20 0.60
```

Do not add `94.5` to the standard five-value YOLO label line.

------------------------------------------------------------------------

## 11. Recommended workflow for 1,000 images

For a custom 25-class EdgeSentinel project:

1.  Finalize the exact class names and IDs.
2.  Inspect the raw dataset and quarantine unreadable files and exact
    duplicates.
3.  Manually annotate a representative starter set across classes and
    conditions.
4.  Review the labels for class and bounding-box accuracy.
5.  Train a preliminary custom model if the starter set is sufficiently
    representative.
6.  Use that custom model to propose labels for more images.
7.  Review and correct every proposed label; add missed objects and
    remove false detections.
8.  Split reviewed images into train, validation, and test sets without
    placing near-duplicate images across splits.
9.  Run label validation and visually inspect examples from every class.
10. Train and evaluate the final model on a separate test set.

Example split for 1,000 images:

  Split             Images Purpose
  ------------ ----------- ------------------------------------
  Train                800 Model learning
  Validation           100 Monitor training and tune settings
  Test                 100 Final independent evaluation
  **Total**      **1,000** 

This is an example, not a guarantee that 1,000 images are sufficient for
25 classes. Check that every class has enough representative examples.

------------------------------------------------------------------------

## 12. Final checklist

-   [ ] Class list finalized and IDs documented.
-   [ ] Every image has a matching label file, including intentionally
    empty negative labels.
-   [ ] Label files use five-value YOLO detection format.
-   [ ] All class IDs are within the configured range.
-   [ ] Coordinates are normalized and boxes are valid.
-   [ ] Automatic labels have been visually reviewed.
-   [ ] No confidence score has been inserted into YOLO label files.
-   [ ] Train, validation, and test splits are separated.
-   [ ] `data.yaml` paths and class names match the final dataset.

**Final recommendation:** Use manual annotation to establish accurate
ground truth, then use a suitable custom model for hybrid annotation.
Treat generic pretrained YOLO predictions as suggestions, not verified
labels.
