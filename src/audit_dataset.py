##Dataset Auditing and Quality Analysis

import os
import sys
from collections import Counter
import yaml

# Paths relative to repository root
IMG_DIR = "datasets/phase1_clean/images"
LABEL_DIR = "datasets/phase1_clean/labels"
YAML_PATH = "datasets/phase1_clean/data.yaml"


def audit_dataset():
    """Verify data.yaml, check image/label matching, and validate YOLO bounding boxes."""
    # 1. Verify required paths exist
    for path in (IMG_DIR, LABEL_DIR, YAML_PATH):
        if not os.path.exists(path):
            print(f"Error: Could not find '{path}'. Make sure you run this from the repository root.")
            sys.exit(1)

    # 2. Load and display classes from data.yaml
    try:
        with open(YAML_PATH, "r", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"Error reading {YAML_PATH}: {exc}")
        sys.exit(1)

    print("Classes in data.yaml:", data_cfg.get("names"))

    # 3. Collect image and label file stems (filenames without extensions)
    images = {
        os.path.splitext(f)[0]
        for f in os.listdir(IMG_DIR)
        if f.lower().endswith(".jpg")
    }
    labels = {
        os.path.splitext(f)[0]
        for f in os.listdir(LABEL_DIR)
        if f.lower().endswith(".txt")
    }

    missing_labels = sorted(images - labels)
    missing_images = sorted(labels - images)

    print(f"Total images: {len(images)} | Total labels: {len(labels)}")
    if missing_labels:
        print("Images missing a .txt label:", missing_labels)
    if missing_images:
        print("Labels missing a .jpg image:", missing_images)

    # 4. Validate every bounding box line in matched .txt label files
    class_counts = Counter()
    invalid_lines = 0

    for stem in sorted(images & labels):
        label_path = os.path.join(LABEL_DIR, stem + ".txt")
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    parts = line.strip().split()
                    if not parts:
                        continue  # Skip blank lines

                    if len(parts) != 5:
                        print(f"Invalid format in {stem}.txt line {line_num}: expected 5 values")
                        invalid_lines += 1
                        continue

                    try:
                        cls_id = int(parts[0])
                        xc, yc, w, h = map(float, parts[1:])
                    except ValueError:
                        print(f"Non-numeric value in {stem}.txt line {line_num}")
                        invalid_lines += 1
                        continue

                    # Check normalized YOLO bounding box bounds (0.0 to 1.0)
                    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                        print(f"Out-of-bounds box in {stem}.txt line {line_num}")
                        invalid_lines += 1
                        continue

                    class_counts[cls_id] += 1
        except Exception as exc:
            print(f"Error reading {label_path}: {exc}")
            invalid_lines += 1

    # 5. Print summary report
    print("\nBounding Box Count per Class ID:")
    for cid, count in sorted(class_counts.items()):
        print(f"  Class ID {cid}: {count} boxes")
    print(f"Total invalid lines: {invalid_lines}")


if __name__ == "__main__":
    audit_dataset()
