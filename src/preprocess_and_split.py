##Image Preprocessing and Dataset Splitting
import os
import random
import sys
from pathlib import Path

import cv2
import yaml

# The current directory is preferred so tests and callers can supply a
# self-contained dataset. Fall back to the repository containing this script.
SCRIPT_REPO_ROOT = Path(__file__).resolve().parent.parent
IMG_SIZE = 640
SPLIT_RATIO = 0.8  # 80% train, 20% val


def get_repository_root() -> Path:
    """Return the dataset root, independent of the caller's working directory."""
    cwd = Path.cwd()
    if (cwd / "dataset" / "selected_images").exists():
        return cwd
    return SCRIPT_REPO_ROOT


def fix_yolo_box(xc_bad: float, yc_bad: float, w_bad: float, h_bad: float):
    """
    Recover true normalized YOLO (xc, yc, w, h) coordinates.

    The original labels in lit.zip were computed using (x1, y1, x2, y2)
    as if they were (x1, y1, w, h):
        xc_bad = x1 + x2 / 2,   w_bad = x2
        yc_bad = y1 + y2 / 2,   h_bad = y2

    This function inverts that mistake to recover exact (x1, y1, x2, y2)
    and converts them into valid normalized YOLO format.
    """
    x2 = w_bad
    x1 = xc_bad - (w_bad / 2.0)
    y2 = h_bad
    y1 = yc_bad - (h_bad / 2.0)

    # Clamp to [0.0, 1.0] to prevent minor floating-point overflow
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))

    w_true = x2 - x1
    h_true = y2 - y1
    xc_true = (x1 + x2) / 2.0
    yc_true = (y1 + y2) / 2.0

    return xc_true, yc_true, w_true, h_true


def preprocess_and_split():
    """Fix bounding boxes, preprocess images to 640x640, split train/val, and update data.yaml."""
    repo_root = get_repository_root()
    img_dir = repo_root / "dataset" / "selected_images"
    label_dir = repo_root / "dataset" / "labels"
    old_yaml = repo_root / "dataset" / "data.yaml"
    out_root = repo_root / "datasets" / "prepared_dataset"

    # 1. Verify required input files and folders exist
    for path in (img_dir, label_dir, old_yaml):
        if not os.path.exists(path):
            print(f"Error: Could not find '{path}'.")
            sys.exit(1)

    # 2. Create standard YOLOv8 output folder structure
    for split in ("train", "val"):
        os.makedirs(out_root / "images" / split, exist_ok=True)
        os.makedirs(out_root / "labels" / split, exist_ok=True)

    # 3. Match images with .txt labels (automatically skips unlabeled image_000129.jpg)
    images = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith(".jpg")}
    labels = {os.path.splitext(f)[0] for f in os.listdir(label_dir) if f.lower().endswith(".txt")}
    matched = sorted(images & labels)

    if not matched:
        print("Error: No matching image/label pairs found.")
        sys.exit(1)

    # Deterministic 80/20 split
    random.seed(42)
    random.shuffle(matched)
    split_idx = int(len(matched) * SPLIT_RATIO)
    splits = {
        "train": matched[:split_idx],
        "val": matched[split_idx:],
    }

    total_boxes = 0
    skipped_boxes = 0
    processed_images = 0

    # 4. Preprocess each image and write repaired YOLO label files
    for split_name, stems in splits.items():
        for stem in stems:
            img_src = img_dir / (stem + ".jpg")
            lbl_src = label_dir / (stem + ".txt")

            img = cv2.imread(str(img_src))
            if img is None:
                print(f"Warning: Skipping unreadable image {stem}.jpg")
                continue

            # Preprocess: resize image to 640x640
            resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            img_dst = out_root / "images" / split_name / (stem + ".jpg")
            cv2.imwrite(str(img_dst), resized)
            processed_images += 1

            # Fix bounding boxes and save cleaned label file
            cleaned_lines = []
            try:
                with open(lbl_src, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 5:
                            continue
                        cls_id = int(parts[0])
                        xc_bad, yc_bad, w_bad, h_bad = map(float, parts[1:])
                        xc, yc, w, h = fix_yolo_box(xc_bad, yc_bad, w_bad, h_bad)

                        # Keep only valid positive-area boxes inside [0, 1]
                        if w > 0.0 and h > 0.0:
                            cleaned_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                            total_boxes += 1
                        else:
                            skipped_boxes += 1
            except Exception as exc:
                print(f"Error reading {lbl_src}: {exc}")
                continue

            lbl_dst = out_root / "labels" / split_name / (stem + ".txt")
            with open(lbl_dst, "w", encoding="utf-8") as f:
                f.writelines(cleaned_lines)

    # 5. Generate updated data.yaml inside datasets/prepared_dataset/
    try:
        with open(old_yaml, "r", encoding="utf-8") as f:
            old_cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"Error reading {old_yaml}: {exc}")
        sys.exit(1)

    names = old_cfg.get("names", {})
    new_cfg = {
        "path": str(out_root.relative_to(repo_root)).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "nc": old_cfg.get("nc", len(names)),
        "names": names,
    }

    new_yaml_path = out_root / "data.yaml"
    with open(new_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(new_cfg, f, sort_keys=False)

    print("==========================================")
    print(f"Done! Processed {processed_images} images ({len(splits['train'])} train / {len(splits['val'])} val).")
    print(f"Fixed & saved {total_boxes} valid bounding boxes (skipped {skipped_boxes} invalid).")
    print(f"Updated config saved to: {new_yaml_path}")
    print("==========================================")


if __name__ == "__main__":
    preprocess_and_split()
