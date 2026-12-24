##YOLO Bounding Box Annotation Validator
import os
import sys
import cv2
import yaml

# Paths relative to repository root
DATASET_DIR = os.path.join("datasets", "prepared_dataset")
YAML_PATH = os.path.join(DATASET_DIR, "data.yaml")
PREVIEW_DIR = os.path.join("datasets", "preview_verified")
SPLITS = ("train", "val")


def get_class_name(names, cid: int) -> str:
    """Safely look up a class name whether data.yaml uses a dict or a list."""
    if isinstance(names, dict):
        return str(names.get(cid, names.get(str(cid), cid)))
    if isinstance(names, list) and 0 <= cid < len(names):
        return str(names[cid])
    return str(cid)


def verify_boxes():
    """Draw repaired YOLO bounding boxes and class IDs onto all preprocessed images."""
    # 1. Verify required paths exist
    required_paths = [YAML_PATH] + [
        os.path.join(DATASET_DIR, sub, split)
        for sub in ("images", "labels")
        for split in SPLITS
    ]
    for path in required_paths:
        if not os.path.exists(path):
            print(f"Error: Could not find '{path}'. Run python src/preprocess_and_split.py first.")
            sys.exit(1)

    os.makedirs(PREVIEW_DIR, exist_ok=True)

    # 2. Load class names from datasets/prepared_dataset/data.yaml
    try:
        with open(YAML_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"Error reading {YAML_PATH}: {exc}")
        sys.exit(1)

    names = cfg.get("names", {})

    # 3. Collect all preprocessed images across both train and val splits
    all_items = []
    for split in SPLITS:
        img_dir = os.path.join(DATASET_DIR, "images", split)
        lbl_dir = os.path.join(DATASET_DIR, "labels", split)
        for f in sorted(os.listdir(img_dir)):
            if f.lower().endswith(".jpg"):
                all_items.append((img_dir, lbl_dir, f))

    if not all_items:
        print(f"Error: No .jpg images found in '{DATASET_DIR}/images/'.")
        sys.exit(1)

    saved_count = 0

    for img_dir, lbl_dir, img_name in all_items:
        img_path = os.path.join(img_dir, img_name)
        lbl_path = os.path.join(lbl_dir, os.path.splitext(img_name)[0] + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read {img_path}")
            continue

        h, w, _ = img.shape

        # 4. Read YOLO bounding boxes and draw them onto the image
        if os.path.exists(lbl_path):
            try:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 5:
                            continue

                        cls_id = int(parts[0])
                        xc, yc, bw, bh = map(float, parts[1:])

                        # Convert normalized YOLO (xc, yc, w, h) back to pixel corners
                        x1 = max(0, int((xc - bw / 2.0) * w))
                        y1 = max(0, int((yc - bh / 2.0) * h))
                        x2 = min(w - 1, int((xc + bw / 2.0) * w))
                        y2 = min(h - 1, int((yc + bh / 2.0) * h))

                        label_text = f"{cls_id}: {get_class_name(names, cls_id)}"

                        # Draw green bounding box
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        # Draw readable label tag above the box
                        (tw, th), _ = cv2.getTextSize(
                            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                        )
                        text_y = max(y1 - 6, th + 6)
                        cv2.rectangle(
                            img,
                            (x1, text_y - th - 4),
                            (x1 + tw + 4, text_y + 2),
                            (0, 255, 0),
                            -1,
                        )
                        cv2.putText(
                            img,
                            label_text,
                            (x1 + 2, text_y - 2),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 0),
                            1,
                            cv2.LINE_AA,
                        )
            except Exception as exc:
                print(f"Error reading {lbl_path}: {exc}")
                continue

        out_path = os.path.join(PREVIEW_DIR, img_name)
        cv2.imwrite(out_path, img)
        saved_count += 1

    print("==========================================")
    print(f"Saved {saved_count} verified preview images to '{PREVIEW_DIR}/'.")
    print("Open the preview folder to inspect the boxes!")
    print("==========================================")


if __name__ == "__main__":
    verify_boxes()
