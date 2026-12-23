##Phase 1 Clean Dataset Builder
import hashlib
import os
import shutil
import sys
import yaml

# Source paths from your existing lit.zip extraction
SRC_IMG_DIR = "dataset/selected_images"
SRC_LBL_DIR = "dataset/labels"
SRC_YAML = "dataset/data.yaml"

# Required Week 2 output paths (never touches datasets/phase1_test/)
OUT_ROOT = os.path.join("datasets", "phase1_clean")
OUT_IMG_DIR = os.path.join(OUT_ROOT, "images")
OUT_LBL_DIR = os.path.join(OUT_ROOT, "labels")
OUT_YAML = os.path.join(OUT_ROOT, "data.yaml")
OUT_CLASSES = os.path.join(OUT_ROOT, "classes.txt")

TARGET_UNIQUE_COUNT = 100


def compute_sha256(file_path: str) -> str:
    """Compute the SHA-256 hash of a file in chunks."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def fix_yolo_box(xc_bad: float, yc_bad: float, w_bad: float, h_bad: float):
    """
    Invert the upstream converter bug:
        (x1 + x2/2, y1 + y2/2, x2, y2) -> standard YOLO (cx, cy, w, h).
    """
    x2 = w_bad
    x1 = xc_bad - (w_bad / 2.0)
    y2 = h_bad
    y1 = yc_bad - (h_bad / 2.0)

    # Clamp corners strictly inside [0.0, 1.0]
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))

    w_true = x2 - x1
    h_true = y2 - y1
    xc_true = (x1 + x2) / 2.0
    yc_true = (y1 + y2) / 2.0

    return xc_true, yc_true, w_true, h_true


def is_valid_yolo_box(xc: float, yc: float, w: float, h: float) -> bool:
    """Verify center, size, and implied box corners are strictly within [0.0, 1.0]."""
    eps = 1e-6
    return (
        0.0 <= xc <= 1.0
        and 0.0 <= yc <= 1.0
        and 0.0 < w <= 1.0
        and 0.0 < h <= 1.0
        and (xc - w / 2.0) >= -eps
        and (xc + w / 2.0) <= 1.0 + eps
        and (yc - h / 2.0) >= -eps
        and (yc + h / 2.0) <= 1.0 + eps
    )


def build_phase1_clean():
    """Deduplicate by SHA-256, repair labels, and write datasets/phase1_clean/."""
    # 1. Verify source files exist
    for path in (SRC_IMG_DIR, SRC_LBL_DIR, SRC_YAML):
        if not os.path.exists(path):
            print(f"Error: Could not find '{path}'. Make sure you run this from the repository root.")
            sys.exit(1)

    # 2. Prepare clean output directories
    if os.path.exists(OUT_ROOT):
        shutil.rmtree(OUT_ROOT)
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUT_LBL_DIR, exist_ok=True)

    # 3. Scan source images and labels
    img_files = sorted(
        f for f in os.listdir(SRC_IMG_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    lbl_stems = {
        os.path.splitext(f)[0]
        for f in os.listdir(SRC_LBL_DIR)
        if f.lower().endswith(".txt")
    }

    # Prioritize labeled images first when deduplicating so we keep labeled copies
    labeled_imgs = [f for f in img_files if os.path.splitext(f)[0] in lbl_stems]
    unlabeled_imgs = [f for f in img_files if os.path.splitext(f)[0] not in lbl_stems]
    ordered_imgs = labeled_imgs + unlabeled_imgs

    seen_hashes = {}
    duplicates = []
    unique_labeled = []
    unique_unlabeled = []

    for img_name in ordered_imgs:
        img_path = os.path.join(SRC_IMG_DIR, img_name)
        stem = os.path.splitext(img_name)[0]
        try:
            digest = compute_sha256(img_path)
        except Exception as exc:
            print(f"Warning: Could not hash {img_name}: {exc}")
            continue

        if digest in seen_hashes:
            duplicates.append((img_name, seen_hashes[digest]))
            continue

        seen_hashes[digest] = img_name
        if stem in lbl_stems:
            unique_labeled.append(img_name)
        else:
            unique_unlabeled.append(img_name)

    # 4. Copy unique labeled images and write repaired YOLO labels
    total_boxes = 0
    out_of_range_boxes = 0
    used_class_ids = set()

    for img_name in unique_labeled:
        stem = os.path.splitext(img_name)[0]
        src_img = os.path.join(SRC_IMG_DIR, img_name)
        src_lbl = os.path.join(SRC_LBL_DIR, stem + ".txt")

        shutil.copy2(src_img, os.path.join(OUT_IMG_DIR, img_name))

        repaired_lines = []
        try:
            with open(src_lbl, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls_id = int(parts[0])
                    xc_b, yc_b, w_b, h_b = map(float, parts[1:])
                    xc, yc, w, h = fix_yolo_box(xc_b, yc_b, w_b, h_b)

                    if is_valid_yolo_box(xc, yc, w, h):
                        repaired_lines.append(
                            f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"
                        )
                        total_boxes += 1
                        used_class_ids.add(cls_id)
                    else:
                        out_of_range_boxes += 1
        except Exception as exc:
            print(f"Error processing label {src_lbl}: {exc}")
            continue

        dst_lbl = os.path.join(OUT_LBL_DIR, stem + ".txt")
        with open(dst_lbl, "w", encoding="utf-8") as f:
            f.writelines(repaired_lines)

    # 5. Write data.yaml and classes.txt into datasets/phase1_clean/
    try:
        with open(SRC_YAML, "r", encoding="utf-8") as f:
            src_cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"Error reading {SRC_YAML}: {exc}")
        sys.exit(1)

    names = src_cfg.get("names", {})
    clean_cfg = {
        "path": OUT_ROOT.replace("\\", "/"),
        "train": "images",
        "val": "images",
        "nc": src_cfg.get("nc", len(names)),
        "names": names,
    }

    with open(OUT_YAML, "w", encoding="utf-8") as f:
        yaml.dump(clean_cfg, f, sort_keys=False)

    # Also save classes.txt in class-ID order
    with open(OUT_CLASSES, "w", encoding="utf-8") as f:
        if isinstance(names, dict):
            for cid in sorted(names.keys(), key=int):
                f.write(f"{names[cid]}\n")
        elif isinstance(names, list):
            for name in names:
                f.write(f"{name}\n")

    # 6. Print Week 2 QA Gate Summary
    print("====================================================")
    print("         WEEK 2 QA GATE REPORT (phase1_clean)       ")
    print("====================================================")
    print(f"Source images scanned     : {len(img_files)}")
    print(f"Exact SHA-256 duplicates  : {len(duplicates)} (removed)")
    print(f"Unique LABELED images     : {len(unique_labeled)} / {TARGET_UNIQUE_COUNT}")
    print(f"Unique UNLABELED images   : {len(unique_unlabeled)}")
    if unique_unlabeled:
        print(f"  -> Unlabeled list       : {unique_unlabeled}")
    print(f"Matched labels written    : {len(unique_labeled)}")
    print(f"Valid repaired boxes      : {total_boxes}")
    print(f"Out-of-range boxes        : {out_of_range_boxes}")
    print(f"Active class IDs found    : {len(used_class_ids)} -> {sorted(used_class_ids)}")
    print(f"data.yaml exists          : {os.path.exists(OUT_YAML)}")
    print(f"classes.txt exists        : {os.path.exists(OUT_CLASSES)}")
    print("====================================================")

    shortfall = TARGET_UNIQUE_COUNT - len(unique_labeled)
    if shortfall > 0:
        print(f"NEXT ACTION: You need {shortfall} more unique labeled images to reach {TARGET_UNIQUE_COUNT}.")
    else:
        print("SUCCESS: You already meet the 100 unique labeled images QA gate!")


if __name__ == "__main__":
    build_phase1_clean()
