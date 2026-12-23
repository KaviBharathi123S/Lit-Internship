
from pathlib import Path

# Dataset folders
IMAGE_DIR = Path("datasets/phase1_clean/images")
LABEL_DIR = Path("datasets/phase1_clean/labels")

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Find images and labels
images = [
    p for p in IMAGE_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
]

labels = list(LABEL_DIR.glob("*.txt"))

image_stems = {p.stem for p in images}
label_stems = {p.stem for p in labels}

# Find missing and extra labels
missing_labels = image_stems - label_stems
extra_labels = label_stems - image_stems

print("========== DATASET PAIR VERIFICATION ==========")
print("Total images:", len(images))
print("Total labels:", len(labels))
print("Valid pairs:", len(image_stems & label_stems))
print("Missing labels:", len(missing_labels))
print("Extra labels:", len(extra_labels))

if missing_labels:
    print("\nImages without labels:")
    for name in sorted(missing_labels):
        print(name)

if extra_labels:
    print("\nLabels without images:")
    for name in sorted(extra_labels):
        print(name)

if not missing_labels and not extra_labels:
    print("\nSUCCESS: All image-label filenames match!")
else:
    print("\nWARNING: Dataset pairing needs correction.")
