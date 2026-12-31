
from pathlib import Path

LABEL_DIR = Path("datasets/phase1_clean/labels")
OUTPUT_DIR = Path("datasets/phase1_clean/labels_corrected")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

corrected_count = 0

for file in LABEL_DIR.glob("*.txt"):
    corrected_lines = []

    for line in file.read_text().splitlines():
        values = line.split()

        if len(values) != 5:
            corrected_lines.append(line)
            continue

        cls, cx, cy, w, h = values

        cx, cy, w, h = map(float, (cx, cy, w, h))

        # Convert YOLO format into box boundaries
        left = cx - w / 2
        right = cx + w / 2
        top = cy - h / 2
        bottom = cy + h / 2

        # Clamp boundaries to [0, 1]
        new_left = max(0.0, left)
        new_right = min(1.0, right)
        new_top = max(0.0, top)
        new_bottom = min(1.0, bottom)

        # Convert boundaries back to YOLO format
        new_cx = (new_left + new_right) / 2
        new_cy = (new_top + new_bottom) / 2
        new_w = new_right - new_left
        new_h = new_bottom - new_top

        if (new_left != left or new_right != right or
                new_top != top or new_bottom != bottom):
            corrected_count += 1

        corrected_lines.append(
            f"{cls} {new_cx:.6f} {new_cy:.6f} "
            f"{new_w:.6f} {new_h:.6f}"
        )

    output_file = OUTPUT_DIR / file.name
    output_file.write_text("\n".join(corrected_lines) +
                           ("\n" if corrected_lines else ""))

print("Correction completed!")
print("Corrected bounding boxes:", corrected_count)
print("Output folder:", OUTPUT_DIR)
