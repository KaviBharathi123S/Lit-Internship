from pathlib import Path
import cv2
import yaml

base = Path("datasets/phase1_clean")
images = base / "images"
labels = base / "labels"
output = Path("datasets/preview_phase1")

output.mkdir(parents=True, exist_ok=True)

with open(base / "data.yaml") as f:
    names = yaml.safe_load(f)["names"]

count = 0

for path in images.iterdir():
    if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        continue

    img = cv2.imread(str(path))
    label = labels / (path.stem + ".txt")

    if img is None or not label.exists():
        continue

    H, W = img.shape[:2]

    for line in label.read_text().splitlines():
        if not line.strip():
            continue

        c, x, y, w, h = map(float, line.split())
        c = int(c)

        x1 = max(0, int((x - w / 2) * W))
        y1 = max(0, int((y - h / 2) * H))
        x2 = min(W - 1, int((x + w / 2) * W))
        y2 = min(H - 1, int((y + h / 2) * H))

        name = names[c] if isinstance(names, list) else names.get(c, str(c))

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, name, (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    if cv2.imwrite(str(output / path.name), img):
        count += 1

print("Preview images saved:", count)