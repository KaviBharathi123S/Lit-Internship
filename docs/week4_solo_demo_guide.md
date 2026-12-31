# Week 4 — Solo End-to-End Integration Demo Guide

Run all 5 Week 4 deliverables (**M1–M5**) yourself in VS Code using [`src/week4_zone_demo.py`](../src/week4_zone_demo.py) and [`src/backend/app.py`](../src/backend/app.py).

---

## One-Time Setup (VS Code Terminal)
```powershell
git checkout feat/week4-integration-demo
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Optional: if you want a live GUI window for `--show` webcam mode, run `pip uninstall -y opencv-python-headless` then `pip install opencv-python>=4.8.0`.)*

---

## Option A: Two-Terminal Live HTTP Demo (Recommended for Mentor Review)

### Terminal 1 — Start Your FastAPI Event Receiver (M5)
```powershell
python -m src.backend.app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000/docs`** in your browser to show Swagger UI and `/schema`.

### Terminal 2 — Run Detection + Polygon Zone + Event Posting (M1–M4)
Clear any old demo events first, then run the full scenario suite (positive intrusion image, negative clear image, and 60 frames of `outdoor.mp4`):
```powershell
Invoke-RestMethod -Method Delete -Uri http://127.0.0.1:8000/events
python -m src.week4_zone_demo --scenario-demo
```

### Inspect Live Results (Right in VS Code & Browser)
```powershell
# View positive (RED intrusion) & negative (GREEN outside-zone) screenshots
code outputs/week4_demo/positive_intrusion.png
code outputs/week4_demo/negative_clear.png

# Inspect stored events & live counts from FastAPI
Invoke-RestMethod -Uri http://127.0.0.1:8000/events/stats
Invoke-RestMethod -Uri "http://127.0.0.1:8000/events?inside_zone=true&limit=5"
```

---

## Option B: Single-Command Demo (In-Process FastAPI)
If you want to run everything in one terminal without launching a separate server process:
```powershell
python -m src.week4_zone_demo --scenario-demo --in-process
```

---

## Option C: Test Your Own Photo or Live Webcam With Restricted Zone
- **Custom image** (while Terminal 1 server is running):
  ```powershell
  python -m src.week4_zone_demo --source "C:\Users\stewa\Downloads\your_image.jpg"
  ```
- **Live webcam** (with `opencv-python` GUI installed):
  ```powershell
  python -m src.week4_zone_demo --source 0 --max-frames 200 --show
  ```
  Press **`Q`** to stop early; every detection posts live to `http://127.0.0.1:8000/events`.

---

## What Each Week 4 Deliverable Maps To During Your Demo
1. **Object detection (`M3`):** `models/yolov8n_416.onnx` via `Detector` extracts `class_name`, `confidence`, `bbox`, and bottom-center `coordinates`.
2. **Polygon zone detection (`M4`):** `configs/zone_demo.yaml` draws the restricted polygon (`cv2.polylines`) and checks `cv2.pointPolygonTest` (`[INTRUSION]` in red vs `[OUTSIDE]` in green).
3. **Structured events (`M1`):** `build_zone_event()` creates JSON matching `schemas/zone_event.schema.json`.
4. **Positive & negative scenarios (`M2`):** `image_000002.jpg` triggers intrusion (`inside_zone=True`, `severity="high"`), while `image_000019.jpg` clears (`inside_zone=False`, `severity="low"`).
5. **FastAPI receiver (`M5`):** `src/backend/app.py` validates, stores (`outputs/events.jsonl`), and aggregates via `/events`, `/events/stats`, and `/docs`.
