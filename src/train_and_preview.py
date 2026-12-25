from __future__ import annotations

import time
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = PROJECT_ROOT / "datasets" / "prepared_dataset" / "data.yaml"
PREPARED_DATASET_DIR = PROJECT_ROOT / "datasets" / "prepared_dataset"
IMAGE_DIR = PROJECT_ROOT / "datasets" / "phase1_clean" / "images"
PREVIEW_DIR = PROJECT_ROOT / "datasets" / "preview_verified"
TRAIN_PROJECT = PROJECT_ROOT / "runs" / "train"
TRAIN_NAME = "edgesentinel_320"

EPOCHS = 50
IMGSZ = 320
BATCH = 8
CONF = 0.25
TARGET_FPS = 15
MAX_LATENCY_MS = 65
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def train_model() -> Path:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    training_config = (
        TRAIN_PROJECT / TRAIN_NAME / "data.yaml"
    )
    training_config.parent.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8")) or {}
    config["path"] = PREPARED_DATASET_DIR.as_posix()
    training_config.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(training_config),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device="cpu",
        workers=0,
        project=str(TRAIN_PROJECT),
        name=TRAIN_NAME,
        exist_ok=True,
        pretrained=True,
        patience=10,
        plots=False,
        verbose=False,
    )

    best_model = Path(model.trainer.best)
    if not best_model.is_file():
        raise FileNotFoundError(f"Trained model not found: {best_model}")

    print("Trained model:", best_model)
    return best_model


def clear_old_previews() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    for path in PREVIEW_DIR.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            path.unlink()


def draw_metrics(
    frame: cv2.Mat,
    inference_fps: float,
    inference_latency_ms: float,
) -> cv2.Mat:
    cv2.putText(
        frame,
        f"FPS: {inference_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Latency: {inference_latency_ms:.1f} ms",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    return frame


def preview_all_images(model_path: Path) -> tuple[int, float, float]:
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    image_paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise RuntimeError(f"No images found in: {IMAGE_DIR}")

    clear_old_previews()

    model = YOLO(str(model_path), task="detect")
    model.predict(
        source=str(image_paths[0]),
        imgsz=IMGSZ,
        conf=CONF,
        verbose=False,
    )

    total_inference_time = 0.0
    saved_count = 0

    for image_path in image_paths:
        inference_start = time.perf_counter()
        results = model.predict(
            source=str(image_path),
            imgsz=IMGSZ,
            conf=CONF,
            verbose=False,
        )
        inference_time = time.perf_counter() - inference_start
        total_inference_time += inference_time

        inference_fps = 1 / inference_time if inference_time > 0 else 0
        inference_latency_ms = inference_time * 1000

        annotated = results[0].plot()
        annotated = draw_metrics(
            annotated,
            inference_fps,
            inference_latency_ms,
        )

        output_path = PREVIEW_DIR / image_path.name
        if not cv2.imwrite(str(output_path), annotated):
            raise RuntimeError(f"Could not save preview: {output_path}")
        saved_count += 1

    average_latency_ms = (
        total_inference_time * 1000 / saved_count
        if saved_count > 0
        else 0
    )
    average_fps = (
        saved_count / total_inference_time
        if total_inference_time > 0
        else 0
    )

    return saved_count, average_fps, average_latency_ms


def main() -> int:
    best_model = train_model()
    saved_count, average_fps, average_latency_ms = preview_all_images(
        best_model
    )

    print("Preview directory:", PREVIEW_DIR)
    print("Saved previews:", saved_count)
    print("Average FPS:", round(average_fps, 2))
    print("Average latency:", round(average_latency_ms, 2), "ms")
    print(
        "KPI:",
        "PASS" if (
            average_fps >= TARGET_FPS
            and average_latency_ms < MAX_LATENCY_MS
        ) else "NOT MET",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
