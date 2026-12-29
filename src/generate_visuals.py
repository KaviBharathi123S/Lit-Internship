"""Generate RAW vs RECOVERED and 320/416/640 detection comparison screenshots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.benchmark_onnx import (
    COCO80_NAMES,
    create_onnx_session,
    infer_imgsz_from_session,
    postprocess_yolov8,
    preprocess_frame,
)


def _load_class_names(yaml_path: Path) -> dict[int, str]:
    """Load class ID to name mapping from a YOLO data.yaml file."""
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = cfg.get("names", {})
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def _draw_yolo_boxes(
    image: np.ndarray,
    boxes: list[tuple[str, tuple[int, int, int, int]]],
    color: tuple[int, int, int],
) -> np.ndarray:
    """Draw labeled bounding boxes onto a copy of ``image``."""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    for label, (x1, y1, x2, y2) in boxes:
        cx1 = max(0, min(w - 1, x1))
        cy1 = max(0, min(h - 1, y1))
        cx2 = max(0, min(w - 1, x2))
        cy2 = max(0, min(h - 1, y2))
        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(cy1 - 6, th + 6)
        cv2.rectangle(canvas, (cx1, ty - th - 4), (min(w - 1, cx1 + tw + 6), ty + 2), color, -1)
        text_color = (255, 255, 255) if color == (0, 0, 220) else (0, 0, 0)
        cv2.putText(canvas, label, (cx1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
    return canvas


def _add_banner(image: np.ndarray, title: str, bg_color: tuple[int, int, int]) -> np.ndarray:
    """Prepend a crisp header banner above an image panel."""
    banner_h = 38
    banner = np.full((banner_h, image.shape[1], 3), bg_color, dtype=np.uint8)
    cv2.putText(banner, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([banner, image])


def render_raw_vs_recovered(
    image_path: Path,
    label_path: Path,
    yaml_path: Path,
    out_path: Path,
) -> Path:
    """Render side-by-side RAW (upstream coordinate bug) vs RECOVERED bounding boxes."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    names = _load_class_names(yaml_path)

    raw_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    rec_boxes: list[tuple[str, tuple[int, int, int, int]]] = []

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        cls_name = names.get(cid, str(cid))

        # Recovered box (pixel corners)
        rx1 = int((xc - bw / 2.0) * w)
        ry1 = int((yc - bh / 2.0) * h)
        rx2 = int((xc + bw / 2.0) * w)
        ry2 = int((yc + bh / 2.0) * h)
        rec_boxes.append((cls_name, (rx1, ry1, rx2, ry2)))

        # Upstream buggy encoding: xc_bad = x1 + x2/2, w_bad = x2
        x1_norm, y1_norm = xc - bw / 2.0, yc - bh / 2.0
        x2_norm, y2_norm = xc + bw / 2.0, yc + bh / 2.0
        xc_bad = x1_norm + x2_norm / 2.0
        yc_bad = y1_norm + y2_norm / 2.0
        w_bad, h_bad = x2_norm, y2_norm

        bx1 = int((xc_bad - w_bad / 2.0) * w)
        by1 = int((yc_bad - h_bad / 2.0) * h)
        bx2 = int((xc_bad + w_bad / 2.0) * w)
        by2 = int((yc_bad + h_bad / 2.0) * h)
        raw_boxes.append((f"{cls_name} (bug)", (bx1, by1, bx2, by2)))

    raw_panel = _add_banner(_draw_yolo_boxes(img, raw_boxes, (0, 0, 220)), "RAW: Upstream Coordinate Bug", (35, 35, 160))
    rec_panel = _add_banner(_draw_yolo_boxes(img, rec_boxes, (0, 220, 0)), "RECOVERED: fix_yolo_box()", (30, 120, 30))

    divider = np.full((raw_panel.shape[0], 8, 3), (240, 240, 240), dtype=np.uint8)
    combined = np.hstack([raw_panel, divider, rec_panel])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)
    return out_path


def render_resolution_detections(
    image_path: Path,
    model_specs: list[tuple[str, Path]],
    out_path: Path,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> Path:
    """Render side-by-side annotated detections across 320 / 416 / 640 ONNX models."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    base_img = cv2.resize(img, (520, 520), interpolation=cv2.INTER_AREA)
    bh, bw = base_img.shape[:2]

    panels: list[np.ndarray] = []
    for label, model_path in model_specs:
        session = create_onnx_session(model_path, intra_op_threads=2)
        input_name = session.get_inputs()[0].name
        imgsz = infer_imgsz_from_session(session, 416)
        tensor, scale, (pad_w, pad_h) = preprocess_frame(base_img, imgsz)
        outputs = session.run(None, {input_name: tensor})
        dets = postprocess_yolov8(outputs[0], conf_thresh=conf_thresh, iou_thresh=iou_thresh)

        drawn: list[tuple[str, tuple[int, int, int, int]]] = []
        for cid, conf, box in dets:
            name = COCO80_NAMES[cid] if 0 <= cid < len(COCO80_NAMES) else str(cid)
            x1 = max(0, int((box[0] - pad_w) / scale))
            y1 = max(0, int((box[1] - pad_h) / scale))
            x2 = min(bw - 1, int((box[2] - pad_w) / scale))
            y2 = min(bh - 1, int((box[3] - pad_h) / scale))
            drawn.append((f"{name} {conf:.2f}", (x1, y1, x2, y2)))

        panel = _draw_yolo_boxes(base_img, drawn, (0, 215, 255))
        panels.append(_add_banner(panel, f"{label} ({len(dets)} dets)", (40, 40, 40)))

    divider = np.full((panels[0].shape[0], 6, 3), (235, 235, 235), dtype=np.uint8)
    stitched = panels[0]
    for panel in panels[1:]:
        stitched = np.hstack([stitched, divider, panel])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), stitched)
    return out_path


def main(argv: list[str] | None = None) -> int:
    """Generate both comparison visualizations in docs/images/."""
    parser = argparse.ArgumentParser(description="Generate EdgeSentinel comparison visuals.")
    parser.add_argument("--out-dir", default="docs/images", help="Destination directory for PNGs.")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)

    raw_vs_rec = render_raw_vs_recovered(
        image_path=Path("datasets/phase1_clean/images/image_000002.jpg"),
        label_path=Path("datasets/phase1_clean/labels/image_000002.txt"),
        yaml_path=Path("datasets/phase1_clean/data.yaml"),
        out_path=out_dir / "raw_vs_recovered_comparison.png",
    )
    print(f"Saved: {raw_vs_rec}")

    res_det = render_resolution_detections(
        image_path=Path("datasets/prepared_dataset/images/val/image_000004.jpg"),
        model_specs=[
            ("320x320 ONNX", Path("models/yolov8n_320.onnx")),
            ("416x416 ONNX", Path("models/yolov8n_416.onnx")),
            ("640x640 ONNX", Path("models/yolov8n.onnx")),
        ],
        out_path=out_dir / "resolution_detections_comparison.png",
    )
    print(f"Saved: {res_det}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
