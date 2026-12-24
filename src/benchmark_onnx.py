"""ONNX Runtime CPU benchmark with thread tuning and validation recall evaluation."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import yaml

COCO80_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


@dataclass
class ModelVariant:
    """Configuration for a single ONNX model resolution variant."""

    name: str
    path: Path
    imgsz: int


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load EdgeSentinel YAML configuration."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def create_onnx_session(
    model_path: Path,
    intra_op_threads: int,
    inter_op_threads: int = 1,
    provider: str = "CPUExecutionProvider",
) -> ort.InferenceSession:
    """Create an ONNX Runtime session configured with explicit CPU thread counts."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(intra_op_threads)
    opts.inter_op_num_threads = int(inter_op_threads)
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=[provider])


def letterbox_image(
    frame_bgr: np.ndarray,
    imgsz: int,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad an image to (imgsz, imgsz) while preserving aspect ratio."""
    h, w = frame_bgr.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (imgsz - new_w) / 2.0
    pad_h = (imgsz - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (pad_w, pad_h)


def preprocess_frame(frame_bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Convert BGR frame to normalized NCHW float32 tensor for YOLOv8 ONNX."""
    padded, scale, pads = letterbox_image(frame_bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[np.newaxis, ...]), scale, pads


def postprocess_yolov8(
    raw_output: np.ndarray,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    channels_first: bool = True,
) -> list[tuple[int, float, list[float]]]:
    """Decode raw YOLOv8 ONNX output (1, 4+nc, N) and apply class-agnostic NMS."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        return []
    if channels_first:
        preds = preds.T

    if preds.shape[1] <= 4:
        return []

    boxes_xywh_center = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(preds.shape[0]), class_ids]

    keep = confidences >= conf_thresh
    if not np.any(keep):
        return []

    boxes_kept = boxes_xywh_center[keep]
    confs_kept = confidences[keep]
    cids_kept = class_ids[keep]

    x1 = boxes_kept[:, 0] - boxes_kept[:, 2] / 2.0
    y1 = boxes_kept[:, 1] - boxes_kept[:, 3] / 2.0
    w = boxes_kept[:, 2]
    h = boxes_kept[:, 3]
    nms_boxes = np.stack([x1, y1, w, h], axis=1).tolist()

    indices = cv2.dnn.NMSBoxes(nms_boxes, confs_kept.tolist(), conf_thresh, iou_thresh)
    if len(indices) == 0:
        return []

    detections: list[tuple[int, float, list[float]]] = []
    for idx in np.array(indices).flatten():
        bx, by, bw, bh = nms_boxes[idx]
        detections.append(
            (int(cids_kept[idx]), float(confs_kept[idx]), [bx, by, bx + bw, by + bh])
        )
    return detections


def load_video_frames(video_path: Path, max_frames: int) -> list[np.ndarray]:
    """Load up to ``max_frames`` BGR frames from disk, looping if video is shorter."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Benchmark video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames: list[np.ndarray] = []
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No readable frames in video: {video_path}")

    idx = 0
    base_count = len(frames)
    while len(frames) < max_frames:
        frames.append(frames[idx % base_count])
        idx += 1
    return frames


def infer_imgsz_from_session(session: Any, fallback: int = 640) -> int:
    """Infer square input resolution from an ONNX session's input tensor shape."""
    inputs = session.get_inputs()
    if inputs and len(inputs[0].shape) >= 4:
        dim_h = inputs[0].shape[2]
        if isinstance(dim_h, int) and dim_h > 0:
            return dim_h
    return fallback


def benchmark_variant(
    variant: ModelVariant,
    frames: list[np.ndarray],
    intra_op_threads: int,
    inter_op_threads: int = 1,
    warmup_frames: int = 10,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    target_fps: float = 15.0,
    max_latency_ms: float = 65.0,
    session_factory: Any = None,
) -> dict[str, Any]:
    """Run timed ONNX inference over ``frames`` and return summary metrics."""
    if not variant.path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {variant.path}")

    make_session = session_factory or create_onnx_session
    session = make_session(variant.path, intra_op_threads, inter_op_threads)
    input_name = session.get_inputs()[0].name
    imgsz = infer_imgsz_from_session(session, variant.imgsz)

    for frame in frames[: min(warmup_frames, len(frames))]:
        tensor, _, _ = preprocess_frame(frame, imgsz)
        session.run(None, {input_name: tensor})

    e2e_latencies_ms: list[float] = []
    infer_latencies_ms: list[float] = []
    total_detections = 0

    for frame in frames:
        t0 = time.perf_counter()
        tensor, _, _ = preprocess_frame(frame, imgsz)
        t_inf0 = time.perf_counter()
        outputs = session.run(None, {input_name: tensor})
        t_inf1 = time.perf_counter()
        detections = postprocess_yolov8(outputs[0], conf_thresh=conf_thresh, iou_thresh=iou_thresh)
        t1 = time.perf_counter()

        e2e_latencies_ms.append((t1 - t0) * 1000.0)
        infer_latencies_ms.append((t_inf1 - t_inf0) * 1000.0)
        total_detections += len(detections)

    e2e_arr = np.array(e2e_latencies_ms, dtype=np.float64)
    inf_arr = np.array(infer_latencies_ms, dtype=np.float64)
    avg_ms = float(np.mean(e2e_arr))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    model_size_mb = variant.path.stat().st_size / (1024.0 * 1024.0)

    return {
        "model": variant.name,
        "model_path": variant.path.as_posix(),
        "imgsz": imgsz,
        "intra_op_threads": intra_op_threads,
        "frames": len(frames),
        "avg_latency_ms": round(avg_ms, 2),
        "infer_only_ms": round(float(np.mean(inf_arr)), 2),
        "p50_ms": round(float(np.percentile(e2e_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(e2e_arr, 95)), 2),
        "fps": round(fps, 2),
        "total_detections": total_detections,
        "avg_detections_per_frame": round(total_detections / len(frames), 3),
        "model_size_mb": round(model_size_mb, 2),
        "kpi_pass": bool(fps >= target_fps and avg_ms < max_latency_ms),
        "cpu_cores": os.cpu_count() or 0,
        "machine": platform.machine(),
    }


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_val_recall(
    variant: ModelVariant,
    dataset_dir: Path,
    intra_op_threads: int = 4,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    match_iou: float = 0.50,
    session_factory: Any = None,
) -> dict[str, Any]:
    """Evaluate precision and recall on labeled validation images matched by class name."""
    yaml_path = dataset_dir / "data.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    val_names_raw = cfg.get("names", {})
    if isinstance(val_names_raw, list):
        val_names = {idx: str(name) for idx, name in enumerate(val_names_raw)}
    else:
        val_names = {int(k): str(v) for k, v in val_names_raw.items()}

    img_dir = dataset_dir / "images" / "val"
    lbl_dir = dataset_dir / "labels" / "val"
    if not img_dir.is_dir():
        img_dir = dataset_dir / "images"
        lbl_dir = dataset_dir / "labels"

    make_session = session_factory or create_onnx_session
    session = make_session(variant.path, intra_op_threads, 1)
    input_name = session.get_inputs()[0].name
    imgsz = infer_imgsz_from_session(session, variant.imgsz)

    total_gt = 0
    total_pred = 0
    true_positives = 0

    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        orig_h, orig_w = frame.shape[:2]

        gt_boxes: list[tuple[str, list[float]]] = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            cls_name = val_names.get(cid, str(cid))
            gt_boxes.append((
                cls_name,
                [(xc - bw / 2.0) * orig_w, (yc - bh / 2.0) * orig_h,
                 (xc + bw / 2.0) * orig_w, (yc + bh / 2.0) * orig_h],
            ))
        total_gt += len(gt_boxes)

        tensor, scale, (pad_w, pad_h) = preprocess_frame(frame, imgsz)
        outputs = session.run(None, {input_name: tensor})
        preds = postprocess_yolov8(outputs[0], conf_thresh=conf_thresh, iou_thresh=iou_thresh)

        matched_gt: set[int] = set()
        for coco_cid, _conf, box in sorted(preds, key=lambda x: x[1], reverse=True):
            pred_name = COCO80_NAMES[coco_cid] if 0 <= coco_cid < len(COCO80_NAMES) else str(coco_cid)
            if pred_name not in val_names.values():
                continue
            total_pred += 1
            orig_box = [
                (box[0] - pad_w) / scale,
                (box[1] - pad_h) / scale,
                (box[2] - pad_w) / scale,
                (box[3] - pad_h) / scale,
            ]
            best_iou = 0.0
            best_idx = -1
            for gt_idx, (gt_name, gt_box) in enumerate(gt_boxes):
                if gt_idx in matched_gt or gt_name != pred_name:
                    continue
                iou = compute_iou(orig_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gt_idx
            if best_idx >= 0 and best_iou >= match_iou:
                matched_gt.add(best_idx)
                true_positives += 1

    precision = true_positives / total_pred if total_pred > 0 else 0.0
    recall = true_positives / total_gt if total_gt > 0 else 0.0
    return {
        "model": variant.name,
        "imgsz": imgsz,
        "gt_boxes": total_gt,
        "matched_predictions": total_pred,
        "true_positives": true_positives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def write_csv_rows(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write benchmark or evaluation rows to CSV, creating parent directories."""
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_variants(
    cfg: dict[str, Any],
    model_override: str | None = None,
    imgsz_override: int | None = None,
) -> list[ModelVariant]:
    """Build target model variants from config, honoring ``--model`` CLI override."""
    if model_override:
        model_path = Path(model_override)
        inferred_size = imgsz_override
        if inferred_size is None:
            for item in cfg.get("model", {}).get("variants", []):
                if Path(item["path"]).name == model_path.name:
                    inferred_size = int(item["imgsz"])
                    break
        return [ModelVariant(name=model_path.stem, path=model_path, imgsz=inferred_size or 416)]

    variants: list[ModelVariant] = []
    for item in cfg.get("model", {}).get("variants", []):
        size = int(imgsz_override or item["imgsz"])
        variants.append(ModelVariant(name=item["name"], path=Path(item["path"]), imgsz=size))
    return variants


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the ONNX Runtime benchmark suite."""
    parser = argparse.ArgumentParser(description="Benchmark EdgeSentinel ONNX models on CPU.")
    parser.add_argument("--config", default="configs/edgesentinel.yaml", help="Path to YAML config.")
    parser.add_argument("--model", default=None, help="Override path to a specific .onnx model.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override input image size.")
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=None,
        help="intra_op_threads values to sweep (e.g., 1 2 4).",
    )
    parser.add_argument("--video", default=None, help="Override input benchmark video path.")
    parser.add_argument("--frames", type=int, default=None, help="Number of frames to benchmark.")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup frames before timing.")
    parser.add_argument("--output", default=None, help="Output CSV path for benchmark results.")
    parser.add_argument("--val-metrics-output", default=None, help="Optional CSV output for val recall.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute ONNX Runtime benchmarks and optionally validation recall comparison."""
    args = parse_args(argv)
    cfg = load_config(args.config)

    model_cfg = cfg.get("model", {})
    runtime_cfg = cfg.get("runtime", {})
    bench_cfg = cfg.get("benchmark", {})
    kpi_cfg = cfg.get("kpi", {})

    variants = resolve_variants(cfg, model_override=args.model, imgsz_override=args.imgsz)
    thread_sweep = args.threads or [int(t) for t in runtime_cfg.get("thread_sweep", [1, 2, 4])]
    inter_op = int(runtime_cfg.get("inter_op_threads", 1))
    video_path = Path(args.video or bench_cfg.get("video_path", "datasets/videos/outdoor.mp4"))
    max_frames = int(args.frames or bench_cfg.get("max_frames", 500))
    warmup = int(args.warmup if args.warmup is not None else bench_cfg.get("warmup_frames", 10))
    output_csv = Path(args.output or bench_cfg.get("output_csv", "outputs/benchmark.csv"))
    conf = float(model_cfg.get("confidence", 0.25))
    iou = float(model_cfg.get("iou", 0.45))
    target_fps = float(kpi_cfg.get("target_fps", 15.0))
    max_lat_ms = float(kpi_cfg.get("max_latency_ms", 65.0))

    frames = load_video_frames(video_path, max_frames=max_frames)
    rows: list[dict[str, Any]] = []

    for variant in variants:
        for threads in thread_sweep:
            row = benchmark_variant(
                variant=variant,
                frames=frames,
                intra_op_threads=threads,
                inter_op_threads=inter_op,
                warmup_frames=warmup,
                conf_thresh=conf,
                iou_thresh=iou,
                target_fps=target_fps,
                max_latency_ms=max_lat_ms,
            )
            rows.append(row)
            print(
                f"{row['model']} | imgsz={row['imgsz']} | threads={row['intra_op_threads']} "
                f"| fps={row['fps']} | avg_ms={row['avg_latency_ms']} | p95_ms={row['p95_ms']} "
                f"| kpi_pass={row['kpi_pass']}"
            )

    write_csv_rows(rows, output_csv)
    print(f"Saved benchmark log: {output_csv}")

    val_out = args.val_metrics_output or bench_cfg.get("val_metrics_csv")
    val_dir = Path(bench_cfg.get("val_dataset_dir", "datasets/prepared_dataset"))
    if val_out and val_dir.is_dir():
        val_rows = [
            evaluate_val_recall(variant, val_dir, intra_op_threads=max(thread_sweep), conf_thresh=conf, iou_thresh=iou)
            for variant in variants
        ]
        write_csv_rows(val_rows, Path(val_out))
        for vrow in val_rows:
            print(
                f"VAL {vrow['model']} | imgsz={vrow['imgsz']} | "
                f"precision={vrow['precision']} | recall={vrow['recall']} "
                f"({vrow['true_positives']}/{vrow['gt_boxes']})"
            )
        print(f"Saved validation metrics: {val_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
