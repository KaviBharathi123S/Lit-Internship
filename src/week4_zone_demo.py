"""Week 4 solo integration demo: ONNX detection -> polygon zone check -> FastAPI events."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import yaml

from src.lakshana.inference_utils import COCO80_NAMES, Detector, resolve_class_ids

HEADLESS = any(
    "GUI:" in line.upper() and "NONE" in line.upper()
    for line in cv2.getBuildInformation().splitlines()
)


@dataclass
class ZoneDetectionItem:
    """Single detection enriched with bottom-center anchor and zone entry flag."""

    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]
    anchor: tuple[float, float]
    inside_zone: bool


def load_demo_config(config_path: str | Path) -> dict[str, Any]:
    """Load Week 4 zone demo YAML configuration."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Zone demo config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def compute_anchor_point(bbox: list[float]) -> tuple[float, float]:
    """Return bottom-center anchor (cx, y2) for ground-plane zone entry checks."""
    x1, _y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, float(y2))


def resolve_polygon_pixels(
    polygon: list[list[float]], width: int, height: int
) -> list[list[float]]:
    """Convert normalized [0..1] polygon vertices to pixel coords, or keep pixel coords."""
    if len(polygon) < 3:
        raise ValueError("Zone polygon must have at least 3 vertices.")
    is_normalized = all(0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0 for pt in polygon)
    if not is_normalized:
        return [[float(pt[0]), float(pt[1])] for pt in polygon]
    return [[float(pt[0]) * width, float(pt[1]) * height] for pt in polygon]


def point_in_polygon(
    point: tuple[float, float], polygon_px: list[list[float]]
) -> bool:
    """Return True if ``point`` lies inside or on the boundary of ``polygon_px``."""
    contour = np.array(polygon_px, dtype=np.float32)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


def build_zone_event(
    item: ZoneDetectionItem,
    *,
    device_id: str,
    source: str,
    frame_id: int,
    model_name: str,
    zone_id: str,
    zone_name: str,
    polygon_px: list[list[float]],
    latency_ms: float | None = None,
) -> dict[str, Any]:
    """Construct a structured event matching ``schemas/zone_event.schema.json``."""
    metadata: dict[str, Any] = {}
    if latency_ms is not None:
        metadata["latency_ms"] = round(latency_ms, 2)

    return {
        "event_type": "zone_intrusion" if item.inside_zone else "detection",
        "severity": "high" if item.inside_zone else "low",
        "device_id": device_id,
        "source": source,
        "frame_id": frame_id,
        "model": model_name,
        "detection": {
            "class_name": item.class_name,
            "class_id": item.class_id,
            "confidence": round(item.confidence, 4),
            "bbox": [round(max(0.0, v), 2) for v in item.bbox],
            "coordinates": {
                "x": round(max(0.0, item.anchor[0]), 2),
                "y": round(max(0.0, item.anchor[1]), 2),
            },
        },
        "zone": {
            "zone_id": zone_id,
            "zone_name": zone_name,
            "inside_zone": item.inside_zone,
            "polygon": [[round(p[0], 2), round(p[1], 2)] for p in polygon_px],
        },
        "metadata": metadata,
    }


def evaluate_frame(
    frame: np.ndarray,
    detector: Detector,
    *,
    selected_class_ids: set[int] | None,
    polygon_cfg: list[list[float]],
) -> tuple[list[ZoneDetectionItem], list[list[float]], float]:
    """Run ONNX detection on ``frame`` and test each object against ``polygon_cfg``."""
    h, w = frame.shape[:2]
    polygon_px = resolve_polygon_pixels(polygon_cfg, w, h)
    raw_detections, infer_seconds = detector.detect(frame)

    items: list[ZoneDetectionItem] = []
    for class_id, confidence, bbox in raw_detections:
        if selected_class_ids is not None and class_id not in selected_class_ids:
            continue
        x1, y1, x2, y2 = bbox
        clamped_bbox = [
            max(0.0, min(float(w - 1), x1)),
            max(0.0, min(float(h - 1), y1)),
            max(0.0, min(float(w - 1), x2)),
            max(0.0, min(float(h - 1), y2)),
        ]
        anchor = compute_anchor_point(clamped_bbox)
        inside = point_in_polygon(anchor, polygon_px)
        cls_name = (
            COCO80_NAMES[class_id]
            if 0 <= class_id < len(COCO80_NAMES)
            else str(class_id)
        )
        items.append(
            ZoneDetectionItem(
                class_id=class_id,
                class_name=cls_name,
                confidence=confidence,
                bbox=clamped_bbox,
                anchor=anchor,
                inside_zone=inside,
            )
        )

    return items, polygon_px, infer_seconds * 1000.0


def annotate_zone_frame(
    frame: np.ndarray,
    polygon_px: list[list[float]],
    items: list[ZoneDetectionItem],
    *,
    zone_name: str,
    latency_ms: float | None = None,
) -> np.ndarray:
    """Render restricted zone polygon, object boxes, anchors, and intrusion banner."""
    canvas = frame.copy()
    intrusions = sum(1 for item in items if item.inside_zone)

    poly_arr = np.array(polygon_px, dtype=np.int32).reshape((-1, 1, 2))
    zone_color = (0, 0, 220) if intrusions > 0 else (0, 180, 255)

    overlay = canvas.copy()
    cv2.fillPoly(overlay, [poly_arr], zone_color)
    cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0, dst=canvas)
    cv2.polylines(canvas, [poly_arr], isClosed=True, color=zone_color, thickness=2)

    for item in items:
        x1, y1, x2, y2 = map(int, item.bbox)
        ax, ay = map(int, item.anchor)
        box_color = (0, 0, 230) if item.inside_zone else (0, 200, 0)
        tag = "INTRUSION" if item.inside_zone else "OUTSIDE"
        label = f"{item.class_name} {item.confidence:.2f} [{tag}]"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
        cv2.circle(canvas, (ax, ay), 5, box_color, -1)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tx = max(0, min(x1, canvas.shape[1] - tw - 6))
        ty = max(y1 - 6, th + 6)
        cv2.rectangle(
            canvas,
            (tx, ty - th - 4),
            (min(canvas.shape[1] - 1, tx + tw + 6), ty + 2),
            box_color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (tx + 3, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    banner_bg = (30, 30, 180) if intrusions > 0 else (30, 125, 30)
    status_text = (
        f"ALERT: {intrusions} INTRUSION(S) in {zone_name}"
        if intrusions > 0
        else f"ZONE CLEAR ({len(items)} outside) | {zone_name}"
    )
    if latency_ms is not None:
        status_text += f" | {latency_ms:.1f} ms"

    max_banner_w = max(80, canvas.shape[1] - 20)
    banner_scale = 0.58
    (bw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, banner_scale, 2)
    if bw > max_banner_w:
        banner_scale = max(0.32, banner_scale * (max_banner_w / bw))
    banner_thickness = 1 if banner_scale < 0.45 else 2
    (_, bh), _ = cv2.getTextSize(
        status_text, cv2.FONT_HERSHEY_SIMPLEX, banner_scale, banner_thickness
    )
    banner_y = (36 + bh) // 2

    banner = np.full((36, canvas.shape[1], 3), banner_bg, dtype=np.uint8)
    cv2.putText(
        banner,
        status_text,
        (10, banner_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        banner_scale,
        (255, 255, 255),
        banner_thickness,
        cv2.LINE_AA,
    )
    return np.vstack([banner, canvas])


class EventPublisher:
    """Send structured events to FastAPI via live HTTP, in-process TestClient, or disabled."""

    def __init__(
        self,
        *,
        api_url: str | None = None,
        in_process: bool = False,
        events_log_path: Path | None = None,
        no_post: bool = False,
    ) -> None:
        self.no_post = no_post
        self._http_client: httpx.Client | None = None
        self._test_client: Any = None

        if no_post:
            return
        if in_process:
            from fastapi.testclient import TestClient
            from src.backend.app import create_app

            self._test_client = TestClient(create_app(events_log_path))
        else:
            base_url = (api_url or "http://127.0.0.1:8000").rstrip("/")
            self._http_client = httpx.Client(base_url=base_url, timeout=5.0)

    def post_event(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """POST a single event to ``/events`` and return response JSON."""
        if self.no_post:
            return None
        client = self._test_client or self._http_client
        resp = client.post("/events", json=payload)
        resp.raise_for_status()
        return resp.json()

    def get_stats(self) -> dict[str, Any] | None:
        """Fetch ``/events/stats`` from the backend."""
        if self.no_post:
            return None
        client = self._test_client or self._http_client
        resp = client.get("/events/stats")
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        """Close underlying HTTP client resources."""
        if self._http_client is not None:
            self._http_client.close()


def _create_detector_from_cfg(
    cfg: dict[str, Any], model_override: str | None = None
) -> tuple[Detector, str]:
    """Instantiate the ONNX Detector configured by ``cfg``."""
    model_cfg = cfg.get("model", {})
    model_path = Path(model_override or model_cfg.get("path", "models/yolov8n_416.onnx"))
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    imgsz = int(model_cfg.get("imgsz", 416))
    conf = float(model_cfg.get("confidence", 0.25))
    threads = int(model_cfg.get("intra_op_threads", 2))
    detector = Detector(
        model_path=model_path,
        imgsz=imgsz,
        conf=conf,
        intra_op_threads=threads,
        inter_op_threads=1,
    )
    return detector, model_path.as_posix()


def run_image_demo(
    image_path: Path,
    out_path: Path,
    cfg: dict[str, Any],
    detector: Detector,
    model_name: str,
    publisher: EventPublisher,
    *,
    frame_id: int = 0,
) -> tuple[int, int]:
    """Run zone detection on a single image, post events, and save annotated PNG."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    detector.warm_up(frame)
    zone_cfg = cfg.get("zone", {})
    events_cfg = cfg.get("events", {})
    selected_ids = resolve_class_ids(events_cfg.get("target_classes"))

    items, polygon_px, latency_ms = evaluate_frame(
        frame,
        detector,
        selected_class_ids=selected_ids,
        polygon_cfg=zone_cfg["polygon"],
    )

    intrusions = 0
    for item in items:
        if item.inside_zone:
            intrusions += 1
        payload = build_zone_event(
            item,
            device_id=events_cfg.get("device_id", "laptop-edge-01"),
            source="image",
            frame_id=frame_id,
            model_name=model_name,
            zone_id=zone_cfg["zone_id"],
            zone_name=zone_cfg["zone_name"],
            polygon_px=polygon_px,
            latency_ms=latency_ms,
        )
        publisher.post_event(payload)

    annotated = annotate_zone_frame(
        frame,
        polygon_px,
        items,
        zone_name=zone_cfg["zone_name"],
        latency_ms=latency_ms,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), annotated)
    return len(items), intrusions


def run_stream_demo(
    source: str,
    out_video_path: Path,
    cfg: dict[str, Any],
    detector: Detector,
    model_name: str,
    publisher: EventPublisher,
    *,
    max_frames: int = 60,
    show: bool = False,
) -> tuple[int, int, int]:
    """Run zone detection on a video file or webcam stream and post events."""
    cap_source: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/camera source: {source}")

    zone_cfg = cfg.get("zone", {})
    events_cfg = cfg.get("events", {})
    selected_ids = resolve_class_ids(events_cfg.get("target_classes"))
    src_label = "webcam" if isinstance(cap_source, int) else "video"

    writer: cv2.VideoWriter | None = None
    processed = 0
    total_events = 0
    total_intrusions = 0

    try:
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if processed == 0:
                detector.warm_up(frame)

            items, polygon_px, latency_ms = evaluate_frame(
                frame,
                detector,
                selected_class_ids=selected_ids,
                polygon_cfg=zone_cfg["polygon"],
            )

            for item in items:
                total_events += 1
                if item.inside_zone:
                    total_intrusions += 1
                payload = build_zone_event(
                    item,
                    device_id=events_cfg.get("device_id", "laptop-edge-01"),
                    source=src_label,
                    frame_id=processed,
                    model_name=model_name,
                    zone_id=zone_cfg["zone_id"],
                    zone_name=zone_cfg["zone_name"],
                    polygon_px=polygon_px,
                    latency_ms=latency_ms,
                )
                publisher.post_event(payload)

            annotated = annotate_zone_frame(
                frame,
                polygon_px,
                items,
                zone_name=zone_cfg["zone_name"],
                latency_ms=latency_ms,
            )

            if writer is None:
                out_video_path.parent.mkdir(parents=True, exist_ok=True)
                fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
                if fps <= 0:
                    fps = 12.0
                ah, aw = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(out_video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (aw, ah),
                )
            writer.write(annotated)

            if show and not HEADLESS:
                cv2.imshow("EdgeSentinel Week 4 - Zone Demo", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            processed += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show and not HEADLESS:
            cv2.destroyAllWindows()

    return processed, total_events, total_intrusions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for the Week 4 solo zone detection demo."""
    parser = argparse.ArgumentParser(
        description="Run Week 4 EdgeSentinel zone detection & FastAPI integration demo."
    )
    parser.add_argument("--config", default="configs/zone_demo.yaml", help="Zone demo YAML config.")
    parser.add_argument("--model", default=None, help="Override ONNX model path.")
    parser.add_argument("--source", default=None, help="Image path, video path, or '0' for webcam.")
    parser.add_argument("--max-frames", type=int, default=None, help="Max video/webcam frames.")
    parser.add_argument("--api-url", default=None, help="FastAPI receiver URL (default from config).")
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run FastAPI backend in-process via TestClient instead of external server.",
    )
    parser.add_argument(
        "--no-post",
        action="store_true",
        help="Render annotated visuals without posting events to FastAPI.",
    )
    parser.add_argument(
        "--scenario-demo",
        action="store_true",
        help="Run positive image, negative image, and sample video scenarios.",
    )
    parser.add_argument("--show", action="store_true", help="Display live GUI window for video/webcam.")
    parser.add_argument("--output-dir", default=None, help="Override output folder.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the requested Week 4 zone detection and event integration demo."""
    args = parse_args(argv)
    cfg = load_demo_config(args.config)
    demo_cfg = cfg.get("demo", {})
    events_cfg = cfg.get("events", {})

    out_dir = Path(args.output_dir or demo_cfg.get("output_dir", "outputs/week4_demo"))
    detector, model_name = _create_detector_from_cfg(cfg, model_override=args.model)
    publisher = EventPublisher(
        api_url=args.api_url or events_cfg.get("api_url"),
        in_process=args.in_process,
        no_post=args.no_post,
    )

    try:
        if args.scenario_demo or args.source is None:
            pos_img = Path(demo_cfg["positive_image"])
            neg_img = Path(demo_cfg["negative_image"])
            pos_det, pos_int = run_image_demo(
                pos_img,
                out_dir / "positive_intrusion.png",
                cfg,
                detector,
                model_name,
                publisher,
                frame_id=1,
            )
            print(
                f"[POSITIVE] {pos_img.name}: detections={pos_det}, intrusions={pos_int} "
                f"-> {out_dir / 'positive_intrusion.png'}"
            )

            neg_det, neg_int = run_image_demo(
                neg_img,
                out_dir / "negative_clear.png",
                cfg,
                detector,
                model_name,
                publisher,
                frame_id=2,
            )
            print(
                f"[NEGATIVE] {neg_img.name}: detections={neg_det}, intrusions={neg_int} "
                f"-> {out_dir / 'negative_clear.png'}"
            )

            video_path = Path(demo_cfg["video_path"])
            if video_path.is_file():
                frames, v_events, v_int = run_stream_demo(
                    str(video_path),
                    out_dir / "annotated_zone_video.mp4",
                    cfg,
                    detector,
                    model_name,
                    publisher,
                    max_frames=args.max_frames or int(demo_cfg.get("max_video_frames", 60)),
                    show=args.show,
                )
                print(
                    f"[VIDEO] {video_path.name}: frames={frames}, events={v_events}, "
                    f"intrusions={v_int} -> {out_dir / 'annotated_zone_video.mp4'}"
                )
        else:
            src_path = Path(args.source)
            if src_path.is_file() and src_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                det, intr = run_image_demo(
                    src_path,
                    out_dir / f"{src_path.stem}_zone.png",
                    cfg,
                    detector,
                    model_name,
                    publisher,
                )
                print(
                    f"[IMAGE] {src_path.name}: detections={det}, intrusions={intr} "
                    f"-> {out_dir / f'{src_path.stem}_zone.png'}"
                )
            else:
                frames, evs, intr = run_stream_demo(
                    args.source,
                    out_dir / "annotated_zone_video.mp4",
                    cfg,
                    detector,
                    model_name,
                    publisher,
                    max_frames=args.max_frames or int(demo_cfg.get("max_video_frames", 60)),
                    show=args.show,
                )
                print(
                    f"[STREAM] source={args.source}: frames={frames}, events={evs}, "
                    f"intrusions={intr} -> {out_dir / 'annotated_zone_video.mp4'}"
                )

        stats = publisher.get_stats()
        if stats is not None:
            print("Backend /events/stats:", stats)
    finally:
        publisher.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
