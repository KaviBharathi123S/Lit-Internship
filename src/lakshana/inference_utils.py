from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark_onnx import (  # noqa: E402
    COCO80_NAMES,
    create_onnx_session,
    preprocess_frame,
    postprocess_yolov8,
)


class Detector:
    def __init__(
        self,
        model_path: Path,
        imgsz: int,
        conf: float,
        intra_op_threads: int,
        inter_op_threads: int,
    ) -> None:
        self.imgsz = imgsz
        self.conf = conf
        self.session = create_onnx_session(
            model_path,
            intra_op_threads=intra_op_threads,
            inter_op_threads=inter_op_threads,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [
            output.name for output in self.session.get_outputs()
        ]

    def warm_up(self, frame: np.ndarray) -> None:
        tensor, _, _ = preprocess_frame(frame, self.imgsz)
        for _ in range(3):
            self.session.run(
                self.output_names,
                {self.input_name: tensor},
            )

    def detect(
        self,
        frame: np.ndarray,
    ) -> tuple[list[tuple[int, float, list[float]]], float]:
        tensor, scale, (pad_w, pad_h) = preprocess_frame(
            frame,
            self.imgsz,
        )

        inference_start = time.perf_counter()
        raw_output = self.session.run(
            self.output_names,
            {self.input_name: tensor},
        )[0]
        inference_time = time.perf_counter() - inference_start

        detections = postprocess_yolov8(
            raw_output,
            conf_thresh=self.conf,
        )

        scaled_detections = []
        for class_id, confidence, box in detections:
            x1, y1, x2, y2 = box
            scaled_detections.append(
                (
                    class_id,
                    confidence,
                    [
                        (x1 - pad_w) / scale,
                        (y1 - pad_h) / scale,
                        (x2 - pad_w) / scale,
                        (y2 - pad_h) / scale,
                    ],
                )
            )

        return scaled_detections, inference_time


def create_detector(
    model_path: Path,
    imgsz: int,
    conf: float,
    intra_op_threads: int = 2,
    inter_op_threads: int = 1,
) -> Detector:
    return Detector(
        model_path,
        imgsz,
        conf,
        intra_op_threads,
        inter_op_threads,
    )


def resolve_class_ids(selected_names: list[str] | None) -> set[int] | None:
    if selected_names is None:
        return None
    return {
        class_id
        for class_id, class_name in enumerate(COCO80_NAMES)
        if class_name in selected_names
    }


def draw_detections(
    frame: np.ndarray,
    detections: list[tuple[int, float, list[float]]],
    selected_ids: set[int] | None = None,
    draw_labels: bool = True,
) -> np.ndarray:
    annotated_frame = frame.copy()

    for class_id, confidence, box in detections:
        if selected_ids is not None and class_id not in selected_ids:
            continue

        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        if draw_labels:
            label = f"{COCO80_NAMES[class_id]} {confidence:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

    return annotated_frame


def draw_metrics(
    frame: np.ndarray,
    inference_fps: float,
    inference_latency_ms: float,
) -> np.ndarray:
    annotated_frame = frame.copy()

    cv2.putText(
        annotated_frame,
        f"FPS: {inference_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        annotated_frame,
        f"Latency: {inference_latency_ms:.1f} ms",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    return annotated_frame
