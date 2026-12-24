"""Export YOLOv8 models to ONNX and NCNN safely without overwriting sibling files."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

ExporterFn = Callable[[str, str, int, Path, bool], Path]


def _default_ultralytics_exporter(
    weights: str,
    fmt: str,
    imgsz: int,
    work_dir: Path,
    simplify: bool,
) -> Path:
    """Export a YOLO model inside an isolated temporary working directory."""
    from ultralytics import YOLO

    weights_path = Path(weights)
    if weights_path.is_file():
        local_weights = work_dir / weights_path.name
        shutil.copy2(weights_path, local_weights)
        model_source = str(local_weights)
    else:
        model_source = weights

    prev_cwd = Path.cwd()
    os.chdir(work_dir)
    try:
        model = YOLO(model_source)
        export_kwargs = {
            "format": fmt,
            "imgsz": imgsz,
            "exist_ok": True,
        }
        if fmt == "onnx":
            export_kwargs["simplify"] = simplify

        exported = model.export(**export_kwargs)
        return (work_dir / Path(exported)).resolve() if not Path(exported).is_absolute() else Path(exported)
    finally:
        os.chdir(prev_cwd)


def export_to_onnx(
    weights: str | Path,
    output_dir: str | Path,
    imgsz: int = 416,
    filename: str | None = None,
    simplify: bool = False,
    overwrite: bool = False,
    exporter: ExporterFn | None = None,
) -> Path:
    """Export a YOLO model to ONNX at ``output_dir/filename`` without touching siblings."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_name = filename or (
        "yolov8n.onnx" if imgsz == 640 else f"yolov8n_{imgsz}.onnx"
    )
    destination = out_dir / target_name

    if destination.exists() and not overwrite:
        print(f"Skipping existing ONNX file (overwrite=False): {destination}")
        return destination

    run_export = exporter or _default_ultralytics_exporter
    with tempfile.TemporaryDirectory(prefix="edgesentinel_onnx_") as tmp_name:
        tmp_dir = Path(tmp_name)
        exported_path = run_export(str(weights), "onnx", imgsz, tmp_dir, simplify)
        if not exported_path.is_file():
            raise FileNotFoundError(f"Exported ONNX artifact not found: {exported_path}")
        shutil.copy2(exported_path, destination)

    print(f"Saved ONNX model: {destination}")
    return destination


def export_to_ncnn(
    weights: str | Path,
    output_dir: str | Path,
    imgsz: int = 416,
    dirname: str | None = None,
    overwrite: bool = False,
    exporter: ExporterFn | None = None,
) -> Path:
    """Export a YOLO model to NCNN directory format for Raspberry Pi 5 deployment."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(weights).stem or "yolov8n"
    target_name = dirname or f"{stem}_{imgsz}_ncnn_model"
    destination = out_dir / target_name

    if destination.exists() and not overwrite:
        print(f"Skipping existing NCNN directory (overwrite=False): {destination}")
        return destination

    run_export = exporter or _default_ultralytics_exporter
    with tempfile.TemporaryDirectory(prefix="edgesentinel_ncnn_") as tmp_name:
        tmp_dir = Path(tmp_name)
        exported_path = run_export(str(weights), "ncnn", imgsz, tmp_dir, False)
        if not exported_path.exists():
            raise FileNotFoundError(f"Exported NCNN artifact not found: {exported_path}")
        if destination.exists():
            shutil.rmtree(destination)
        if exported_path.is_dir():
            shutil.copytree(exported_path, destination)
        else:
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(exported_path, destination / exported_path.name)

    print(f"Saved NCNN model: {destination}")
    return destination


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ONNX and NCNN model export."""
    parser = argparse.ArgumentParser(description="Export YOLOv8 edge models (ONNX / NCNN).")
    parser.add_argument("--weights", default="yolov8n.pt", help="Source YOLO .pt weights path or name.")
    parser.add_argument("--output-dir", default="models", help="Destination directory for exported models.")
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs="+",
        default=[416],
        help="Input resolution(s) to export (e.g., 416 or 320 416 640).",
    )
    parser.add_argument(
        "--format",
        choices=("onnx", "ncnn", "both"),
        default="onnx",
        help="Export target format.",
    )
    parser.add_argument("--simplify", action="store_true", help="Run ONNX graph simplification.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing destination artifacts.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run requested ONNX and/or NCNN exports."""
    args = parse_args(argv)
    for size in args.imgsz:
        if args.format in ("onnx", "both"):
            export_to_onnx(
                weights=args.weights,
                output_dir=args.output_dir,
                imgsz=size,
                simplify=args.simplify,
                overwrite=args.overwrite,
            )
        if args.format in ("ncnn", "both"):
            export_to_ncnn(
                weights=args.weights,
                output_dir=args.output_dir,
                imgsz=size,
                overwrite=args.overwrite,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
