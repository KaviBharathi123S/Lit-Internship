"""Tests for ONNX/NCNN export safety, config tuning, and CLI overrides."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import benchmark_onnx, export_edge_models, generate_visuals


def _write_test_video(path: Path, frame_count: int = 6, width: int = 160, height: int = 120) -> None:
    """Write a short synthetic MP4 video for benchmark unit tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frame_count):
            frame = np.full((height, width, 3), (idx * 20, 60, 120), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_edgesentinel_config_schema() -> None:
    """configs/edgesentinel.yaml should define 320/416/640 variants, thread sweep, and KPIs."""
    cfg = benchmark_onnx.load_config(REPO_ROOT / "configs" / "edgesentinel.yaml")
    variants = cfg["model"]["variants"]

    assert [v["imgsz"] for v in variants] == [320, 416, 640]
    assert [v["path"] for v in variants] == [
        "models/yolov8n_320.onnx",
        "models/yolov8n_416.onnx",
        "models/yolov8n.onnx",
    ]
    assert cfg["runtime"]["thread_sweep"] == [1, 2, 4]
    assert cfg["benchmark"]["max_frames"] == 500
    assert cfg["kpi"]["target_fps"] == 15.0
    assert cfg["kpi"]["max_latency_ms"] == 65.0


def test_export_to_onnx_preserves_sibling_onnx_files(tmp_path: Path) -> None:
    """export_to_onnx should never overwrite existing sibling .onnx files or target when overwrite=False."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    sibling_320 = models_dir / "yolov8n_320.onnx"
    sibling_640 = models_dir / "yolov8n.onnx"
    sibling_320.write_bytes(b"ORIGINAL_320_MODEL")
    sibling_640.write_bytes(b"ORIGINAL_640_MODEL")

    def fake_exporter(weights: str, fmt: str, imgsz: int, work_dir: Path, simplify: bool) -> Path:
        assert fmt == "onnx"
        assert imgsz == 416
        out = work_dir / "yolov8n.onnx"
        out.write_bytes(b"NEW_416_ONNX_BYTES")
        return out

    exported = export_edge_models.export_to_onnx(
        weights="yolov8n.pt",
        output_dir=models_dir,
        imgsz=416,
        overwrite=False,
        exporter=fake_exporter,
    )

    assert exported == models_dir / "yolov8n_416.onnx"
    assert exported.read_bytes() == b"NEW_416_ONNX_BYTES"
    assert sibling_320.read_bytes() == b"ORIGINAL_320_MODEL"
    assert sibling_640.read_bytes() == b"ORIGINAL_640_MODEL"

    # Re-running with overwrite=False must not overwrite yolov8n_416.onnx
    def failing_exporter(*_args) -> Path:
        raise AssertionError("exporter should not be called when destination exists")

    exported_again = export_edge_models.export_to_onnx(
        weights="yolov8n.pt",
        output_dir=models_dir,
        imgsz=416,
        overwrite=False,
        exporter=failing_exporter,
    )
    assert exported_again.read_bytes() == b"NEW_416_ONNX_BYTES"


def test_export_to_ncnn_creates_directory_safely(tmp_path: Path) -> None:
    """export_to_ncnn should copy exported NCNN directory without touching sibling .onnx files."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    sibling_onnx = models_dir / "yolov8n_416.onnx"
    sibling_onnx.write_bytes(b"KEEP_ME")

    def fake_ncnn_exporter(weights: str, fmt: str, imgsz: int, work_dir: Path, simplify: bool) -> Path:
        assert fmt == "ncnn"
        ncnn_dir = work_dir / "yolov8n_ncnn_model"
        ncnn_dir.mkdir()
        (ncnn_dir / "model.ncnn.param").write_text("param", encoding="utf-8")
        (ncnn_dir / "model.ncnn.bin").write_bytes(b"bin")
        return ncnn_dir

    dest = export_edge_models.export_to_ncnn(
        weights="yolov8n.pt",
        output_dir=models_dir,
        imgsz=416,
        exporter=fake_ncnn_exporter,
    )

    assert dest == models_dir / "yolov8n_416_ncnn_model"
    assert (dest / "model.ncnn.param").is_file()
    assert (dest / "model.ncnn.bin").is_file()
    assert sibling_onnx.read_bytes() == b"KEEP_ME"


def test_benchmark_model_cli_override_and_thread_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--model and --threads CLI overrides should bypass config variants and write benchmark CSV."""
    custom_model = tmp_path / "models" / "custom_416.onnx"
    custom_model.parent.mkdir(parents=True)
    custom_model.write_bytes(b"DUMMY_ONNX")

    video_path = tmp_path / "sample.mp4"
    _write_test_video(video_path, frame_count=4)

    cfg_path = tmp_path / "edgesentinel.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "confidence": 0.25,
                    "iou": 0.45,
                    "variants": [
                        {"name": "unused_320", "path": "models/unused_320.onnx", "imgsz": 320}
                    ],
                },
                "runtime": {"inter_op_threads": 1, "thread_sweep": [1, 2, 4]},
                "benchmark": {
                    "video_path": str(video_path),
                    "max_frames": 4,
                    "warmup_frames": 1,
                    "output_csv": str(tmp_path / "out" / "benchmark.csv"),
                    "val_dataset_dir": str(tmp_path / "no_val"),
                },
                "kpi": {"target_fps": 15.0, "max_latency_ms": 65.0},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    seen_calls: list[tuple[Path, int]] = []

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=[1, 3, 416, 416])]

        def run(self, _output_names, feed):
            tensor = feed["images"]
            assert tensor.shape == (1, 3, 416, 416)
            # Emit one synthetic class-0 detection box at center
            out = np.zeros((1, 84, 5), dtype=np.float32)
            out[0, 0, 0] = 208.0
            out[0, 1, 0] = 208.0
            out[0, 2, 0] = 100.0
            out[0, 3, 0] = 120.0
            out[0, 4, 0] = 0.85
            return [out]

    def fake_create_session(
        model_path: Path, intra_op_threads: int, inter_op_threads: int = 1, provider: str = "CPUExecutionProvider"
    ) -> FakeSession:
        seen_calls.append((model_path, intra_op_threads))
        return FakeSession()

    monkeypatch.setattr(benchmark_onnx, "create_onnx_session", fake_create_session)

    out_csv = tmp_path / "override_benchmark.csv"
    exit_code = benchmark_onnx.main(
        [
            "--config",
            str(cfg_path),
            "--model",
            str(custom_model),
            "--threads",
            "2",
            "4",
            "--frames",
            "4",
            "--output",
            str(out_csv),
        ]
    )

    assert exit_code == 0
    assert seen_calls == [(custom_model, 2), (custom_model, 4)]

    with out_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert [r["intra_op_threads"] for r in rows] == ["2", "4"]
    assert all(r["model"] == "custom_416" for r in rows)
    assert all(r["imgsz"] == "416" for r in rows)
    assert all(int(r["total_detections"]) == 4 for r in rows)


def test_postprocess_yolov8_filters_and_applies_nms() -> None:
    """postprocess_yolov8 should filter below conf_thresh and suppress overlapping duplicates."""
    raw = np.zeros((1, 84, 3), dtype=np.float32)
    # High-confidence person box
    raw[0, :4, 0] = [100.0, 100.0, 60.0, 80.0]
    raw[0, 4, 0] = 0.90
    # Overlapping lower-confidence duplicate
    raw[0, :4, 1] = [102.0, 101.0, 60.0, 80.0]
    raw[0, 4, 1] = 0.50
    # Below-threshold box
    raw[0, :4, 2] = [250.0, 250.0, 40.0, 40.0]
    raw[0, 5, 2] = 0.10

    dets = benchmark_onnx.postprocess_yolov8(raw, conf_thresh=0.25, iou_thresh=0.45)
    assert len(dets) == 1
    assert dets[0][0] == 0
    assert dets[0][1] == pytest.approx(0.90, abs=1e-5)


def test_committed_onnx_models_match_configured_resolutions() -> None:
    """Committed ONNX variants in models/ should match their configured 320/416/640 input shapes."""
    cfg = benchmark_onnx.load_config(REPO_ROOT / "configs" / "edgesentinel.yaml")
    for item in cfg["model"]["variants"]:
        model_path = REPO_ROOT / item["path"]
        expected_imgsz = int(item["imgsz"])
        assert model_path.is_file(), f"Missing committed ONNX model: {model_path}"
        session = benchmark_onnx.create_onnx_session(model_path, intra_op_threads=1)
        actual_imgsz = benchmark_onnx.infer_imgsz_from_session(session, fallback=-1)
        assert actual_imgsz == expected_imgsz, (
            f"{model_path.name} expected {expected_imgsz}x{expected_imgsz}, got {actual_imgsz}x{actual_imgsz}"
        )


def test_visual_comparisons_exist_and_render(tmp_path: Path) -> None:
    """Comparison PNGs should be committed and render_raw_vs_recovered should emit valid images."""
    raw_png = REPO_ROOT / "docs" / "images" / "raw_vs_recovered_comparison.png"
    res_png = REPO_ROOT / "docs" / "images" / "resolution_detections_comparison.png"
    assert raw_png.is_file() and raw_png.stat().st_size > 0
    assert res_png.is_file() and res_png.stat().st_size > 0

    sample_img = tmp_path / "img.jpg"
    sample_lbl = tmp_path / "img.txt"
    sample_yaml = tmp_path / "data.yaml"
    cv2.imwrite(str(sample_img), np.zeros((100, 100, 3), dtype=np.uint8))
    sample_lbl.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    sample_yaml.write_text("nc: 1\nnames:\n  0: person\n", encoding="utf-8")

    out_png = generate_visuals.render_raw_vs_recovered(
        sample_img, sample_lbl, sample_yaml, tmp_path / "out.png"
    )
    assert out_png.is_file()
    loaded = cv2.imread(str(out_png))
    assert loaded is not None and loaded.shape[1] == 1288
