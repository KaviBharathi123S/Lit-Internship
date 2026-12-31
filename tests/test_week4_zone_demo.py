"""End-to-end integration tests for Week 4 zone detection and FastAPI event posting."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.backend.schemas import ZoneEventIn
from src.week4_zone_demo import (
    EventPublisher,
    ZoneDetectionItem,
    build_zone_event,
    compute_anchor_point,
    load_demo_config,
    point_in_polygon,
    resolve_polygon_pixels,
    run_image_demo,
    run_stream_demo,
    _create_detector_from_cfg,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_zone_geometry_helpers() -> None:
    """Anchor, polygon scaling, and point-in-polygon detection should behave accurately."""
    assert compute_anchor_point([100.0, 50.0, 200.0, 300.0]) == (150.0, 300.0)

    poly_px = resolve_polygon_pixels([[0.5, 0.25], [1.0, 0.25], [1.0, 1.0], [0.5, 1.0]], 400, 200)
    assert poly_px == [[200.0, 50.0], [400.0, 50.0], [400.0, 200.0], [200.0, 200.0]]

    # Pixel coordinates (> 1.0) should pass through unchanged
    raw_px = [[10.0, 20.0], [100.0, 20.0], [100.0, 120.0]]
    assert resolve_polygon_pixels(raw_px, 400, 200) == raw_px

    assert point_in_polygon((250.0, 100.0), poly_px) is True
    assert point_in_polygon((100.0, 100.0), poly_px) is False


def test_build_zone_event_conforms_to_m5_schema() -> None:
    """Events built by the Week 4 pipeline should pass strict ZoneEventIn validation."""
    item = ZoneDetectionItem(
        class_id=0,
        class_name="person",
        confidence=0.91,
        bbox=[120.0, 80.0, 260.0, 410.0],
        anchor=(190.0, 410.0),
        inside_zone=True,
    )
    payload = build_zone_event(
        item,
        device_id="laptop-edge-01",
        source="image",
        frame_id=5,
        model_name="models/yolov8n_416.onnx",
        zone_id="restricted_gate_a",
        zone_name="Restricted Entry Gate A",
        polygon_px=[[100.0, 200.0], [300.0, 200.0], [300.0, 450.0], [100.0, 450.0]],
        latency_ms=16.2,
    )
    validated = ZoneEventIn.model_validate(payload)
    assert validated.event_type == "zone_intrusion"
    assert validated.severity == "high"
    assert validated.zone.inside_zone is True


def test_positive_and_negative_scenarios_with_real_onnx_and_fastapi(tmp_path: Path) -> None:
    """Positive and negative repo images should trigger and clear restricted zone end-to-end."""
    cfg = load_demo_config(REPO_ROOT / "configs" / "zone_demo.yaml")
    detector, model_name = _create_detector_from_cfg(cfg, model_override=str(REPO_ROOT / cfg["model"]["path"]))

    publisher = EventPublisher(
        in_process=True,
        events_log_path=tmp_path / "events.jsonl",
    )
    try:
        pos_out = tmp_path / "positive.png"
        neg_out = tmp_path / "negative.png"

        pos_det, pos_int = run_image_demo(
            REPO_ROOT / cfg["demo"]["positive_image"],
            pos_out,
            cfg,
            detector,
            model_name,
            publisher,
            frame_id=1,
        )
        assert pos_det >= 1
        assert pos_int >= 1
        assert pos_out.is_file() and pos_out.stat().st_size > 0

        neg_det, neg_int = run_image_demo(
            REPO_ROOT / cfg["demo"]["negative_image"],
            neg_out,
            cfg,
            detector,
            model_name,
            publisher,
            frame_id=2,
        )
        assert neg_det >= 1
        assert neg_int == 0
        assert neg_out.is_file() and neg_out.stat().st_size > 0

        stats = publisher.get_stats()
        assert stats is not None
        assert stats["total_events"] == pos_det + neg_det
        assert stats["intrusion_events"] == pos_int

        # Video smoke test (3 frames from outdoor.mp4)
        out_mp4 = tmp_path / "zone_video.mp4"
        frames, vid_events, _vid_int = run_stream_demo(
            str(REPO_ROOT / cfg["demo"]["video_path"]),
            out_mp4,
            cfg,
            detector,
            model_name,
            publisher,
            max_frames=3,
            show=False,
        )
        assert frames == 3
        assert out_mp4.is_file() and out_mp4.stat().st_size > 0
        assert publisher.get_stats()["total_events"] == pos_det + neg_det + vid_events
    finally:
        publisher.close()
