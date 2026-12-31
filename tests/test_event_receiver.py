"""Tests for Week 4 M5 JSON event schema, JSONL persistence, and FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.backend.app import create_app
from src.backend.schemas import ZoneEventIn
from src.backend.storage import EventStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_event_payload(
    *,
    class_name: str = "person",
    confidence: float = 0.88,
    zone_id: str = "restricted_gate_a",
    inside_zone: bool = True,
    event_type: str = "zone_intrusion",
    frame_id: int = 1,
) -> dict:
    """Build a valid Week 4 zone event payload for tests."""
    return {
        "event_type": event_type,
        "device_id": "rpi5-edge-01",
        "source": "video",
        "frame_id": frame_id,
        "model": "models/yolov8n_416.onnx",
        "detection": {
            "class_name": class_name,
            "class_id": 0,
            "confidence": confidence,
            "bbox": [100.0, 80.0, 220.0, 340.0],
            "coordinates": {"x": 160.0, "y": 340.0},
        },
        "zone": {
            "zone_id": zone_id,
            "zone_name": "Restricted Entry Gate A",
            "inside_zone": inside_zone,
            "polygon": [[80.0, 200.0], [300.0, 200.0], [300.0, 400.0], [80.0, 400.0]],
        },
        "metadata": {"latency_ms": 16.5},
    }


def test_committed_json_schema_and_sample_payload_valid() -> None:
    """Committed schema and sample event JSON should stay valid and consistent."""
    schema_path = REPO_ROOT / "schemas" / "zone_event.schema.json"
    sample_path = REPO_ROOT / "schemas" / "sample_zone_event.json"

    schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema_doc["type"] == "object"
    assert set(schema_doc["required"]) == {"device_id", "detection", "zone"}
    assert "DetectionPayload" in schema_doc["$defs"]
    assert "ZonePayload" in schema_doc["$defs"]
    assert "AnchorPoint" in schema_doc["$defs"]

    sample_payload = json.loads(sample_path.read_text(encoding="utf-8"))
    parsed = ZoneEventIn.model_validate(sample_payload)
    assert parsed.device_id == "rpi5-edge-01"
    assert parsed.zone.inside_zone is True
    assert parsed.severity == "high"


def test_schema_default_severity_and_validation_rejections() -> None:
    """ZoneEventIn should derive default severity and reject malformed detections/zones."""
    outside = ZoneEventIn.model_validate(_make_event_payload(inside_zone=False))
    assert outside.severity == "low"

    inside = ZoneEventIn.model_validate(_make_event_payload(inside_zone=True))
    assert inside.severity == "high"

    bad_conf = _make_event_payload(confidence=1.5)
    with pytest.raises(ValidationError):
        ZoneEventIn.model_validate(bad_conf)

    bad_bbox = _make_event_payload()
    bad_bbox["detection"]["bbox"] = [250.0, 80.0, 100.0, 340.0]
    with pytest.raises(ValidationError):
        ZoneEventIn.model_validate(bad_bbox)

    bad_poly = _make_event_payload()
    bad_poly["zone"]["polygon"] = [[0.0, 0.0], [10.0, 10.0]]
    with pytest.raises(ValidationError):
        ZoneEventIn.model_validate(bad_poly)

    extra_field = _make_event_payload()
    extra_field["unexpected_key"] = "bad"
    with pytest.raises(ValidationError):
        ZoneEventIn.model_validate(extra_field)


def test_fastapi_health_schema_and_single_event_ingestion(tmp_path: Path) -> None:
    """POST /events should validate, persist to JSONL, and return via GET endpoints."""
    log_path = tmp_path / "events.jsonl"
    client = TestClient(create_app(log_path))

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert health_resp.json()["events_recorded"] == 0

    schema_resp = client.get("/schema")
    assert schema_resp.status_code == 200
    assert schema_resp.json()["title"] == "ZoneEventIn"

    post_resp = client.post("/events", json=_make_event_payload())
    assert post_resp.status_code == 201
    body = post_resp.json()
    assert body["status"] == "accepted"
    event_id = body["event"]["event_id"]
    assert body["event"]["severity"] == "high"
    assert log_path.is_file()

    # Verify fresh EventStore reads the persisted record from disk
    reloaded = EventStore(log_path)
    assert reloaded.count() == 1
    assert reloaded.get_event(event_id) is not None

    get_resp = client.get(f"/events/{event_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["detection"]["class_name"] == "person"

    missing_resp = client.get("/events/non-existent-id")
    assert missing_resp.status_code == 404


def test_fastapi_batch_filtering_stats_and_clear(tmp_path: Path) -> None:
    """Batch ingestion, query filters, /events/stats, and DELETE /events should work end-to-end."""
    client = TestClient(create_app(tmp_path / "events.jsonl"))

    batch_payload = {
        "events": [
            _make_event_payload(
                class_name="person",
                zone_id="zone_a",
                inside_zone=True,
                event_type="zone_intrusion",
                frame_id=1,
            ),
            _make_event_payload(
                class_name="car",
                zone_id="zone_b",
                inside_zone=False,
                event_type="detection",
                frame_id=2,
            ),
            _make_event_payload(
                class_name="person",
                zone_id="zone_a",
                inside_zone=False,
                event_type="zone_exit",
                frame_id=3,
            ),
        ]
    }
    batch_resp = client.post("/events/batch", json=batch_payload)
    assert batch_resp.status_code == 201
    assert batch_resp.json()["accepted_count"] == 3

    # Newest first ordering & filtering
    intrusions = client.get("/events", params={"inside_zone": "true"}).json()
    assert len(intrusions) == 1
    assert intrusions[0]["frame_id"] == 1

    zone_a = client.get("/events", params={"zone_id": "zone_a", "class_name": "person"}).json()
    assert [item["frame_id"] for item in zone_a] == [3, 1]

    stats = client.get("/events/stats").json()
    assert stats["total_events"] == 3
    assert stats["intrusion_events"] == 1
    assert stats["by_zone"] == {"zone_a": 2, "zone_b": 1}
    assert stats["by_class"] == {"person": 2, "car": 1}
    assert stats["by_severity"] == {"high": 1, "low": 2}

    # Invalid payload returns 422
    bad_resp = client.post("/events", json={"device_id": ""})
    assert bad_resp.status_code == 422

    clear_resp = client.delete("/events")
    assert clear_resp.status_code == 200
    assert clear_resp.json() == {"cleared": 3}
    assert client.get("/events").json() == []
