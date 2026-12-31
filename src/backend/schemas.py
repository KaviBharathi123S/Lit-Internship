"""Pydantic models and JSON event schema definitions for Week 4 zone events."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"

EventType = Literal["zone_intrusion", "zone_exit", "zone_dwell", "detection"]
SeverityLevel = Literal["low", "medium", "high", "critical"]


class AnchorPoint(BaseModel):
    """2D object anchor coordinate tested against a restricted zone polygon."""

    x: float = Field(..., ge=0.0, description="Horizontal coordinate (pixels or normalized).")
    y: float = Field(..., ge=0.0, description="Vertical coordinate (pixels or normalized).")


class DetectionPayload(BaseModel):
    """Object detection attributes extracted by M3 (Detection Processing)."""

    class_name: str = Field(..., min_length=1, description="Detected object class name.")
    class_id: int | None = Field(default=None, ge=0, description="Optional numeric class ID.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence score in [0, 1].")
    bbox: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box coordinates [x1, y1, x2, y2].",
    )
    coordinates: AnchorPoint = Field(
        ...,
        description="Anchor point (e.g., bottom-center) evaluated for zone entry.",
    )

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: list[float]) -> list[float]:
        """Ensure bounding box coordinates are non-negative and ordered [x1, y1, x2, y2]."""
        x1, y1, x2, y2 = value
        if min(x1, y1, x2, y2) < 0.0:
            raise ValueError("bbox coordinates must be >= 0.0")
        if x2 < x1 or y2 < y1:
            raise ValueError("bbox must satisfy x2 >= x1 and y2 >= y1")
        return value


class ZonePayload(BaseModel):
    """Restricted zone polygon status produced by M4 (Zone Detection)."""

    zone_id: str = Field(..., min_length=1, description="Unique restricted zone identifier.")
    zone_name: str = Field(..., min_length=1, description="Human-readable zone label.")
    inside_zone: bool = Field(..., description="Whether the detection entered the zone.")
    polygon: list[list[float]] | None = Field(
        default=None,
        description="Optional polygon vertices [[x, y], ...] defining the restricted zone.",
    )

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        """Ensure any supplied polygon has at least 3 [x, y] vertices."""
        if value is None:
            return None
        if len(value) < 3:
            raise ValueError("zone polygon must contain at least 3 vertices")
        for idx, pt in enumerate(value):
            if len(pt) != 2:
                raise ValueError(f"polygon vertex {idx} must be a [x, y] pair")
        return value


class ZoneEventIn(BaseModel):
    """Incoming structured zone event sent by M1 (Event Integration)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    event_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        min_length=1,
        description="Unique event identifier (UUID4 generated if omitted).",
    )
    event_type: EventType = Field(default="zone_intrusion")
    severity: SeverityLevel | None = Field(
        default=None,
        description="Alert severity; defaults to 'high' when inside_zone=True else 'low'.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="ISO-8601 UTC timestamp when the detection occurred.",
    )
    device_id: str = Field(..., min_length=1, description="Source edge node identifier.")
    source: str = Field(default="webcam", min_length=1, description="Stream/input source type.")
    frame_id: int = Field(default=0, ge=0, description="Zero-based frame index.")
    model: str | None = Field(default=None, description="Model artifact used (e.g. yolov8n_416.onnx).")
    detection: DetectionPayload
    zone: ZonePayload
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def populate_default_severity(self) -> ZoneEventIn:
        """Derive default severity from zone intrusion status when omitted."""
        if self.severity is None:
            self.severity = "high" if self.zone.inside_zone else "low"
        return self


class ZoneEventStored(ZoneEventIn):
    """Persisted zone event enriched with server receipt timestamp."""

    received_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="ISO-8601 UTC timestamp when the FastAPI receiver accepted the event.",
    )


class EventIngestResponse(BaseModel):
    """Response returned by POST /events."""

    status: Literal["accepted"] = "accepted"
    event: ZoneEventStored


class BatchZoneEventsIn(BaseModel):
    """Batch ingestion payload for multiple zone events."""

    events: list[ZoneEventIn] = Field(..., min_length=1, max_length=500)


class BatchIngestResponse(BaseModel):
    """Response returned by POST /events/batch."""

    status: Literal["accepted"] = "accepted"
    accepted_count: int
    event_ids: list[str]


class EventStatsResponse(BaseModel):
    """Aggregated summary statistics returned by GET /events/stats."""

    total_events: int
    intrusion_events: int
    by_zone: dict[str, int]
    by_class: dict[str, int]
    by_severity: dict[str, int]
    latest_event_at: datetime | None
