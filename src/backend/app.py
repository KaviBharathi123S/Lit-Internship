"""FastAPI event receiver for EdgeSentinel Week 4 zone detection events (M5)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, status

from src.backend.schemas import (
    SCHEMA_VERSION,
    BatchIngestResponse,
    BatchZoneEventsIn,
    EventIngestResponse,
    EventStatsResponse,
    EventType,
    ZoneEventIn,
    ZoneEventStored,
)
from src.backend.storage import EventStore

DEFAULT_EVENTS_LOG = Path("outputs/events.jsonl")


def create_app(events_log_path: Path | None = None) -> FastAPI:
    """Create and configure the EdgeSentinel FastAPI event receiver app."""
    resolved_log = Path(
        events_log_path
        or os.environ.get("EDGESENTINEL_EVENTS_LOG", str(DEFAULT_EVENTS_LOG))
    )
    store = EventStore(resolved_log)

    application = FastAPI(
        title="EdgeSentinel Event Receiver",
        version=SCHEMA_VERSION,
        description=(
            "Week 4 FastAPI backend (M5) that validates and persists structured "
            "restricted-zone object detection events from M1/M3/M4."
        ),
    )
    application.state.event_store = store

    @application.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        """Return service readiness and persisted event count."""
        return {
            "status": "ok",
            "service": "edgesentinel-event-receiver",
            "schema_version": SCHEMA_VERSION,
            "events_recorded": store.count(),
        }

    @application.get("/schema", tags=["schema"])
    def get_event_schema() -> dict[str, Any]:
        """Return the active JSON Schema for incoming zone detection events."""
        return ZoneEventIn.model_json_schema()

    @application.post(
        "/events",
        response_model=EventIngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["events"],
    )
    def ingest_event(payload: ZoneEventIn) -> EventIngestResponse:
        """Validate and store a single structured zone detection event."""
        stored = store.append(payload)
        return EventIngestResponse(event=stored)

    @application.post(
        "/events/batch",
        response_model=BatchIngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["events"],
    )
    def ingest_events_batch(payload: BatchZoneEventsIn) -> BatchIngestResponse:
        """Validate and store a batch of structured zone detection events."""
        stored = store.append_batch(payload.events)
        return BatchIngestResponse(
            accepted_count=len(stored),
            event_ids=[item.event_id for item in stored],
        )

    @application.get(
        "/events",
        response_model=list[ZoneEventStored],
        tags=["events"],
    )
    def list_events(
        zone_id: str | None = Query(default=None),
        class_name: str | None = Query(default=None),
        inside_zone: bool | None = Query(default=None),
        event_type: EventType | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> list[ZoneEventStored]:
        """List stored events (newest first) with optional filtering."""
        return store.list_events(
            zone_id=zone_id,
            class_name=class_name,
            inside_zone=inside_zone,
            event_type=event_type,
            limit=limit,
        )

    @application.get(
        "/events/stats",
        response_model=EventStatsResponse,
        tags=["events"],
    )
    def event_stats() -> EventStatsResponse:
        """Return aggregated event counts by zone, class, and severity."""
        return store.stats()

    @application.get(
        "/events/{event_id}",
        response_model=ZoneEventStored,
        tags=["events"],
    )
    def get_event(event_id: str) -> ZoneEventStored:
        """Fetch a single stored event by ``event_id``."""
        found = store.get_event(event_id)
        if found is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Event not found: {event_id}",
            )
        return found

    @application.delete("/events", tags=["events"])
    def clear_events() -> dict[str, int]:
        """Clear all stored events (useful between integration demo runs)."""
        return {"cleared": store.clear()}

    return application


app = create_app()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for launching the FastAPI server via uvicorn."""
    parser = argparse.ArgumentParser(description="Run EdgeSentinel FastAPI event receiver.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    parser.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    parser.add_argument("--events-log", default=None, help="Override path to JSONL events log.")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Start the FastAPI event receiver using uvicorn."""
    import uvicorn

    args = parse_args(argv)
    if args.events_log:
        os.environ["EDGESENTINEL_EVENTS_LOG"] = args.events_log
    uvicorn.run(
        "src.backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
