"""Thread-safe JSONL storage backend for EdgeSentinel Week 4 zone events."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from src.backend.schemas import EventStatsResponse, ZoneEventIn, ZoneEventStored


class EventStore:
    """Append-only JSONL event store with filtering and summary statistics."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self._lock = Lock()

    def _read_all_unlocked(self) -> list[ZoneEventStored]:
        """Read all stored events from disk (caller must hold ``self._lock``)."""
        if not self.log_path.is_file():
            return []
        events: list[ZoneEventStored] = []
        for raw_line in self.log_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            events.append(ZoneEventStored.model_validate_json(line))
        return events

    def _to_stored(self, event: ZoneEventIn) -> ZoneEventStored:
        """Convert an incoming event into a persisted record with receipt timestamp."""
        data = event.model_dump()
        data["received_at"] = datetime.now(timezone.utc)
        return ZoneEventStored.model_validate(data)

    def append(self, event: ZoneEventIn) -> ZoneEventStored:
        """Persist a single validated zone event and return the stored record."""
        stored = self._to_stored(event)
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(stored.model_dump_json() + "\n")
        return stored

    def append_batch(self, events: list[ZoneEventIn]) -> list[ZoneEventStored]:
        """Persist a batch of validated zone events in order."""
        stored_list = [self._to_stored(event) for event in events]
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                for stored in stored_list:
                    handle.write(stored.model_dump_json() + "\n")
        return stored_list

    def list_events(
        self,
        zone_id: str | None = None,
        class_name: str | None = None,
        inside_zone: bool | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[ZoneEventStored]:
        """Return stored events matching filters, newest first."""
        with self._lock:
            records = self._read_all_unlocked()

        filtered = []
        for item in reversed(records):
            if zone_id is not None and item.zone.zone_id != zone_id:
                continue
            if class_name is not None and item.detection.class_name != class_name:
                continue
            if inside_zone is not None and item.zone.inside_zone is not inside_zone:
                continue
            if event_type is not None and item.event_type != event_type:
                continue
            filtered.append(item)
            if len(filtered) >= limit:
                break
        return filtered

    def get_event(self, event_id: str) -> ZoneEventStored | None:
        """Look up a stored event by ``event_id``."""
        with self._lock:
            for item in reversed(self._read_all_unlocked()):
                if item.event_id == event_id:
                    return item
        return None

    def count(self) -> int:
        """Return total number of persisted events."""
        with self._lock:
            return len(self._read_all_unlocked())

    def stats(self) -> EventStatsResponse:
        """Aggregate event counts by zone, class, and severity."""
        with self._lock:
            records = self._read_all_unlocked()

        by_zone: Counter[str] = Counter()
        by_class: Counter[str] = Counter()
        by_severity: Counter[str] = Counter()
        intrusion_count = 0

        for item in records:
            by_zone[item.zone.zone_id] += 1
            by_class[item.detection.class_name] += 1
            if item.severity:
                by_severity[item.severity] += 1
            if item.zone.inside_zone:
                intrusion_count += 1

        latest = records[-1].received_at if records else None
        return EventStatsResponse(
            total_events=len(records),
            intrusion_events=intrusion_count,
            by_zone=dict(by_zone),
            by_class=dict(by_class),
            by_severity=dict(by_severity),
            latest_event_at=latest,
        )

    def clear(self) -> int:
        """Delete all stored events and return how many records were cleared."""
        with self._lock:
            count = len(self._read_all_unlocked())
            if self.log_path.is_file():
                self.log_path.unlink()
            return count
