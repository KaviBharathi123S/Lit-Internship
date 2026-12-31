# EdgeSentinel Week 4 — M5 FastAPI Event Receiver & JSON Schema

Owner: **M5 (Backend Development)**  
Branch: `feat/week4-m5-event-receiver`

---

## 1. JSON Event Schema Contract (`schemas/zone_event.schema.json`)

The schema defines the structured payload sent by **M1 (Event Integration)** combining **M3 (Detection Processing)** and **M4 (Zone Detection)** outputs:

- **`device_id`** *(required string)* — edge node identifier (e.g., `rpi5-edge-01`)
- **`detection`** *(required object)* — M3 output:
  - `class_name` *(string)*, `class_id` *(optional int >= 0)*
  - `confidence` *(float in `[0.0, 1.0]`)*
  - `bbox` *(`[x1, y1, x2, y2]`, 4 non-negative numbers with `x2 >= x1`, `y2 >= y1`)*
  - `coordinates` *(`{"x": float, "y": float}` anchor point used for point-in-polygon check)*
- **`zone`** *(required object)* — M4 output:
  - `zone_id` *(string)*, `zone_name` *(string)*, `inside_zone` *(bool)*
  - `polygon` *(optional `[[x, y], ...]` with `>= 3` vertices)*
- **Optional envelope fields (auto-filled by backend if omitted):**
  - `schema_version` (`"1.0.0"`), `event_id` (UUID4), `event_type` (`"zone_intrusion" | "zone_exit" | "zone_dwell" | "detection"`), `severity` (defaults to `"high"` if `inside_zone=true`, else `"low"`), `timestamp` (UTC ISO-8601), `source` (`"webcam"`), `frame_id` (`0`), `model`, `metadata`.

See [`schemas/sample_zone_event.json`](../schemas/sample_zone_event.json) for a full valid example.

---

## 2. Running the FastAPI Server

Install dependencies and launch from repository root:
```powershell
pip install -r requirements.txt
python -m src.backend.app --host 127.0.0.1 --port 8000
```
Or with uvicorn auto-reload during development:
```powershell
uvicorn src.backend.app:app --reload
```

- **Swagger UI (interactive docs):** `http://127.0.0.1:8000/docs`
- **Live JSON Schema:** `http://127.0.0.1:8000/schema`
- **Default event log file:** `outputs/events.jsonl` (override via `EDGESENTINEL_EVENTS_LOG` or `--events-log`)

---

## 3. Endpoints Summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service status, schema version, and total recorded events |
| `GET` | `/schema` | Returns JSON Schema for incoming `ZoneEventIn` payloads |
| `POST` | `/events` | Validates and stores a single event (`201 Created`) |
| `POST` | `/events/batch` | Validates and stores a batch (`1..500`) of events (`201 Created`) |
| `GET` | `/events` | Lists stored events newest-first (filters: `zone_id`, `class_name`, `inside_zone`, `event_type`, `limit`) |
| `GET` | `/events/stats` | Aggregated counts by zone, class, and severity |
| `GET` | `/events/{event_id}` | Fetch one event by ID (`404` if missing) |
| `DELETE` | `/events` | Clear stored events for clean demo resets |

---

## 4. Sending Test Events (For M1–M4 Integration)

### PowerShell
```powershell
$body = Get-Content schemas/sample_zone_event.json -Raw
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/events -ContentType "application/json" -Body $body
Invoke-RestMethod -Uri http://127.0.0.1:8000/events/stats
```

### Python (M1 Integration Snippet)
```python
import httpx

event = {
    "device_id": "rpi5-edge-01",
    "source": "video",
    "frame_id": 42,
    "model": "models/yolov8n_416.onnx",
    "detection": {
        "class_name": "person",
        "class_id": 0,
        "confidence": 0.91,
        "bbox": [120.0, 80.0, 260.0, 410.0],
        "coordinates": {"x": 190.0, "y": 410.0},
    },
    "zone": {
        "zone_id": "restricted_gate_a",
        "zone_name": "Restricted Entry Gate A",
        "inside_zone": True,
    },
}

resp = httpx.post("http://127.0.0.1:8000/events", json=event, timeout=5.0)
resp.raise_for_status()
print(resp.json())
```
