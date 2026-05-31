"""
Event schema builder and JSONL emitter.

Responsible for constructing valid events and writing them to JSONL output.
Schema matches the challenge specification exactly.
"""

import uuid
import json
from typing import Optional
import logging

logger = logging.getLogger(__name__)

VALID_EVENT_TYPES = {
    "ENTRY",
    "EXIT",
    "ZONE_ENTER",
    "ZONE_EXIT",
    "ZONE_DWELL",
    "BILLING_QUEUE_JOIN",
    "BILLING_QUEUE_ABANDON",
    "REENTRY",
}


class EventEmitter:
    def __init__(self, output_path: str, buffer_size: int = 100):
        self.output_path = output_path
        self.buffer_size = buffer_size
        self._buffer: list[dict] = []
        self._file = open(output_path, "a", buffering=1)
        self._emitted_ids: set[str] = set()

    def build_event(
        self,
        store_id: str,
        camera_id: str,
        visitor_id: str,
        event_type: str,
        timestamp: str,
        zone_id: Optional[str],
        dwell_ms: int,
        is_staff: bool,
        confidence: float,
        queue_depth: Optional[int],
        sku_zone: Optional[str],
        session_seq: int,
    ) -> dict:
        """Build a validated event dict matching the required schema."""
        assert event_type in VALID_EVENT_TYPES, f"Invalid event_type: {event_type}"

        event_id = str(uuid.uuid4())
        # Guarantee uniqueness (extremely unlikely collision but be safe)
        while event_id in self._emitted_ids:
            event_id = str(uuid.uuid4())

        event = {
            "event_id": event_id,
            "store_id": store_id,
            "camera_id": camera_id,
            "visitor_id": visitor_id,
            "event_type": event_type,
            "timestamp": timestamp,
            "zone_id": zone_id,
            "dwell_ms": dwell_ms,
            "is_staff": is_staff,
            "confidence": round(float(confidence), 4),
            "metadata": {
                "queue_depth": queue_depth,
                "sku_zone": sku_zone,
                "session_seq": session_seq,
            },
        }
        return event

    def emit(self, event: dict):
        """Write event to output. Deduplicates by event_id."""
        event_id = event["event_id"]
        if event_id in self._emitted_ids:
            logger.warning(f"Duplicate event_id skipped: {event_id}")
            return

        self._emitted_ids.add(event_id)
        self._file.write(json.dumps(event) + "\n")
        self._file.flush()

    def flush(self):
        self._file.flush()

    def close(self):
        self._file.flush()
        self._file.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
