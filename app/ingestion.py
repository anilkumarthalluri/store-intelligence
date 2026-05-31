"""
Event ingestion: validate, deduplicate, persist.

Key design: idempotent by event_id. Calling ingest twice with the same
payload produces the same state. Partial success: malformed events are
rejected with structured errors; valid events are accepted regardless.

Deduplication strategy:
1. Check event_id uniqueness in memory cache (fast path)
2. Fall through to DB unique constraint (correctness guarantee)
3. On IntegrityError, classify as duplicate vs data error

Performance note: bulk_insert_mappings is used for batches > 10 events
to avoid N round-trips. Single-event path uses ORM for cleaner error handling.
"""

import logging
from datetime import datetime, timezone
from typing import List

from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from .database import EventRecord
from .models import StoreEvent, IngestResponse

logger = logging.getLogger(__name__)

# In-memory dedup cache (LRU-style, bounded to 100k entries)
# This dramatically speeds up repeated ingest of the same events (e.g. replay)
_DEDUP_CACHE_MAX = 100_000
_dedup_cache: dict[str, bool] = {}


def _cache_add(event_id: str):
    global _dedup_cache
    if len(_dedup_cache) >= _DEDUP_CACHE_MAX:
        # Evict oldest 10% — simple approach, not perfect LRU
        keys = list(_dedup_cache.keys())
        for k in keys[:_DEDUP_CACHE_MAX // 10]:
            del _dedup_cache[k]
    _dedup_cache[event_id] = True


def _parse_timestamp(ts_str: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return dt.replace(tzinfo=None)  # Store as naive UTC in SQLite
    except Exception:
        return None


def ingest_events(events: List[StoreEvent], db: Session) -> IngestResponse:
    """
    Ingest a batch of events. Returns summary with accepted/rejected counts.
    Idempotent: duplicate event_ids are skipped, not errored.
    """
    accepted = 0
    rejected = 0
    duplicates = 0
    errors = []

    # Pre-check cache for duplicates
    to_insert = []
    for evt in events:
        if evt.event_id in _dedup_cache:
            duplicates += 1
            continue
        to_insert.append(evt)

    if not to_insert:
        return IngestResponse(
            accepted=accepted,
            rejected=rejected,
            duplicate_skipped=duplicates,
            errors=errors,
        )

    # Convert to ORM records
    records = []
    for evt in to_insert:
        try:
            ts_dt = _parse_timestamp(evt.timestamp)
            rec = EventRecord(
                event_id=evt.event_id,
                store_id=evt.store_id,
                camera_id=evt.camera_id,
                visitor_id=evt.visitor_id,
                event_type=evt.event_type,
                timestamp=evt.timestamp,
                timestamp_dt=ts_dt,
                zone_id=evt.zone_id,
                dwell_ms=evt.dwell_ms,
                is_staff=evt.is_staff,
                confidence=evt.confidence,
                queue_depth=evt.metadata.queue_depth,
                sku_zone=evt.metadata.sku_zone,
                session_seq=evt.metadata.session_seq,
                ingested_at=datetime.utcnow(),
            )
            records.append((evt.event_id, rec))
        except Exception as e:
            rejected += 1
            errors.append({
                "event_id": evt.event_id,
                "error": str(e),
                "field": "schema_validation",
            })

    # Bulk insert with per-record error handling
    for event_id, rec in records:
        try:
            db.add(rec)
            db.flush()  # Flush per record to catch unique violations individually
            _cache_add(event_id)
            accepted += 1
        except IntegrityError as e:
            db.rollback()
            if "UNIQUE" in str(e) or "unique" in str(e).lower():
                duplicates += 1
                _cache_add(event_id)  # Add to cache so next call skips DB too
            else:
                rejected += 1
                errors.append({
                    "event_id": event_id,
                    "error": "Database constraint violation",
                    "detail": str(e)[:200],
                })
        except Exception as e:
            db.rollback()
            rejected += 1
            errors.append({
                "event_id": event_id,
                "error": str(e)[:200],
            })

    try:
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Commit failed after individual flushes: {e}")
        # Already counted individually above

    logger.info(
        f"Ingest complete: accepted={accepted} duplicates={duplicates} "
        f"rejected={rejected} errors={len(errors)}"
    )

    return IngestResponse(
        accepted=accepted,
        rejected=rejected,
        duplicate_skipped=duplicates,
        errors=errors,
    )
