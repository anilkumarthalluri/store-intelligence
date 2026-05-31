"""
Zone heatmap: visit frequency + avg dwell, normalised 0–100.

Normalisation: visit_frequency = zone_visits / max_zone_visits * 100
data_confidence: False if fewer than 20 sessions in the time window (sparse data warning).
"""

import logging
from datetime import datetime, timezone, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import func

from .database import EventRecord
from .models import HeatmapResponse, ZoneHeatmapEntry

logger = logging.getLogger(__name__)

MIN_SESSIONS_FOR_CONFIDENCE = 20


def _today_range():
    today = datetime.now(timezone.utc).date()
    start = datetime(today.year, today.month, today.day)
    end = start + timedelta(days=1)
    return start, end


def get_store_heatmap(store_id: str, db: Session) -> HeatmapResponse:
    start_dt, end_dt = _today_range()
    computed_at = datetime.utcnow().isoformat() + "Z"

    # Count unique visitor-zone combinations (visits) and avg dwell
    rows = (
        db.query(
            EventRecord.zone_id,
            func.count(func.distinct(EventRecord.visitor_id)).label("unique_visitors"),
            func.avg(EventRecord.dwell_ms).label("avg_dwell"),
            func.count(EventRecord.id).label("event_count"),
        )
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_DWELL", "ZONE_EXIT"]),
            EventRecord.zone_id.isnot(None),
        )
        .group_by(EventRecord.zone_id)
        .all()
    )

    if not rows:
        return HeatmapResponse(store_id=store_id, zones=[], computed_at=computed_at)

    # Total unique sessions today (for confidence check)
    total_sessions = (
        db.query(func.count(func.distinct(EventRecord.visitor_id)))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type.in_(["ENTRY", "REENTRY"]),
        )
        .scalar()
        or 0
    )

    high_confidence = total_sessions >= MIN_SESSIONS_FOR_CONFIDENCE

    # Normalise visit counts 0–100
    max_visitors = max((row.unique_visitors or 1) for row in rows)

    zones = []
    for row in rows:
        if not row.zone_id:
            continue
        freq_normalised = round((row.unique_visitors or 0) / max_visitors * 100, 1)
        avg_dwell_s = round((row.avg_dwell or 0) / 1000, 1)
        zones.append(
            ZoneHeatmapEntry(
                zone_id=row.zone_id,
                visit_frequency=freq_normalised,
                avg_dwell_seconds=avg_dwell_s,
                data_confidence=high_confidence,
            )
        )

    # Sort by visit frequency descending
    zones.sort(key=lambda z: z.visit_frequency, reverse=True)

    return HeatmapResponse(store_id=store_id, zones=zones, computed_at=computed_at)
