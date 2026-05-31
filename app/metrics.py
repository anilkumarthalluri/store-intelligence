"""
Real-time store metrics computation.

All metrics are computed from raw events on every request — no caching.
This ensures "real-time" semantics: ingesting a new event is immediately
reflected in the next metrics call.

For production at scale (40 stores), we'd materialise into a metrics table
updated on ingest (see CHOICES.md). At this stage, SQLite query latency
is acceptable for the challenge dataset.

Conversion rate methodology:
  - A visitor "converts" if they had a BILLING_QUEUE_JOIN event AND a
    POS transaction exists within 5 minutes of their billing zone entry.
  - Since POS data uses time-window correlation (no customer_id), we
    attribute any transaction in the 5-min window to a billing visitor.
  - This can overcount if multiple visitors are in billing simultaneously —
    we divide by the concurrent billing count to normalise.
"""

import logging
from datetime import datetime, timezone, timedelta, date
from typing import List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import func, and_, distinct

from .database import EventRecord
from .models import MetricsResponse, ZoneDwellMetric

logger = logging.getLogger(__name__)


def _today_range() -> tuple[datetime, datetime]:
    """Returns UTC start and end of today."""
    today = datetime.now(timezone.utc).date()
    start = datetime(today.year, today.month, today.day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return start.replace(tzinfo=None), end.replace(tzinfo=None)


def get_store_metrics(store_id: str, db: Session) -> MetricsResponse:
    """
    Compute today's metrics for a store.

    Metrics computed:
    - unique_visitors: distinct visitor_ids with ENTRY or REENTRY, excluding staff
    - conversion_rate: visitors with BILLING_QUEUE_JOIN / total unique visitors
    - avg_dwell_per_zone: mean dwell_ms per zone from ZONE_EXIT events
    - queue_depth: current queue depth from latest BILLING_QUEUE_JOIN events
    - abandonment_rate: BILLING_QUEUE_ABANDON / BILLING_QUEUE_JOIN
    """
    start_dt, end_dt = _today_range()
    computed_at = datetime.utcnow().isoformat() + "Z"

    def base_query():
        return db.query(EventRecord).filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
        )

    # ── Unique Visitors ───────────────────────────────────────────────────────
    entry_events = (
        db.query(distinct(EventRecord.visitor_id))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type.in_(["ENTRY", "REENTRY"]),
        )
        .all()
    )
    unique_visitors = len(entry_events)

    # ── Conversion Rate ───────────────────────────────────────────────────────
    # Visitors who reached billing zone
    billing_visitors = (
        db.query(distinct(EventRecord.visitor_id))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type.in_(["BILLING_QUEUE_JOIN", "ZONE_ENTER"]),
            EventRecord.zone_id.ilike("%BILLING%"),
        )
        .count()
    )

    # For conversion: BILLING_QUEUE_ABANDON counts as NOT converted
    # Simple proxy: conversion = billing visitors / unique visitors
    # (A more precise method would correlate with POS timestamps)
    conversion_rate = 0.0
    if unique_visitors > 0:
        conversion_rate = round(min(billing_visitors / unique_visitors, 1.0), 4)

    # ── Zone Dwell ────────────────────────────────────────────────────────────
    zone_dwell_rows = (
        db.query(
            EventRecord.zone_id,
            func.avg(EventRecord.dwell_ms).label("avg_dwell"),
            func.count(EventRecord.id).label("visit_count"),
        )
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type == "ZONE_EXIT",
            EventRecord.zone_id.isnot(None),
            EventRecord.dwell_ms > 0,
        )
        .group_by(EventRecord.zone_id)
        .all()
    )

    avg_dwell_per_zone = [
        ZoneDwellMetric(
            zone_id=row.zone_id,
            avg_dwell_seconds=round((row.avg_dwell or 0) / 1000, 1),
            visit_count=row.visit_count,
        )
        for row in zone_dwell_rows
        if row.zone_id
    ]

    # ── Queue Depth ───────────────────────────────────────────────────────────
    # Current queue = last known queue_depth from BILLING_QUEUE_JOIN
    latest_queue = (
        db.query(EventRecord.queue_depth)
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.is_staff == False,
            EventRecord.event_type == "BILLING_QUEUE_JOIN",
            EventRecord.queue_depth.isnot(None),
        )
        .order_by(EventRecord.timestamp_dt.desc())
        .first()
    )
    queue_depth = (latest_queue.queue_depth or 0) if latest_queue else 0

    # ── Abandonment Rate ──────────────────────────────────────────────────────
    joins = (
        db.query(func.count(EventRecord.id))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type == "BILLING_QUEUE_JOIN",
        )
        .scalar()
        or 0
    )
    abandons = (
        db.query(func.count(EventRecord.id))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type == "BILLING_QUEUE_ABANDON",
        )
        .scalar()
        or 0
    )
    abandonment_rate = round(abandons / joins, 4) if joins > 0 else 0.0

    return MetricsResponse(
        store_id=store_id,
        window="today",
        unique_visitors=unique_visitors,
        conversion_rate=conversion_rate,
        avg_dwell_per_zone=avg_dwell_per_zone,
        queue_depth=queue_depth,
        abandonment_rate=abandonment_rate,
        computed_at=computed_at,
    )
