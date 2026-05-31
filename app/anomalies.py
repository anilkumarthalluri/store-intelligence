"""
Anomaly detection engine.

Detects three classes of operational anomalies:

1. BILLING_QUEUE_SPIKE
   Queue depth exceeds threshold (default: 5 people)
   Severity: WARN at 5+, CRITICAL at 10+

2. CONVERSION_DROP
   Conversion rate today vs 7-day rolling average drops > 30%
   Severity: INFO at 10–30% drop, WARN at 30–50%, CRITICAL at 50%+

3. DEAD_ZONE
   A zone has had no visits in the last 30 minutes
   Severity: INFO (could be normal during off-hours)

4. STALE_FEED (internal, surfaced on /health too)
   No events received for a store in > 10 minutes
   Severity: WARN

Design note: anomalies are computed fresh on each request (not persisted).
In production, we'd use a sliding window and alert only on state transitions
to avoid repeated notifications.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import List
from sqlalchemy.orm import Session
from sqlalchemy import func, distinct

from .database import EventRecord
from .models import AnomalyResponse, Anomaly

logger = logging.getLogger(__name__)

QUEUE_WARN_THRESHOLD = 5
QUEUE_CRITICAL_THRESHOLD = 10
CONVERSION_WARN_DROP = 0.30   # 30% below average → WARN
CONVERSION_CRITICAL_DROP = 0.50
DEAD_ZONE_MINUTES = 30
STALE_FEED_MINUTES = 10


def _today_range():
    today = datetime.now(timezone.utc).date()
    start = datetime(today.year, today.month, today.day)
    return start, start + timedelta(days=1)


def get_store_anomalies(store_id: str, db: Session) -> AnomalyResponse:
    computed_at = datetime.utcnow().isoformat() + "Z"
    anomalies: List[Anomaly] = []
    now = datetime.utcnow()
    start_dt, end_dt = _today_range()

    # ── 1. Billing Queue Spike ─────────────────────────────────────────────
    latest_queue = (
        db.query(EventRecord.queue_depth, EventRecord.timestamp)
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.event_type == "BILLING_QUEUE_JOIN",
            EventRecord.queue_depth.isnot(None),
        )
        .order_by(EventRecord.timestamp_dt.desc())
        .first()
    )

    if latest_queue and latest_queue.queue_depth is not None:
        qd = latest_queue.queue_depth
        if qd >= QUEUE_WARN_THRESHOLD:
            severity = "CRITICAL" if qd >= QUEUE_CRITICAL_THRESHOLD else "WARN"
            anomalies.append(Anomaly(
                anomaly_type="BILLING_QUEUE_SPIKE",
                severity=severity,
                description=f"Billing queue depth is {qd} — exceeds threshold of {QUEUE_WARN_THRESHOLD}.",
                suggested_action="Open additional checkout lanes or redirect floor staff to assist billing.",
                detected_at=computed_at,
                zone_id="BILLING",
                metric_value=float(qd),
                threshold=float(QUEUE_WARN_THRESHOLD),
            ))

    # ── 2. Conversion Drop vs 7-day Average ───────────────────────────────
    # Today's conversion rate
    today_entries = (
        db.query(func.count(distinct(EventRecord.visitor_id)))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type.in_(["ENTRY", "REENTRY"]),
        )
        .scalar() or 0
    )
    today_billing = (
        db.query(func.count(distinct(EventRecord.visitor_id)))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type == "BILLING_QUEUE_JOIN",
        )
        .scalar() or 0
    )
    today_conversion = today_billing / today_entries if today_entries > 0 else None

    # 7-day historical average (excluding today)
    seven_days_ago = start_dt - timedelta(days=7)
    hist_entries = (
        db.query(func.count(distinct(EventRecord.visitor_id)))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= seven_days_ago,
            EventRecord.timestamp_dt < start_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type.in_(["ENTRY", "REENTRY"]),
        )
        .scalar() or 0
    )
    hist_billing = (
        db.query(func.count(distinct(EventRecord.visitor_id)))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= seven_days_ago,
            EventRecord.timestamp_dt < start_dt,
            EventRecord.is_staff == False,
            EventRecord.event_type == "BILLING_QUEUE_JOIN",
        )
        .scalar() or 0
    )
    hist_conversion = hist_billing / hist_entries if hist_entries > 0 else None

    if today_conversion is not None and hist_conversion is not None and hist_conversion > 0:
        drop = (hist_conversion - today_conversion) / hist_conversion
        if drop >= CONVERSION_WARN_DROP:
            severity = "CRITICAL" if drop >= CONVERSION_CRITICAL_DROP else "WARN" if drop >= CONVERSION_WARN_DROP else "INFO"
            anomalies.append(Anomaly(
                anomaly_type="CONVERSION_DROP",
                severity=severity,
                description=(
                    f"Today's conversion rate ({today_conversion:.1%}) is {drop:.0%} below "
                    f"the 7-day average ({hist_conversion:.1%})."
                ),
                suggested_action="Review floor staff placement, check if high-traffic zones are staffed, inspect for stock-out in billing area.",
                detected_at=computed_at,
                metric_value=round(today_conversion, 4),
                threshold=round(hist_conversion, 4),
            ))

    # ── 3. Dead Zone (no visits in last 30 min) ───────────────────────────
    cutoff = now - timedelta(minutes=DEAD_ZONE_MINUTES)

    # Get all zones seen today
    all_zones = (
        db.query(distinct(EventRecord.zone_id))
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.zone_id.isnot(None),
            EventRecord.is_staff == False,
        )
        .all()
    )

    # For each zone, check last visit time
    for (zone_id,) in all_zones:
        if not zone_id:
            continue
        last_visit = (
            db.query(func.max(EventRecord.timestamp_dt))
            .filter(
                EventRecord.store_id == store_id,
                EventRecord.zone_id == zone_id,
                EventRecord.is_staff == False,
                EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            )
            .scalar()
        )
        if last_visit and last_visit < cutoff:
            minutes_since = int((now - last_visit).total_seconds() / 60)
            anomalies.append(Anomaly(
                anomaly_type="DEAD_ZONE",
                severity="INFO",
                description=f"Zone '{zone_id}' has had no customer visits in the last {minutes_since} minutes.",
                suggested_action=f"Check if '{zone_id}' zone display is accessible; consider repositioning a staff member to engage customers.",
                detected_at=computed_at,
                zone_id=zone_id,
                metric_value=float(minutes_since),
                threshold=float(DEAD_ZONE_MINUTES),
            ))

    # ── 4. Stale Feed ─────────────────────────────────────────────────────
    last_event = (
        db.query(func.max(EventRecord.timestamp_dt))
        .filter(EventRecord.store_id == store_id)
        .scalar()
    )
    if last_event:
        lag_minutes = (now - last_event).total_seconds() / 60
        if lag_minutes > STALE_FEED_MINUTES:
            anomalies.append(Anomaly(
                anomaly_type="STALE_FEED",
                severity="WARN",
                description=f"No events received from store '{store_id}' in {lag_minutes:.0f} minutes.",
                suggested_action="Check camera connectivity and detection pipeline process. Verify docker containers are running.",
                detected_at=computed_at,
                metric_value=round(lag_minutes, 1),
                threshold=float(STALE_FEED_MINUTES),
            ))

    return AnomalyResponse(
        store_id=store_id,
        anomalies=anomalies,
        computed_at=computed_at,
    )
