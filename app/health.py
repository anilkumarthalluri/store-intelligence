"""
Health endpoint — what an on-call engineer checks first.

Returns:
- Overall service status: healthy / degraded / unavailable
- Per-store: last event timestamp, lag, event count in last hour
- DB connectivity
- Uptime

STALE_FEED warning triggered if any store's last event is > 10 min ago.
"""

import time
import logging
from datetime import datetime, timezone, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import func, distinct

from .database import EventRecord, check_db_health
from .models import HealthResponse, StoreHealthStatus

logger = logging.getLogger(__name__)

_start_time = time.time()
STALE_THRESHOLD_MINUTES = 10


def get_health(db: Session) -> HealthResponse:
    checked_at = datetime.utcnow().isoformat() + "Z"
    uptime = time.time() - _start_time

    db_ok = check_db_health()
    if not db_ok:
        return HealthResponse(
            status="unavailable",
            stores=[],
            db_connected=False,
            uptime_seconds=round(uptime, 1),
            checked_at=checked_at,
        )

    now = datetime.utcnow()
    one_hour_ago = now - timedelta(hours=1)

    # Get all known stores
    store_rows = (
        db.query(distinct(EventRecord.store_id))
        .all()
    )

    store_statuses = []
    any_stale = False

    for (store_id,) in store_rows:
        # Last event time
        last_ts = (
            db.query(func.max(EventRecord.timestamp_dt))
            .filter(EventRecord.store_id == store_id)
            .scalar()
        )

        # Event count last hour
        event_count = (
            db.query(func.count(EventRecord.id))
            .filter(
                EventRecord.store_id == store_id,
                EventRecord.timestamp_dt >= one_hour_ago,
            )
            .scalar()
            or 0
        )

        if last_ts is None:
            status = "NO_DATA"
            lag_seconds = None
        else:
            lag_seconds = round((now - last_ts).total_seconds(), 1)
            lag_minutes = lag_seconds / 60
            if lag_minutes > STALE_THRESHOLD_MINUTES:
                status = "STALE_FEED"
                any_stale = True
            else:
                status = "OK"

        store_statuses.append(StoreHealthStatus(
            store_id=store_id,
            last_event_timestamp=last_ts.isoformat() + "Z" if last_ts else None,
            lag_seconds=lag_seconds,
            status=status,
            event_count_last_hour=event_count,
        ))

    overall = "degraded" if any_stale else "healthy"
    if not store_statuses:
        overall = "healthy"  # Fresh instance, no data yet — still healthy

    return HealthResponse(
        status=overall,
        stores=store_statuses,
        db_connected=True,
        uptime_seconds=round(uptime, 1),
        checked_at=checked_at,
    )
