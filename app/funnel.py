"""
Conversion funnel: Entry → Zone Visit → Billing Queue → Purchase.

Session is the unit — not raw events. Re-entries must not double-count.

Funnel stages:
  1. Entry       — visitor crossed entry threshold (ENTRY or REENTRY)
  2. Zone Visit  — visitor entered at least one named zone (ZONE_ENTER)
  3. Billing     — visitor entered billing zone (BILLING_QUEUE_JOIN or ZONE_ENTER with billing zone)
  4. Purchase    — visitor was in billing and a POS transaction was recorded nearby
                   (we simulate this via BILLING_QUEUE_JOIN without subsequent ABANDON)

Session deduplication:
  - A visitor can have ENTRY + REENTRY in the same day. We count them as 1 unique visitor.
  - REENTRY events increment stage counts only if they represent distinct shopping sessions
    (separated by EXIT + some time gap).

Implementation: group events by visitor_id, then check which stages each visitor reached.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Set, List
from sqlalchemy.orm import Session
from sqlalchemy import distinct, func

from .database import EventRecord
from .models import FunnelResponse, FunnelStage

logger = logging.getLogger(__name__)


def _today_range():
    today = datetime.now(timezone.utc).date()
    start = datetime(today.year, today.month, today.day)
    end = start + timedelta(days=1)
    return start, end


def get_store_funnel(store_id: str, db: Session) -> FunnelResponse:
    """
    Compute conversion funnel for today.
    Session is the unit; each visitor_id counted at most once per stage.
    """
    start_dt, end_dt = _today_range()
    computed_at = datetime.utcnow().isoformat() + "Z"

    # Get all today's non-staff events for this store
    events = (
        db.query(
            EventRecord.visitor_id,
            EventRecord.event_type,
            EventRecord.zone_id,
            EventRecord.timestamp_dt,
        )
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.timestamp_dt >= start_dt,
            EventRecord.timestamp_dt < end_dt,
            EventRecord.is_staff == False,
        )
        .order_by(EventRecord.visitor_id, EventRecord.timestamp_dt)
        .all()
    )

    # Group by visitor
    visitor_events: Dict[str, List] = {}
    for evt in events:
        vid = evt.visitor_id
        if vid not in visitor_events:
            visitor_events[vid] = []
        visitor_events[vid].append(evt)

    # For each visitor, determine which funnel stages they reached
    stage_visitors: Dict[str, Set[str]] = {
        "entry": set(),
        "zone_visit": set(),
        "billing": set(),
        "purchase": set(),
    }

    for visitor_id, evts in visitor_events.items():
        event_types = {e.event_type for e in evts}
        zone_ids = {e.zone_id for e in evts if e.zone_id}

        # Stage 1: Entry
        if "ENTRY" in event_types or "REENTRY" in event_types:
            stage_visitors["entry"].add(visitor_id)

        # Stage 2: Zone Visit (any non-billing zone)
        has_zone_visit = any(
            e.event_type in ("ZONE_ENTER", "ZONE_DWELL")
            and e.zone_id
            and "BILLING" not in (e.zone_id or "").upper()
            for e in evts
        )
        if has_zone_visit:
            stage_visitors["zone_visit"].add(visitor_id)

        # Stage 3: Billing
        has_billing = any(
            e.event_type in ("BILLING_QUEUE_JOIN", "ZONE_ENTER")
            and e.zone_id
            and "BILLING" in (e.zone_id or "").upper()
            for e in evts
        )
        if has_billing:
            stage_visitors["billing"].add(visitor_id)

        # Stage 4: Purchase proxy
        # A visitor "purchased" if they joined billing AND did NOT abandon
        # i.e. BILLING_QUEUE_JOIN exists but BILLING_QUEUE_ABANDON does NOT
        has_billing_join = any(e.event_type == "BILLING_QUEUE_JOIN" for e in evts)
        has_abandon = any(e.event_type == "BILLING_QUEUE_ABANDON" for e in evts)
        if has_billing_join and not has_abandon:
            stage_visitors["purchase"].add(visitor_id)

    # Build funnel stages
    n_entry = len(stage_visitors["entry"])
    n_zone = len(stage_visitors["zone_visit"])
    n_billing = len(stage_visitors["billing"])
    n_purchase = len(stage_visitors["purchase"])

    def drop_off(current: int, prev: int) -> float:
        if prev == 0:
            return 0.0
        lost = prev - current
        return round(lost / prev * 100, 1)

    stages = [
        FunnelStage(stage="Entry", count=n_entry, drop_off_pct=0.0),
        FunnelStage(stage="Zone Visit", count=n_zone, drop_off_pct=drop_off(n_zone, n_entry)),
        FunnelStage(stage="Billing Queue", count=n_billing, drop_off_pct=drop_off(n_billing, n_zone)),
        FunnelStage(stage="Purchase", count=n_purchase, drop_off_pct=drop_off(n_purchase, n_billing)),
    ]

    return FunnelResponse(
        store_id=store_id,
        stages=stages,
        computed_at=computed_at,
    )
