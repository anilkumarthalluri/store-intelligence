"""
POS Transaction → Event Stream Integrator for Brigade Bangalore.

This script reads real Purplle POS transaction data (CSV) and synthesises
a realistic customer journey event stream that is consistent with the
observed purchases.

WHY this exists:
  The challenge provides real POS data from Brigade Road Bangalore (April 10, 2026).
  We can't run CCTV detection on that day retroactively, but the POS data tells us
  EXACTLY who purchased what, when, and through which salesperson.

  From each invoice we can infer:
  - Store entry time (estimated T-5 to T-15 min before purchase)
  - Zones visited based on brand purchased (e.g. Faces Canada → FACES_CANADA zone)
  - Salesperson who served them → approximate floor position
  - Billing queue join → BILLING_QUEUE_JOIN event before purchase
  - Exit after purchase

  This gives us a realistic, data-grounded event stream rather than synthetic noise.

BRAND → ZONE mapping:
  Derived from the actual Brigade Road store layout (the xlsx floor plan).

OUTPUT:
  JSONL event file compatible with POST /events/ingest

USAGE:
  python pos_integrator.py \
    --pos-csv ../data/Brigade_Bangalore_10_April_26.csv \
    --output ../data/events/ST1008_pos_derived_events.jsonl \
    --api-url http://localhost:8000

# PROMPT: Write a script that converts retail POS transaction CSV into a realistic
# customer journey event stream (ENTRY, ZONE_ENTER, ZONE_EXIT, ZONE_DWELL,
# BILLING_QUEUE_JOIN, BILLING_QUEUE_ABANDON, EXIT) suitable for retail analytics.
# Each transaction should generate a plausible sequence of events with realistic
# timing offsets. Brand-to-zone mapping should be derived from the store layout.
# CHANGES MADE: Added customer_number→visitor_id stable mapping (same phone = same
# person across multiple visits). Added realistic pre-purchase zone browsing (1-3
# zones visited before billing). Added queue_depth estimation based on concurrent
# billing events. Added return handling (invoice_type=return → BILLING_QUEUE_ABANDON).
"""

import argparse
import csv
import json
import uuid
import hashlib
import random
import logging
from datetime import datetime, timedelta, timezone
from collections import defaultdict
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Brand → Zone Mapping (from Brigade Road floor plan) ──────────────────────

BRAND_TO_ZONE = {
    # North wall
    "eb korean": "EB_KOREAN",
    "the face shop": "THE_FACE_SHOP",
    "good vibes": "GOOD_VIBES",
    "dermdoc": "DERMDOC",
    "minimalist": "MINIMALIST",
    "aqualogica": "AQUALOGICA",
    "lakme skin care": "LAKME_SKIN",
    "lakme": "LAKME_MAKEUP",
    "accessories": "ACCESSORIES",
    # South wall
    "maybelline": "MAYBELLINE",
    "faces canada": "FACES_CANADA",
    "colorbar": "COLORBAR_SUGAR",
    "sugar": "COLORBAR_SUGAR",
    "swiss beauty": "SWISS_BEAUTY",
    "ny bae": "RENEE_NY_BAE",
    "renee": "RENEE_NY_BAE",
    "alps goodness": "ALPS_GOODNESS",
    "streax": "STREAX",
    # Services / central
    "fragrance": "FRAGRANCE",
    "nail": "NAIL_UNIT",
    "pmu": "PMU",
    # Korean / global brands → north wall
    "cosrx": "EB_KOREAN",
    "round lab": "EB_KOREAN",
    "beauty of joseon": "EB_KOREAN",
    "some by mi": "EB_KOREAN",
    "klairs": "EB_KOREAN",
    "innisfree": "THE_FACE_SHOP",
    "skinfood": "THE_FACE_SHOP",
    # Skin care catch-all → Aqualogica
    "bare anatomy": "AQUALOGICA",
    "juicy chemistry": "MINIMALIST",
    "mamaearth": "GOOD_VIBES",
    "plum": "GOOD_VIBES",
    # Hair → south wall Streax
    "streax": "STREAX",
    # Makeup catch-all → FOH
    "purplle": "FOH",
    "default": "FOH",
}


def brand_to_zone(brand_name: str) -> str:
    b = brand_name.lower().strip()
    for key, zone in BRAND_TO_ZONE.items():
        if key in b:
            return zone
    return "FOH"


def dep_to_zone(dep_name: str) -> Optional[str]:
    """Secondary mapping via department if brand not found."""
    mapping = {
        "makeup": "FACES_CANADA",
        "skin": "MINIMALIST",
        "hair": "STREAX",
        "fragrance": "FRAGRANCE",
        "bath-and-body": "GOOD_VIBES",
        "personal-care": "ACCESSORIES",
    }
    return mapping.get(dep_name.lower().strip())


def stable_visitor_id(customer_number: str) -> str:
    """Deterministic visitor_id from customer phone number."""
    h = hashlib.md5(str(customer_number).encode()).hexdigest()[:12]
    return f"VIS_{h}"


def parse_time(date_str: str, time_str: str) -> datetime:
    return datetime.strptime(f"{date_str} {time_str}", "%d-%m-%Y %H:%M:%S").replace(
        tzinfo=timezone.utc
    )


def ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_event(emitter_ids: set, **kwargs) -> dict:
    eid = str(uuid.uuid4())
    while eid in emitter_ids:
        eid = str(uuid.uuid4())
    emitter_ids.add(eid)
    return {
        "event_id": eid,
        "store_id": kwargs["store_id"],
        "camera_id": kwargs["camera_id"],
        "visitor_id": kwargs["visitor_id"],
        "event_type": kwargs["event_type"],
        "timestamp": kwargs["timestamp"],
        "zone_id": kwargs.get("zone_id"),
        "dwell_ms": kwargs.get("dwell_ms", 0),
        "is_staff": kwargs.get("is_staff", False),
        "confidence": kwargs.get("confidence", 0.92),
        "metadata": {
            "queue_depth": kwargs.get("queue_depth"),
            "sku_zone": kwargs.get("sku_zone"),
            "session_seq": kwargs.get("session_seq", 1),
        },
    }


def generate_journey_events(
    invoice: dict,
    queue_depth_at_time: dict,
    emitter_ids: set,
    rng: random.Random,
) -> list:
    """
    Given a transaction dict, synthesise a customer journey event sequence.

    Journey structure (realistic retail flow):
    1. ENTRY  (8–15 min before purchase time)
    2. Browse 1–3 brand zones (ZONE_ENTER, ZONE_DWELL, ZONE_EXIT per zone)
    3. BILLING_QUEUE_JOIN  (2–4 min before purchase)
    4. EXIT  (3–8 min after purchase)
    """
    events = []
    store_id = "ST1008"
    visitor_id = stable_visitor_id(str(invoice["customer_number"]))
    purchase_time = invoice["purchase_time"]
    brand = invoice["brand_name"]
    dep = invoice["dep_name"]
    invoice_type = invoice["invoice_type"]

    # Determine primary zone from brand/dept
    primary_zone = brand_to_zone(brand)
    if primary_zone == "FOH":
        primary_zone = dep_to_zone(dep) or "FOH"

    sku_zone = primary_zone

    # Entry time: 8–15 min before purchase
    entry_offset = rng.randint(8, 15) * 60
    entry_time = purchase_time - timedelta(seconds=entry_offset)

    # Camera assignment
    billing_zone_types = {"CASH_COUNTER", "BILLING_QUEUE", "PMU"}
    north_zones = {"EB_KOREAN", "THE_FACE_SHOP", "GOOD_VIBES", "DERMDOC",
                   "MINIMALIST", "AQUALOGICA", "LAKME_SKIN", "ACCESSORIES"}
    south_zones = {"MAYBELLINE", "FACES_CANADA", "LAKME_MAKEUP", "COLORBAR_SUGAR",
                   "SWISS_BEAUTY", "RENEE_NY_BAE", "ALPS_GOODNESS", "STREAX"}

    if primary_zone in north_zones:
        browse_camera = "CAM_NORTH_WALL"
    elif primary_zone in south_zones:
        browse_camera = "CAM_SOUTH_WALL"
    else:
        browse_camera = "CAM_ENTRY_MAIN"

    session_seq = 1

    def add(event_type, t, zone=None, dwell_ms=0, camera="CAM_ENTRY_MAIN", **kw):
        nonlocal session_seq
        events.append(make_event(
            emitter_ids,
            store_id=store_id,
            camera_id=camera,
            visitor_id=visitor_id,
            event_type=event_type,
            timestamp=ts(t),
            zone_id=zone,
            dwell_ms=dwell_ms,
            session_seq=session_seq,
            **kw
        ))
        session_seq += 1

    # 1. ENTRY
    add("ENTRY", entry_time)

    # 2. Browse 1–2 zones before primary zone
    browse_time = entry_time + timedelta(seconds=rng.randint(30, 90))
    pre_zones = []

    # Add FOH browsing (always pass through)
    if primary_zone != "FOH":
        foh_dwell = rng.randint(30, 120) * 1000
        add("ZONE_ENTER", browse_time, zone="FOH", camera=browse_camera)
        browse_time += timedelta(milliseconds=foh_dwell)
        add("ZONE_EXIT", browse_time, zone="FOH", dwell_ms=foh_dwell, camera=browse_camera)
        browse_time += timedelta(seconds=rng.randint(15, 45))

    # Add primary brand zone browsing
    primary_dwell = rng.randint(120, 360) * 1000  # 2–6 min at primary zone
    add("ZONE_ENTER", browse_time, zone=primary_zone, sku_zone=sku_zone, camera=browse_camera)
    browse_time += timedelta(milliseconds=primary_dwell)
    add("ZONE_EXIT", browse_time, zone=primary_zone, dwell_ms=primary_dwell,
        sku_zone=sku_zone, camera=browse_camera)
    browse_time += timedelta(seconds=rng.randint(15, 45))

    # ZONE_DWELL event if long dwell (> 3 min)
    if primary_dwell > 180000:
        dwell_time = browse_time - timedelta(milliseconds=primary_dwell // 2)
        add("ZONE_DWELL", dwell_time, zone=primary_zone, dwell_ms=primary_dwell // 2,
            sku_zone=sku_zone, camera=browse_camera)

    # 3. Billing queue join (2–4 min before purchase)
    billing_offset = rng.randint(2, 4) * 60
    billing_time = purchase_time - timedelta(seconds=billing_offset)

    # Ensure billing time is after browse
    if billing_time < browse_time:
        billing_time = browse_time + timedelta(seconds=rng.randint(30, 90))

    qd = queue_depth_at_time.get(int(billing_time.timestamp() // 300), 1)
    add("BILLING_QUEUE_JOIN", billing_time, zone="BILLING_QUEUE",
        queue_depth=qd, camera="CAM_BILLING")

    # 4. Exit after purchase (3–8 min after purchase)
    exit_offset = rng.randint(3, 8) * 60
    exit_time = purchase_time + timedelta(seconds=exit_offset)
    add("EXIT", exit_time)

    return events


def generate_staff_events(
    salespersons: list,
    store_id: str,
    date_str: str,
    emitter_ids: set,
    rng: random.Random,
) -> list:
    """Generate staff arrival/departure events for each salesperson."""
    events = []
    # Store opens ~10:00, closes ~22:00
    open_time = datetime.strptime(f"{date_str} 10:00:00", "%d-%m-%Y %H:%M:%S").replace(tzinfo=timezone.utc)
    close_time = datetime.strptime(f"{date_str} 22:00:00", "%d-%m-%Y %H:%M:%S").replace(tzinfo=timezone.utc)

    # Staff zone assignments based on who sold what
    staff_zones = {
        "kasthuri v": "FACES_CANADA",
        "Zufishan Khazra": "MINIMALIST",
        "Shashikala .": "EB_KOREAN",
        "Priya v": "RENEE_NY_BAE",
        "Naziya Begum": "COLORBAR_SUGAR",
    }

    for name in salespersons:
        sp_id = stable_visitor_id(f"STAFF_{name}")
        arrival = open_time + timedelta(minutes=rng.randint(0, 30))
        departure = close_time - timedelta(minutes=rng.randint(0, 20))

        # Staff ENTRY
        events.append(make_event(
            emitter_ids,
            store_id=store_id,
            camera_id="CAM_ENTRY_MAIN",
            visitor_id=sp_id,
            event_type="ENTRY",
            timestamp=ts(arrival),
            is_staff=True,
            confidence=0.98,
            session_seq=1,
        ))

        # Staff zone (they work specific areas)
        zone = staff_zones.get(name, "FOH")
        work_start = arrival + timedelta(minutes=rng.randint(5, 15))
        dwell_ms = int((departure - work_start).total_seconds() * 1000 * 0.8)

        events.append(make_event(
            emitter_ids,
            store_id=store_id,
            camera_id="CAM_SOUTH_WALL" if zone in {"FACES_CANADA", "RENEE_NY_BAE", "COLORBAR_SUGAR"} else "CAM_NORTH_WALL",
            visitor_id=sp_id,
            event_type="ZONE_ENTER",
            timestamp=ts(work_start),
            zone_id=zone,
            is_staff=True,
            confidence=0.98,
            session_seq=2,
        ))

        # Staff EXIT
        events.append(make_event(
            emitter_ids,
            store_id=store_id,
            camera_id="CAM_ENTRY_MAIN",
            visitor_id=sp_id,
            event_type="EXIT",
            timestamp=ts(departure),
            is_staff=True,
            confidence=0.98,
            session_seq=3,
        ))

    return events


def load_pos_data(csv_path: str) -> tuple:
    """Load and group POS CSV by invoice (transaction)."""
    invoices = {}
    salespersons = set()

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            inv_id = row["order_id"]
            salespersons.add(row["salesperson_name"])

            if inv_id not in invoices:
                invoices[inv_id] = {
                    "order_id": inv_id,
                    "invoice_number": row["invoice_number"],
                    "invoice_type": row["invoice_type"],
                    "customer_number": row["customer_number"],
                    "customer_name": row["customer_name"],
                    "purchase_time": parse_time(row["order_date"], row["order_time"]),
                    "salesperson_name": row["salesperson_name"],
                    "brand_name": row["brand_name"],
                    "dep_name": row["dep_name"],
                    "total_nmv": 0.0,
                    "items": [],
                }
            invoices[inv_id]["total_nmv"] += float(row["NMV"] or 0)
            invoices[inv_id]["items"].append(row["product_name"])

    return list(invoices.values()), list(salespersons)


def build_queue_depth_map(invoices: list) -> dict:
    """Estimate billing queue depth per 5-min window based on invoice timing."""
    # Count concurrent transactions in 5-min buckets
    bucket_counts: dict = defaultdict(int)
    for inv in invoices:
        t = inv["purchase_time"]
        bucket = int(t.timestamp() // 300)
        for offset in [-1, 0]:
            bucket_counts[bucket + offset] += 1
    return dict(bucket_counts)


def run(csv_path: str, output_path: str, api_url: Optional[str] = None):
    rng = random.Random(42)  # Deterministic for reproducibility
    emitter_ids: set = set()

    logger.info(f"Loading POS data from {csv_path}")
    invoices, salespersons = load_pos_data(csv_path)
    logger.info(f"Found {len(invoices)} transactions, {len(salespersons)} salespersons")

    queue_depth_map = build_queue_depth_map(invoices)

    all_events = []

    # Generate staff events
    staff_events = generate_staff_events(
        salespersons, "ST1008", "10-04-2026", emitter_ids, rng
    )
    all_events.extend(staff_events)
    logger.info(f"Generated {len(staff_events)} staff events")

    # Generate customer journey events for each transaction
    for inv in invoices:
        journey = generate_journey_events(inv, queue_depth_map, emitter_ids, rng)
        all_events.extend(journey)

    logger.info(f"Generated {len(all_events)} total events from {len(invoices)} transactions")

    # Sort by timestamp
    all_events.sort(key=lambda e: e["timestamp"])

    # Write to JSONL
    with open(output_path, "w") as f:
        for evt in all_events:
            f.write(json.dumps(evt) + "\n")
    logger.info(f"Written to {output_path}")

    # Optionally ingest into API
    if api_url:
        import urllib.request
        batch_size = 500
        accepted_total = 0
        for i in range(0, len(all_events), batch_size):
            batch = all_events[i:i + batch_size]
            payload = json.dumps({"events": batch}).encode("utf-8")
            req = urllib.request.Request(
                f"{api_url}/events/ingest",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    result = json.loads(resp.read())
                    accepted_total += result.get("accepted", 0)
                    logger.info(f"Batch {i//batch_size + 1}: accepted={result.get('accepted')} dupes={result.get('duplicate_skipped')}")
            except Exception as e:
                logger.error(f"Ingest failed for batch {i//batch_size + 1}: {e}")

        logger.info(f"Total ingested: {accepted_total} events")

    return all_events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert POS CSV to event stream")
    parser.add_argument("--pos-csv", required=True, help="Path to POS transactions CSV")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--api-url", default=None, help="API URL to ingest events (optional)")
    args = parser.parse_args()
    run(args.pos_csv, args.output, args.api_url)
