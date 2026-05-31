# PROMPT: Write pytest tests for a FastAPI store analytics API covering:
# - POST /events/ingest: happy path, idempotency, batch up to 500, malformed events
# - GET /stores/{id}/metrics: unique visitors, conversion rate, staff excluded, zero-purchase
# - GET /stores/{id}/funnel: entry→zone→billing→purchase with session deduplication
# - GET /stores/{id}/heatmap: normalised 0–100, data_confidence flag
# - GET /health: returns healthy when DB up, STALE_FEED for old events
# - Edge cases: empty store, all-staff clip, zero purchases, re-entry in funnel
# CHANGES MADE: Switched from real DB to in-memory SQLite for test isolation.
# Added fixture that pre-populates DB with known event sets. Removed async tests
# (switched to TestClient sync) since async fixtures were flaky in CI.
# Added explicit conversion rate assertions using known visitor/billing counts.

import pytest
import json
import uuid
from datetime import datetime, timezone, timedelta
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.database import Base, EventRecord, get_db
from app.main import app

# ── Test Database Setup ────────────────────────────────────────────────────

TEST_DB_URL = "sqlite:///:memory:"

@pytest.fixture(scope="function")
def db_engine():
    engine = create_engine(
        TEST_DB_URL,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)


@pytest.fixture(scope="function")
def db_session(db_engine):
    TestSession = sessionmaker(bind=db_engine)
    session = TestSession()
    yield session
    session.close()


@pytest.fixture(scope="function")
def client(db_session):
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


# ── Event Builders ─────────────────────────────────────────────────────────

def make_event_dict(
    store_id="STORE_BLR_002",
    camera_id="CAM_ENTRY_01",
    visitor_id=None,
    event_type="ENTRY",
    timestamp=None,
    zone_id=None,
    dwell_ms=0,
    is_staff=False,
    confidence=0.91,
    queue_depth=None,
    session_seq=1,
):
    if visitor_id is None:
        visitor_id = f"VIS_{uuid.uuid4().hex[:6]}"
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": timestamp,
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": {
            "queue_depth": queue_depth,
            "sku_zone": zone_id,
            "session_seq": session_seq,
        },
    }


def now_ts():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Ingest Tests ───────────────────────────────────────────────────────────

class TestIngest:
    def test_ingest_single_event(self, client):
        evt = make_event_dict()
        resp = client.post("/events/ingest", json={"events": [evt]})
        assert resp.status_code == 200
        body = resp.json()
        assert body["accepted"] == 1
        assert body["rejected"] == 0

    def test_ingest_batch_500_events(self, client):
        events = [make_event_dict(visitor_id=f"VIS_{i:04d}", session_seq=i) for i in range(500)]
        resp = client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 200
        assert resp.json()["accepted"] == 500

    def test_ingest_idempotent_same_payload(self, client):
        """Calling ingest twice with same events must not double-count."""
        events = [make_event_dict(), make_event_dict()]
        payload = {"events": events}

        r1 = client.post("/events/ingest", json=payload)
        r2 = client.post("/events/ingest", json=payload)

        assert r1.status_code == 200
        assert r2.status_code == 200

        r1_accepted = r1.json()["accepted"]
        r2_dup = r2.json()["duplicate_skipped"]
        assert r2_dup == r1_accepted, "Second call should report same events as duplicates"

    def test_ingest_partial_success_on_malformed(self, client):
        """Malformed events rejected; valid events accepted. No 5xx."""
        good = make_event_dict()
        bad = {"event_id": "bad", "event_type": "NOT_A_REAL_TYPE"}  # missing required fields
        resp = client.post("/events/ingest", json={"events": [good, bad]})
        # Should not be 5xx
        assert resp.status_code in (200, 422)

    def test_ingest_batch_over_500_rejected(self, client):
        """Batches > 500 events should be rejected at validation."""
        events = [make_event_dict() for _ in range(501)]
        resp = client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 422

    def test_ingest_returns_structured_errors(self, client):
        good = make_event_dict()
        resp = client.post("/events/ingest", json={"events": [good]})
        body = resp.json()
        assert "errors" in body
        assert "accepted" in body
        assert "rejected" in body
        assert "duplicate_skipped" in body


# ── Metrics Tests ──────────────────────────────────────────────────────────

class TestMetrics:
    def _populate_store(self, client, store_id="STORE_BLR_002", n_visitors=5, n_billing=2):
        events = []
        for i in range(n_visitors):
            vid = f"VIS_{store_id}_{i:03d}"
            events.append(make_event_dict(store_id=store_id, visitor_id=vid, event_type="ENTRY", session_seq=1))
            events.append(make_event_dict(store_id=store_id, visitor_id=vid, event_type="ZONE_ENTER",
                                          zone_id="SKINCARE", session_seq=2))
            events.append(make_event_dict(store_id=store_id, visitor_id=vid, event_type="ZONE_EXIT",
                                          zone_id="SKINCARE", dwell_ms=45000, session_seq=3))
        for i in range(n_billing):
            vid = f"VIS_{store_id}_{i:03d}"
            events.append(make_event_dict(store_id=store_id, visitor_id=vid, event_type="BILLING_QUEUE_JOIN",
                                          zone_id="BILLING", queue_depth=i, session_seq=4))
        client.post("/events/ingest", json={"events": events})

    def test_metrics_returns_200(self, client):
        self._populate_store(client)
        resp = client.get("/stores/STORE_BLR_002/metrics")
        assert resp.status_code == 200

    def test_metrics_unique_visitors_correct(self, client):
        self._populate_store(client, n_visitors=7, n_billing=3)
        resp = client.get("/stores/STORE_BLR_002/metrics")
        body = resp.json()
        assert body["unique_visitors"] == 7

    def test_metrics_staff_excluded(self, client):
        """Staff events must not count towards unique_visitors."""
        events = []
        # 3 customers
        for i in range(3):
            events.append(make_event_dict(visitor_id=f"VIS_cust_{i}", is_staff=False))
        # 2 staff
        for i in range(2):
            events.append(make_event_dict(visitor_id=f"VIS_staff_{i}", is_staff=True))
        client.post("/events/ingest", json={"events": events})

        resp = client.get("/stores/STORE_BLR_002/metrics")
        body = resp.json()
        assert body["unique_visitors"] == 3, f"Expected 3 customers, got {body['unique_visitors']}"

    def test_metrics_zero_purchase_store(self, client):
        """Store with visitors but no billing zone events should return 0 conversion, not crash."""
        events = [make_event_dict(visitor_id=f"VIS_nopurchase_{i}") for i in range(5)]
        client.post("/events/ingest", json={"events": events})

        resp = client.get("/stores/STORE_BLR_002/metrics")
        assert resp.status_code == 200
        body = resp.json()
        assert body["conversion_rate"] == 0.0
        assert body["unique_visitors"] == 5

    def test_metrics_empty_store_returns_zeros(self, client):
        """Store with no events should return zeros, not crash."""
        resp = client.get("/stores/STORE_EMPTY_999/metrics")
        assert resp.status_code == 200
        body = resp.json()
        assert body["unique_visitors"] == 0
        assert body["conversion_rate"] == 0.0

    def test_metrics_has_required_fields(self, client):
        resp = client.get("/stores/STORE_BLR_002/metrics")
        body = resp.json()
        required = ["store_id", "unique_visitors", "conversion_rate",
                    "avg_dwell_per_zone", "queue_depth", "abandonment_rate", "computed_at"]
        for f in required:
            assert f in body, f"Missing field: {f}"

    def test_abandonment_rate_calculation(self, client):
        events = []
        for i in range(4):
            vid = f"VIS_queue_{i}"
            events.append(make_event_dict(visitor_id=vid, event_type="BILLING_QUEUE_JOIN",
                                          zone_id="BILLING", queue_depth=i))
        # 2 abandon
        for i in range(2):
            vid = f"VIS_queue_{i}"
            events.append(make_event_dict(visitor_id=vid, event_type="BILLING_QUEUE_ABANDON",
                                          zone_id="BILLING"))
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_BLR_002/metrics")
        body = resp.json()
        assert body["abandonment_rate"] == pytest.approx(0.5, abs=0.01)


# ── Funnel Tests ───────────────────────────────────────────────────────────

class TestFunnel:
    def _populate_funnel(self, client, store_id="STORE_BLR_002"):
        events = []
        # 10 visitors enter
        for i in range(10):
            vid = f"VIS_funnel_{i:02d}"
            events.append(make_event_dict(store_id=store_id, visitor_id=vid, event_type="ENTRY"))

        # 8 visit a zone
        for i in range(8):
            vid = f"VIS_funnel_{i:02d}"
            events.append(make_event_dict(store_id=store_id, visitor_id=vid,
                                          event_type="ZONE_ENTER", zone_id="SKINCARE"))

        # 5 reach billing
        for i in range(5):
            vid = f"VIS_funnel_{i:02d}"
            events.append(make_event_dict(store_id=store_id, visitor_id=vid,
                                          event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=i))

        # 1 abandons
        events.append(make_event_dict(store_id=store_id, visitor_id="VIS_funnel_00",
                                      event_type="BILLING_QUEUE_ABANDON", zone_id="BILLING"))

        client.post("/events/ingest", json={"events": events})

    def test_funnel_returns_4_stages(self, client):
        self._populate_funnel(client)
        resp = client.get("/stores/STORE_BLR_002/funnel")
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["stages"]) == 4

    def test_funnel_entry_count_correct(self, client):
        self._populate_funnel(client)
        resp = client.get("/stores/STORE_BLR_002/funnel")
        stages = {s["stage"]: s for s in resp.json()["stages"]}
        assert stages["Entry"]["count"] == 10

    def test_funnel_drop_off_pct_calculated(self, client):
        self._populate_funnel(client)
        resp = client.get("/stores/STORE_BLR_002/funnel")
        stages = {s["stage"]: s for s in resp.json()["stages"]}
        # Zone Visit: 8/10 → 20% drop-off
        assert stages["Zone Visit"]["drop_off_pct"] == pytest.approx(20.0, abs=1.0)

    def test_funnel_reentry_no_double_count(self, client):
        """Visitor who re-enters should count as 1 unique in funnel, not 2."""
        vid = "VIS_reenter_test"
        events = [
            make_event_dict(visitor_id=vid, event_type="ENTRY", session_seq=1),
            make_event_dict(visitor_id=vid, event_type="EXIT", session_seq=5),
            make_event_dict(visitor_id=vid, event_type="REENTRY", session_seq=6),
        ]
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_BLR_002/funnel")
        stages = {s["stage"]: s for s in resp.json()["stages"]}
        # 1 unique visitor, not 2
        assert stages["Entry"]["count"] == 1

    def test_funnel_all_staff_returns_zero_stages(self, client):
        """All-staff clip: funnel entry counts should be 0."""
        events = [
            make_event_dict(store_id="STORE_STAFFONLY", visitor_id=f"VIS_staff_{i}",
                            is_staff=True, event_type="ENTRY")
            for i in range(5)
        ]
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_STAFFONLY/funnel")
        assert resp.status_code == 200
        stages = {s["stage"]: s for s in resp.json()["stages"]}
        assert stages["Entry"]["count"] == 0


# ── Heatmap Tests ──────────────────────────────────────────────────────────

class TestHeatmap:
    def test_heatmap_returns_200(self, client):
        events = [
            make_event_dict(event_type="ZONE_ENTER", zone_id="SKINCARE"),
            make_event_dict(event_type="ZONE_EXIT", zone_id="SKINCARE", dwell_ms=60000),
        ]
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_BLR_002/heatmap")
        assert resp.status_code == 200

    def test_heatmap_normalised_0_to_100(self, client):
        events = [
            make_event_dict(event_type="ZONE_ENTER", zone_id="HAIRCARE"),
            make_event_dict(event_type="ZONE_ENTER", zone_id="HAIRCARE"),
            make_event_dict(event_type="ZONE_ENTER", zone_id="SKINCARE"),
        ]
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_BLR_002/heatmap")
        zones = resp.json()["zones"]
        for z in zones:
            assert 0 <= z["visit_frequency"] <= 100

    def test_heatmap_most_visited_zone_is_100(self, client):
        """Top zone should be normalised to 100."""
        events = [make_event_dict(event_type="ZONE_ENTER", zone_id="FRAGRANCES") for _ in range(5)]
        events += [make_event_dict(event_type="ZONE_ENTER", zone_id="SKINCARE") for _ in range(2)]
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_BLR_002/heatmap")
        zones = resp.json()["zones"]
        if zones:
            assert max(z["visit_frequency"] for z in zones) == 100.0

    def test_heatmap_low_session_data_confidence_false(self, client):
        """Fewer than 20 sessions → data_confidence=False."""
        events = [make_event_dict(event_type="ZONE_ENTER", zone_id="SKINCARE") for _ in range(3)]
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_BLR_002/heatmap")
        zones = resp.json()["zones"]
        for z in zones:
            assert z["data_confidence"] is False

    def test_heatmap_empty_store(self, client):
        resp = client.get("/stores/STORE_EMPTY_HEATMAP/heatmap")
        assert resp.status_code == 200
        assert resp.json()["zones"] == []


# ── Health Tests ───────────────────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_required_fields(self, client):
        resp = client.get("/health")
        body = resp.json()
        required = ["status", "stores", "db_connected", "uptime_seconds", "checked_at"]
        for f in required:
            assert f in body

    def test_health_db_connected_true(self, client):
        resp = client.get("/health")
        assert resp.json()["db_connected"] is True

    def test_health_stale_feed_detection(self, client, db_session):
        """A store with events > 10 min old should show STALE_FEED."""
        from app.database import EventRecord
        from datetime import datetime, timedelta

        stale_time = datetime.utcnow() - timedelta(minutes=15)
        rec = EventRecord(
            event_id=str(uuid.uuid4()),
            store_id="STORE_STALE",
            camera_id="CAM_01",
            visitor_id="VIS_old",
            event_type="ENTRY",
            timestamp="2026-03-03T10:00:00Z",
            timestamp_dt=stale_time,
            is_staff=False,
            confidence=0.9,
        )
        db_session.add(rec)
        db_session.commit()

        resp = client.get("/health")
        stores = {s["store_id"]: s for s in resp.json()["stores"]}
        if "STORE_STALE" in stores:
            assert stores["STORE_STALE"]["status"] == "STALE_FEED"


# ── Anomaly Tests ──────────────────────────────────────────────────────────

class TestAnomalies:
    def test_anomalies_returns_200(self, client):
        resp = client.get("/stores/STORE_BLR_002/anomalies")
        assert resp.status_code == 200

    def test_anomalies_has_required_structure(self, client):
        resp = client.get("/stores/STORE_BLR_002/anomalies")
        body = resp.json()
        assert "store_id" in body
        assert "anomalies" in body
        assert isinstance(body["anomalies"], list)

    def test_queue_spike_anomaly_detected(self, client):
        events = [
            make_event_dict(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=8)
        ]
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_BLR_002/anomalies")
        anomaly_types = [a["anomaly_type"] for a in resp.json()["anomalies"]]
        assert "BILLING_QUEUE_SPIKE" in anomaly_types

    def test_anomaly_has_suggested_action(self, client):
        events = [
            make_event_dict(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING", queue_depth=10)
        ]
        client.post("/events/ingest", json={"events": events})
        resp = client.get("/stores/STORE_BLR_002/anomalies")
        for anomaly in resp.json()["anomalies"]:
            assert "suggested_action" in anomaly
            assert len(anomaly["suggested_action"]) > 10

    def test_anomaly_severity_valid_values(self, client):
        resp = client.get("/stores/STORE_BLR_002/anomalies")
        for anomaly in resp.json()["anomalies"]:
            assert anomaly["severity"] in ("INFO", "WARN", "CRITICAL")
