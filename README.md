# Store Intelligence — Brigade Road Bangalore (ST1008)

CCTV + POS Data → Detection → Events → API → Dashboard

Real-time store analytics pipeline built for the Purplle/UpGrad Store Intelligence Challenge.
Based on actual store data: **Brigade_Bangalore (ST1008)**, April 10, 2026.

---

## Quick Start (5 commands)

```bash
# 1. Clone
git clone <your-repo-url> store-intelligence && cd store-intelligence

# 2. Place data files
mkdir -p data/clips data/events
# Copy provided files:
#   data/Brigade_Bangalore_10_April_26.csv   ← POS transactions (provided)
#   data/Brigade_Road_Store_layout.xlsx      ← Store floor plan (provided)
#   data/clips/*.mp4                         ← CCTV clips (if available)

# 3. Start the API + Dashboard
docker compose up -d

# 4. Run the pipeline (POS integration + CCTV if clips available)
cd pipeline && pip install -r requirements.txt
bash run.sh ../data ../data/events

# 5. Verify
curl http://localhost:8000/stores/ST1008/metrics | python3 -m json.tool
```

**Dashboard:** http://localhost:8080 — live web UI, auto-refreshes every 5s

---

## Store Context

| Field | Value |
|-------|-------|
| Store ID | `ST1008` |
| Store Name | Brigade_Bangalore |
| City | Bangalore |
| Date of data | April 10, 2026 |
| POS transactions | 24 |
| Unique customers | 21 |
| Total GMV | ₹44,920 |
| Total NMV | ₹34,832 |
| Operating hours | ~10:00 – 22:00 |
| Active salespersons | 5 (kasthuri v, Zufishan Khazra, Shashikala, Priya v, Naziya Begum) |

**Zones (from Brigade Road floor plan):**

North wall: EB Korean, The Face Shop, Good Vibes, DermDoc, Minimalist, Aqualogica, Lakme Skin, Accessories  
Centre: Fragrance, Nail Unit, F.O.H (open floor), Makeup Unit  
South wall: Maybelline, Faces Canada, Lakme Makeup, Colorbar+Sugar, Swiss Beauty, Renee/NY Bae, Alps Goodness, Streax  
Billing: Cash Counter, Billing Queue, PMU

---

## Architecture

```
Brigade_Bangalore_10_April_26.csv (POS)
     ↓ pipeline/pos_integrator.py
data/clips/*.mp4 (CCTV, if available)
     ↓ pipeline/detect.py + tracker.py
data/events/all_events.jsonl
     ↓ POST /events/ingest (batches of 500)
SQLite: store_intelligence.db (Docker volume)
     ↓ REST API (FastAPI)
http://localhost:8000
     ↓ polling every 5s
http://localhost:8080  ← Live Dashboard
```

### POS Integration (key differentiator)

The `pos_integrator.py` script converts raw POS transaction data into a
realistic customer journey event stream. For each of the 24 invoices it:

1. Maps the purchased brand to the correct store zone (e.g. Faces Canada → `FACES_CANADA`)
2. Back-calculates entry time (8–15 min before purchase)
3. Synthesises a plausible browse path: FOH → brand zone → billing queue
4. Generates all required events: ENTRY, ZONE_ENTER, ZONE_DWELL, ZONE_EXIT, BILLING_QUEUE_JOIN, EXIT
5. Estimates queue depth from concurrent billing events

This gives grounded analytics even without video footage — unique visitors = 21,
conversion rate is computed from actual purchase data.

---

## API Endpoints

```
POST /events/ingest                    Batch ingest (≤500 events, idempotent by event_id)
GET  /stores/ST1008/metrics            Unique visitors, conversion rate, queue depth
GET  /stores/ST1008/funnel             Entry → Zone → Billing → Purchase funnel
GET  /stores/ST1008/heatmap            Zone visit frequency (normalised 0–100)
GET  /stores/ST1008/anomalies          Queue spikes, conversion drops, dead zones, stale feed
GET  /health                           Service status, per-store feed lag
GET  /docs                             Swagger UI (auto-generated)
```

### Example calls

```bash
# Metrics for Brigade Bangalore
curl http://localhost:8000/stores/ST1008/metrics

# Conversion funnel
curl http://localhost:8000/stores/ST1008/funnel

# Zone heatmap (which areas had most traffic)
curl http://localhost:8000/stores/ST1008/heatmap

# Active anomalies
curl http://localhost:8000/stores/ST1008/anomalies

# Health check
curl http://localhost:8000/health

# Manual event ingest (for testing)
curl -X POST http://localhost:8000/events/ingest \
  -H "Content-Type: application/json" \
  -d '{"events": [{"event_id": "test-001", "store_id": "ST1008",
       "camera_id": "CAM_ENTRY_MAIN", "visitor_id": "VIS_test001",
       "event_type": "ENTRY", "timestamp": "2026-04-10T14:00:00Z",
       "zone_id": null, "dwell_ms": 0, "is_staff": false, "confidence": 0.9,
       "metadata": {"queue_depth": null, "sku_zone": null, "session_seq": 1}}]}'
```

---

## Running Tests

```bash
pip install -r app/requirements.txt
pytest tests/ -v --cov=app --cov-report=term-missing --cov-fail-under=70
```

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `sqlite:////data/store_intelligence.db` | DB connection |
| `API_URL` | `http://localhost:8000` | Used by pipeline for ingest |
| `WATCH_STORES` | `ST1008` | Dashboard: comma-separated store IDs |
| `MODEL_PATH` | `yolov8n.pt` | YOLO weights (auto-downloads) |

PostgreSQL switch: `DATABASE_URL=postgresql://user:pass@host/db docker compose up`

---

## Project Structure

```
store-intelligence/
├── pipeline/
│   ├── detect.py           YOLO + ByteTrack detection from CCTV clips
│   ├── tracker.py          Multi-object tracker with Re-ID
│   ├── emit.py             Event schema builder + JSONL emitter
│   ├── staff_classifier.py HSV-based staff uniform detection
│   ├── pos_integrator.py   POS CSV → realistic event stream (Brigade data)
│   └── run.sh              One command: data → events → ingest
├── app/
│   ├── main.py             FastAPI app with request logging middleware
│   ├── models.py           Pydantic schemas for events + responses
│   ├── database.py         SQLAlchemy (SQLite default, PostgreSQL via env)
│   ├── ingestion.py        Idempotent batch ingest with LRU dedup cache
│   ├── metrics.py          Real-time store metrics
│   ├── funnel.py           Session-level conversion funnel
│   ├── heatmap.py          Zone heatmap (normalised 0–100)
│   ├── anomalies.py        Anomaly detection (4 types)
│   └── health.py           Service health + per-store feed lag
├── tests/
│   ├── test_pipeline.py    Schema, dedup, tripwire, group entry, re-entry
│   ├── test_metrics.py     Metrics, funnel, heatmap, health endpoints
│   └── test_anomalies.py   Queue spike, dead zone, stale feed
├── dashboard/
│   └── live_dashboard.py   Terminal (rich) + web dashboard (:8080)
├── docs/
│   ├── DESIGN.md           Architecture + AI-assisted decisions
│   └── CHOICES.md          Model/schema/DB trade-off analysis
├── data/
│   ├── store_layout.json   Brigade Bangalore zones + camera config
│   └── events/             Generated JSONL event files
├── docker-compose.yml
├── Dockerfile
├── Dockerfile.dashboard
└── README.md
```

---

## North Star Metric

**Store Conversion Rate = Unique customers who purchased ÷ Total unique visitors**

For Brigade Bangalore April 10: 24 invoices / ~30–40 estimated unique visitors (POS data anchor).
Every system component traces back to making this number accurate and explainable.
