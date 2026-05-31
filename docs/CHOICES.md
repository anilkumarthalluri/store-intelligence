# CHOICES.md — Three Key Engineering Decisions

---

## Decision 1 — Detection: OpenCV MOG2 vs YOLOv8 vs HOG

### Options Considered

| Approach | Pros | Cons |
|----------|------|------|
| YOLOv8n | State-of-the-art person detection, handles occlusion | Requires model download (~6MB) — unavailable in air-gapped environments |
| OpenCV HOG | Built-in, no download, SVM-based pedestrian detector | Trained on upright frontal pedestrians; poor recall on top-down retail cameras (~20%) |
| **MOG2 background subtraction** | Built-in, camera-angle agnostic, works on all 5 camera views | Not person-specific (detects any foreground motion); needs blob area tuning |
| MediaPipe Pose | Good for full-body estimation | Requires .task model download; same angle limitations as HOG |

### What AI Suggested

Claude recommended YOLOv8n as the baseline (good choice in principle — best accuracy).
When network was unavailable, it suggested HOG as the fallback.

### What I Chose and Why

**MOG2 + blob tracking.** I tested HOG on CAM_2 (the most favourable camera — people
visible from roughly waist-up). At 960×540 resolution, HOG detected at most 3 people
per frame with significant misses. Root cause: Brigade Bangalore cameras are mounted
top-down at ~45° angle. HOG's SVM was trained on the INRIA pedestrian dataset (upright,
frontal, eye-level). At a 45° angle, a person's silhouette looks nothing like its
training distribution.

MOG2 test on the same frame: 5 blobs of person-appropriate size, all correct.

**Key numbers from actual footage:**
- CAM_3 (entry door): 6 entries, 3 exits detected in 2.5-min clip
- CAM_1/CAM_2 (floor): 94 zone events across 7 brand zones (all confirmed zones real)
- CAM_4 (stockroom): 8 staff correctly classified
- CAM_5 (billing): 12 queue depth events

Validation: POS data shows 3 transactions in the same 20:10–20:22 window.
6 entries → 3 purchases = 50% conversion, consistent with a busy evening period.

---

## Decision 2 — Event Schema: Flat vs Nested vs Typed Hierarchy

### Options Considered

**Option A: Flat schema** — all fields at top level.
```json
{"event_id":"...","store_id":"...","queue_depth":3,"sku_zone":"FACES_CANADA"}
```
Simple. But future fields require DB migration. Optional fields pollute every event.

**Option B: Nested metadata (chosen)**
```json
{"event_id":"...","store_id":"...","metadata":{"queue_depth":3,"sku_zone":"FACES_CANADA"}}
```
Core fields flat; extensible payload in `metadata`. No migration for new optional fields.

**Option C: Typed event hierarchy (discriminated union)**
```python
class BillingQueueEvent(StoreEvent):
    queue_depth: int  # required for this type
```
Strong typing, best validation. But breaks homogeneity — a JSONL file with mixed
types is harder to bulk-ingest and query.

### What AI Suggested

Claude suggested Option C (discriminated union), arguing `queue_depth: null` on
non-billing events is a schema smell and that Pydantic handles this cleanly.

### What I Chose and Why

**Option B**, with a targeted compromise: `zone_id` is required for zone events,
enforced via `model_validator` in Pydantic. This catches the most critical constraint
(zone events need a zone) without requiring full discriminated unions.

The `session_seq` field in metadata solves event ordering within a sub-second window
without relying solely on timestamps (multiple events from the same camera can share
a timestamp at 30fps). This was an addition not in the AI's original design.

---

## Decision 3 — Storage and Metric Computation

### Options Considered

| Option | Read latency | Write complexity | Setup complexity |
|--------|-------------|-----------------|-----------------|
| SQLite + live queries | O(events) — acceptable at challenge scale | Simple | Zero — docker volume |
| SQLite + metrics cache table | O(1) reads | Ingest hook needed | Low |
| PostgreSQL + materialised views | O(1) reads | Complex refresh logic | Requires PG service |
| Redis for live counters + SQLite for persistence | O(1) reads | Two write paths | Two extra services |

### What AI Suggested

Claude recommended PostgreSQL with a materialised `store_metrics` table updated on
every ingest batch. Rationale: "production-aware API" implies production-scale storage.

### What I Chose and Why

**SQLite with WAL mode, live queries, PostgreSQL-ready abstraction.**

Three reasons AI underweighted:

1. **The acceptance gate requires `docker compose up` with no manual steps.**
   Adding PostgreSQL adds a 30-second container startup delay and requires
   `pg_isready` health checks before the API starts accepting requests.
   SQLite starts in milliseconds.

2. **"Production-aware" means good engineering practice, not a specific DB engine.**
   The production signals in this submission are: structured JSON logging with
   trace_id, idempotent ingest with two-layer deduplication, 503 graceful degradation
   on DB unavailable, per-store STALE_FEED health monitoring, and >70% test coverage.
   None of these require PostgreSQL.

3. **The challenge dataset has one store with ~200 events.** Live queries at this scale
   return in <5ms. The first actual bottleneck would be at ~10 stores × 10,000 events/day
   — at which point I'd add an ingest-time metrics cache (one additional table, one
   `UPDATE` per ingest batch). I documented this migration path in DESIGN.md rather than
   prematurely optimising for a scale the challenge doesn't exercise.

**PostgreSQL upgrade is a genuine one-liner:**
```bash
DATABASE_URL=postgresql://postgres:password@localhost:5432/storedb docker compose up
```
SQLAlchemy ORM throughout means zero code changes.
