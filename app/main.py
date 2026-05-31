"""
Store Intelligence API — FastAPI entrypoint.

Endpoints:
  POST /events/ingest              — Batch event ingest (idempotent)
  GET  /stores/{id}/metrics        — Real-time store metrics
  GET  /stores/{id}/funnel         — Conversion funnel
  GET  /stores/{id}/heatmap        — Zone heatmap
  GET  /stores/{id}/anomalies      — Active anomalies
  GET  /health                     — Service health

Production features:
  - Structured JSON logging with trace_id per request
  - Request latency logging
  - Graceful degradation: DB unavailable → 503
  - CORS enabled for dashboard integration
"""

import uuid
import time
import logging
import json
import sys
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from pydantic import ValidationError

from .database import get_db, create_tables, check_db_health
from .models import IngestRequest, IngestResponse
from .ingestion import ingest_events
from .metrics import get_store_metrics
from .funnel import get_store_funnel
from .heatmap import get_store_heatmap
from .anomalies import get_store_anomalies
from .health import get_health


# ── Structured JSON Logging ────────────────────────────────────────────────

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # Attach extra fields (trace_id, store_id, etc.)
        for key in ("trace_id", "store_id", "endpoint", "latency_ms", "event_count", "status_code"):
            if hasattr(record, key):
                log_obj[key] = getattr(record, key)
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)


def setup_logging():
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root.handlers = [handler]

    # Silence noisy libraries
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


setup_logging()
logger = logging.getLogger(__name__)


# ── App Lifecycle ──────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Store Intelligence API")
    create_tables()
    logger.info("Database ready")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Store Intelligence API",
    description="Real-time retail analytics from CCTV event streams",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Logging Middleware ─────────────────────────────────────────────

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    trace_id = str(uuid.uuid4())[:8]
    request.state.trace_id = trace_id
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.error(
            "Unhandled exception",
            extra={
                "trace_id": trace_id,
                "endpoint": str(request.url.path),
                "latency_ms": latency_ms,
                "status_code": 500,
            },
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "trace_id": trace_id},
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    store_id = request.path_params.get("store_id", "")

    logger.info(
        f"{request.method} {request.url.path} → {response.status_code}",
        extra={
            "trace_id": trace_id,
            "store_id": store_id,
            "endpoint": request.url.path,
            "latency_ms": latency_ms,
            "status_code": response.status_code,
        },
    )
    response.headers["X-Trace-Id"] = trace_id
    return response


# ── DB Error Handler ───────────────────────────────────────────────────────

def db_unavailable_response(trace_id: str = "") -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "error": "Service temporarily unavailable",
            "detail": "Database is unreachable. Please retry in a moment.",
            "trace_id": trace_id,
        },
    )


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.post("/events/ingest", response_model=IngestResponse, status_code=200)
async def ingest(request: Request, payload: IngestRequest, db: Session = Depends(get_db)):
    """
    Batch event ingest. Idempotent by event_id.
    Accepts up to 500 events per call. Partial success on malformed events.
    """
    if not check_db_health():
        return db_unavailable_response(getattr(request.state, "trace_id", ""))

    try:
        result = ingest_events(payload.events, db)
        logger.info(
            "Ingest complete",
            extra={
                "trace_id": getattr(request.state, "trace_id", ""),
                "event_count": result.accepted + result.duplicate_skipped,
                "endpoint": "/events/ingest",
            },
        )
        return result
    except Exception as e:
        logger.error(f"Ingest failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": str(e)})


@app.get("/stores/{store_id}/metrics")
async def metrics(store_id: str, request: Request, db: Session = Depends(get_db)):
    """Today's real-time store metrics. Excludes staff. Handles zero-purchase stores."""
    if not check_db_health():
        return db_unavailable_response(getattr(request.state, "trace_id", ""))
    try:
        return get_store_metrics(store_id, db)
    except Exception as e:
        logger.error(f"Metrics error for {store_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": str(e)})


@app.get("/stores/{store_id}/funnel")
async def funnel(store_id: str, request: Request, db: Session = Depends(get_db)):
    """Conversion funnel. Session-level deduplication — re-entries not double-counted."""
    if not check_db_health():
        return db_unavailable_response(getattr(request.state, "trace_id", ""))
    try:
        return get_store_funnel(store_id, db)
    except Exception as e:
        logger.error(f"Funnel error for {store_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": str(e)})


@app.get("/stores/{store_id}/heatmap")
async def heatmap(store_id: str, request: Request, db: Session = Depends(get_db)):
    """Zone visit frequency + avg dwell, normalised 0–100."""
    if not check_db_health():
        return db_unavailable_response(getattr(request.state, "trace_id", ""))
    try:
        return get_store_heatmap(store_id, db)
    except Exception as e:
        logger.error(f"Heatmap error for {store_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": str(e)})


@app.get("/stores/{store_id}/anomalies")
async def anomalies(store_id: str, request: Request, db: Session = Depends(get_db)):
    """Active anomalies: queue spike, conversion drop, dead zone, stale feed."""
    if not check_db_health():
        return db_unavailable_response(getattr(request.state, "trace_id", ""))
    try:
        return get_store_anomalies(store_id, db)
    except Exception as e:
        logger.error(f"Anomalies error for {store_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": str(e)})


@app.get("/health")
async def health(request: Request, db: Session = Depends(get_db)):
    """Service health. Per-store last-event lag. STALE_FEED if > 10 min."""
    try:
        return get_health(db)
    except Exception as e:
        logger.error(f"Health check failed: {e}", exc_info=True)
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "error": str(e),
                "db_connected": check_db_health(),
            },
        )


@app.get("/")
async def root():
    return {
        "service": "Store Intelligence API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
