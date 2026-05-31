"""
Pydantic models for the Store Intelligence API.

Defines the event schema, request/response bodies, and validation logic.
"""

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, List, Literal
from datetime import datetime
import uuid


# ── Event Schema ──────────────────────────────────────────────────────────────

EventType = Literal[
    "ENTRY",
    "EXIT",
    "ZONE_ENTER",
    "ZONE_EXIT",
    "ZONE_DWELL",
    "BILLING_QUEUE_JOIN",
    "BILLING_QUEUE_ABANDON",
    "REENTRY",
]

SeverityType = Literal["INFO", "WARN", "CRITICAL"]


class EventMetadata(BaseModel):
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: int = 0


class StoreEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: EventType
    timestamp: str  # ISO-8601 UTC
    zone_id: Optional[str] = None
    dwell_ms: int = Field(default=0, ge=0)
    is_staff: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @field_validator("event_id")
    @classmethod
    def validate_event_id(cls, v):
        # Accept both full UUID and short IDs
        return str(v)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v):
        # Parse to validate, return as-is
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"Invalid timestamp format: {v}")
        return v

    @model_validator(mode="after")
    def validate_zone_events(self):
        zone_required = {"ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL", "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON"}
        if self.event_type in zone_required and self.zone_id is None:
            raise ValueError(f"zone_id is required for event_type={self.event_type}")
        return self


# ── Ingest Request / Response ─────────────────────────────────────────────────

class IngestRequest(BaseModel):
    events: List[StoreEvent] = Field(..., max_length=500)


class IngestResponse(BaseModel):
    accepted: int
    rejected: int
    duplicate_skipped: int
    errors: List[dict] = []


# ── Metrics Response ──────────────────────────────────────────────────────────

class ZoneDwellMetric(BaseModel):
    zone_id: str
    avg_dwell_seconds: float
    visit_count: int


class MetricsResponse(BaseModel):
    store_id: str
    window: str  # e.g. "today"
    unique_visitors: int
    conversion_rate: float  # 0.0–1.0
    avg_dwell_per_zone: List[ZoneDwellMetric]
    queue_depth: int
    abandonment_rate: float  # 0.0–1.0
    computed_at: str


# ── Funnel Response ───────────────────────────────────────────────────────────

class FunnelStage(BaseModel):
    stage: str
    count: int
    drop_off_pct: float


class FunnelResponse(BaseModel):
    store_id: str
    stages: List[FunnelStage]
    computed_at: str


# ── Heatmap Response ──────────────────────────────────────────────────────────

class ZoneHeatmapEntry(BaseModel):
    zone_id: str
    visit_frequency: float  # 0–100 normalised
    avg_dwell_seconds: float
    data_confidence: bool  # False if < 20 sessions in window


class HeatmapResponse(BaseModel):
    store_id: str
    zones: List[ZoneHeatmapEntry]
    computed_at: str


# ── Anomaly Response ──────────────────────────────────────────────────────────

class Anomaly(BaseModel):
    anomaly_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    anomaly_type: str
    severity: SeverityType
    description: str
    suggested_action: str
    detected_at: str
    zone_id: Optional[str] = None
    metric_value: Optional[float] = None
    threshold: Optional[float] = None


class AnomalyResponse(BaseModel):
    store_id: str
    anomalies: List[Anomaly]
    computed_at: str


# ── Health Response ───────────────────────────────────────────────────────────

class StoreHealthStatus(BaseModel):
    store_id: str
    last_event_timestamp: Optional[str]
    lag_seconds: Optional[float]
    status: Literal["OK", "STALE_FEED", "NO_DATA"]
    event_count_last_hour: int


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unavailable"]
    stores: List[StoreHealthStatus]
    db_connected: bool
    uptime_seconds: float
    checked_at: str
