"""
Database layer — SQLite (dev) / PostgreSQL (prod) via SQLAlchemy.

Schema design rationale (see CHOICES.md):
- events table: append-only log, indexed on (store_id, timestamp, visitor_id)
- visitor_sessions view: materialised lazily to avoid scan costs
- SQLite used by default; set DATABASE_URL=postgresql://... to switch

Key indices:
- (store_id, timestamp): powers all time-windowed metric queries
- (visitor_id, store_id): powers session + funnel queries
- (event_id): unique constraint for idempotent ingest
"""

import os
import logging
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import (
    create_engine, Column, String, Integer, Float, Boolean,
    Text, DateTime, Index, UniqueConstraint, event as sa_event,
    inspect as sa_inspect
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./store_intelligence.db")

# SQLite-specific: enable WAL mode and foreign keys
connect_args = {}
engine_kwargs = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}
    engine_kwargs["connect_args"] = connect_args

engine = create_engine(
    DATABASE_URL,
    **engine_kwargs,
    pool_pre_ping=True,
    echo=False,
)

# WAL mode for SQLite (better concurrent read performance)
if DATABASE_URL.startswith("sqlite"):
    @sa_event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_conn, connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA cache_size=10000")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class EventRecord(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(36), nullable=False)
    store_id = Column(String(64), nullable=False)
    camera_id = Column(String(64), nullable=False)
    visitor_id = Column(String(64), nullable=False)
    event_type = Column(String(32), nullable=False)
    timestamp = Column(String(32), nullable=False)
    timestamp_dt = Column(DateTime, nullable=True)   # parsed for range queries
    zone_id = Column(String(64), nullable=True)
    dwell_ms = Column(Integer, default=0)
    is_staff = Column(Boolean, default=False)
    confidence = Column(Float, default=1.0)
    queue_depth = Column(Integer, nullable=True)
    sku_zone = Column(String(64), nullable=True)
    session_seq = Column(Integer, default=0)
    ingested_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("event_id", name="uq_event_id"),
        Index("ix_store_timestamp", "store_id", "timestamp_dt"),
        Index("ix_visitor_store", "visitor_id", "store_id"),
        Index("ix_store_event_type", "store_id", "event_type"),
        Index("ix_timestamp_dt", "timestamp_dt"),
    )


def create_tables():
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created/verified")


def get_db():
    """FastAPI dependency: yields a DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_context():
    """Context manager for use outside FastAPI."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_db_health() -> bool:
    """Returns True if DB is reachable."""
    try:
        with engine.connect() as conn:
            conn.execute(__import__("sqlalchemy").text("SELECT 1"))
        return True
    except Exception as e:
        logger.error(f"DB health check failed: {e}")
        return False
