"""Postgres prediction logging and abstention/shift monitoring for VIGIL serving."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg

from ingestion.watermark import connect

log = logging.getLogger("monitoring")

DDL = """
CREATE TABLE IF NOT EXISTS ml_prediction_logs (
    prediction_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    phase_id INT NOT NULL,
    encoder_version TEXT NOT NULL,
    has_abstract BOOLEAN NOT NULL,
    predicted_topic_ids TEXT[] NOT NULL,
    abstained_topic_ids TEXT[] NOT NULL,
    served_ratio DOUBLE PRECISION NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL
)
"""


@dataclass(frozen=True)
class PredictionLogEntry:
    """Single /predict event recorded for abstention and drift monitoring."""

    phase_id: int
    encoder_version: str
    has_abstract: bool
    predicted_topic_ids: tuple[str, ...]
    abstained_topic_ids: tuple[str, ...]
    served_ratio: float
    latency_ms: float
    prediction_id: str = ""


def ensure_table(conn: psycopg.Connection) -> None:
    """Create ml_prediction_logs if it does not yet exist."""
    conn.execute(DDL)


def record_prediction(entry: PredictionLogEntry, conn: psycopg.Connection | None = None) -> None:
    """Best-effort insert of one prediction log row into Postgres."""
    pred_id = entry.prediction_id or f"pred_{uuid.uuid4().hex[:12]}"
    try:
        own_conn = conn is None
        db = conn or connect()
        try:
            ensure_table(db)
            db.execute(
                """
                INSERT INTO ml_prediction_logs (
                    prediction_id, phase_id, encoder_version, has_abstract,
                    predicted_topic_ids, abstained_topic_ids, served_ratio, latency_ms
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (prediction_id) DO NOTHING
                """,
                (
                    pred_id,
                    entry.phase_id,
                    entry.encoder_version,
                    entry.has_abstract,
                    list(entry.predicted_topic_ids),
                    list(entry.abstained_topic_ids),
                    entry.served_ratio,
                    entry.latency_ms,
                ),
            )
            if own_conn:
                db.commit()
        finally:
            if own_conn:
                db.close()
    except Exception as exc:  # noqa: BLE001 -- monitoring must never break /predict
        log.warning("Failed to record prediction log: %s: %s", type(exc).__name__, exc)


def check_abstention_alert(
    served_ratios: Sequence[float],
    min_served_ratio: float = 0.70,
) -> bool:
    """Return True if mean served_ratio drops below min_served_ratio."""
    if not served_ratios:
        return False
    mean_ratio = sum(served_ratios) / len(served_ratios)
    return mean_ratio < min_served_ratio
