"""Pydantic request and response schemas for the VIGIL serving API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Input payload containing paper title and optional abstract."""

    title: str = Field(..., min_length=1)
    abstract: str | None = None


class PredictedTopic(BaseModel):
    """Certified topic prediction with score, threshold, and certificate provenance."""

    topic_id: str
    score: float
    threshold: float
    fpr_limit: float
    certificate_id: str


class PredictResponse(BaseModel):
    """Prediction response separating certified predictions from abstained topics."""

    encoder_version: str
    phase_id: int
    predicted_topics: list[PredictedTopic]
    abstained_topics: list[str]
    metadata: dict[str, Any] = Field(default_factory=dict)


class CertificatesResponse(BaseModel):
    """Summary of active Serving certificates for the current phase."""

    phase_id: int
    encoder_version: str
    served_count: int
    abstained_count: int
    served_ratio: float
    certificates: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Health check response for encoder and certificate readiness."""

    status: str
    encoder_loaded: bool
    encoder_version: str | None = None
    phase_id: int | None = None
    active_certificates: int = 0
