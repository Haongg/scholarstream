"""FastAPI application exposing /predict, /certificates, and /health."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from api.predictor import VIGILPredictor
from api.schemas import (
    CertificatesResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)


def create_app(
    predictor: VIGILPredictor | None = None,
    bundle_dir: str | Path | None = None,
) -> FastAPI:
    """Create a FastAPI app configured with a VIGILPredictor or bundle path."""
    app = FastAPI(title="ScholarStream VIGIL API", version="0.1.0")

    resolved_bundle = bundle_dir or os.getenv("VIGIL_BUNDLE_DIR")
    if predictor is None and resolved_bundle and Path(resolved_bundle).exists():
        predictor = VIGILPredictor.from_bundle(resolved_bundle)
    app.state.predictor = predictor

    def _require_predictor() -> VIGILPredictor:
        pred: VIGILPredictor | None = app.state.predictor
        if pred is None:
            raise HTTPException(status_code=503, detail="VIGIL predictor bundle not loaded")
        return pred

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pred: VIGILPredictor | None = app.state.predictor
        if pred is None:
            return HealthResponse(status="degraded", encoder_loaded=False)
        return HealthResponse(
            status="ok",
            encoder_loaded=True,
            encoder_version=pred.encoder.encoder_version,
            phase_id=pred.phase_id,
            active_certificates=len(pred.serving_pairs),
        )

    @app.get("/certificates", response_model=CertificatesResponse)
    def certificates() -> CertificatesResponse:
        pred = _require_predictor()
        served_count = len(pred.serving_pairs)
        total_active = len(pred.active_topics)
        abstained_count = max(0, total_active - served_count)
        served_ratio = served_count / max(total_active, 1)
        return CertificatesResponse(
            phase_id=pred.phase_id,
            encoder_version=pred.encoder.encoder_version,
            served_count=served_count,
            abstained_count=abstained_count,
            served_ratio=round(served_ratio, 4),
            certificates=pred.list_certificates(),
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        pred = _require_predictor()
        return pred.predict(title=payload.title, abstract=payload.abstract)

    return app


app = create_app()
