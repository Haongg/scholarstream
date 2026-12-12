"""Unit tests for Step 6: FastAPI VIGIL serving, abstention, removed-topic masking, and monitoring."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from api.main import create_app
from api.predictor import VIGILPredictor
from ml.certification.pace import Certificate
from ml.embeddings.text_encoder import DeterministicMockEncoder
from ml.learners.base import LinearFrozenScorer
from ml.lifecycle.registry import CertificateRegistry
from monitoring.prediction_log import check_abstention_alert


def _make_cert(topic_id: str, phase_id: int, tau: float = 0.0) -> Certificate:
    return Certificate(
        certificate_id=f"cert_{topic_id}_p{phase_id}",
        topic_id=topic_id,
        phase_id=phase_id,
        slot_id="curr_k1",
        role="CANDIDATE",
        threshold_tau=tau,
        alpha=0.10,
        alpha_0=0.05,
        delta_spent=0.025,
        recall_lower_bound=0.80,
        queries_used=0,
    )


def test_predict_certificates_health_and_removed_topic_masking() -> None:
    enc = DeterministicMockEncoder(dim=16, encoder_version="mock16@v1")
    # Scorer has weights for T_PASS (fires), T_BELOW (does not fire), T_REMOVED (+inf!)
    weights = np.zeros((17, 3), dtype=np.float32)
    weights[-1, 0] = 5.0  # T_PASS bias = +5.0 > tau=1.0
    weights[-1, 1] = -5.0  # T_BELOW bias = -5.0 < tau=1.0
    weights[-1, 2] = math.inf  # T_REMOVED bias = +inf
    scorer = LinearFrozenScorer(
        weights=weights,
        topic_ids=("T_PASS", "T_BELOW", "T_REMOVED"),
        input_dim=16,
    )

    predictor = VIGILPredictor(
        encoder=enc,
        phase_id=2,
        active_topics=("T_PASS", "T_BELOW", "T_UNAUTH", "T_STALE", "T_REMOVED"),
        removed_topics=("T_REMOVED",),
        serving_pairs={
            "T_PASS": (_make_cert("T_PASS", phase_id=2, tau=1.0), scorer),
            "T_BELOW": (_make_cert("T_BELOW", phase_id=2, tau=1.0), scorer),
            # Stale phase 1 certificate must be treated as ABSTAIN in phase 2
            "T_STALE": (_make_cert("T_STALE", phase_id=1, tau=0.0), scorer),
            # Even if T_REMOVED has a serving pair with +inf score, it must be masked out
            "T_REMOVED": (_make_cert("T_REMOVED", phase_id=2, tau=0.0), scorer),
        },
    )

    client = TestClient(create_app(predictor=predictor))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["active_certificates"] == 2

    certs = client.get("/certificates")
    assert certs.status_code == 200
    assert certs.json()["served_count"] == 2
    assert certs.json()["abstained_count"] == 2

    resp = client.post(
        "/predict",
        json={"title": "Conformal Risk Control", "abstract": "Valid continual gating."},
    )
    assert resp.status_code == 200
    body = resp.json()

    predicted_ids = [p["topic_id"] for p in body["predicted_topics"]]
    assert predicted_ids == ["T_PASS"]
    assert body["predicted_topics"][0]["certificate_id"] == "cert_T_PASS_p2"

    # Uncertified & stale-phase topics fall into abstained_topics
    assert set(body["abstained_topics"]) == {"T_UNAUTH", "T_STALE"}

    # Removed topic NEVER appears in predicted_topics or abstained_topics
    assert "T_REMOVED" not in predicted_ids
    assert "T_REMOVED" not in body["abstained_topics"]


def test_app_degraded_without_bundle_and_from_bundle(tmp_path: Path) -> None:
    degraded_client = TestClient(create_app(predictor=None))
    assert degraded_client.get("/health").json()["status"] == "degraded"
    assert degraded_client.post("/predict", json={"title": "Test"}).status_code == 503

    # Round-trip via CertificateRegistry.save_bundle -> VIGILPredictor.from_bundle
    enc = DeterministicMockEncoder(dim=8, encoder_version="mock8@v1")
    weights = np.zeros((9, 1), dtype=np.float32)
    weights[-1, 0] = 2.0
    scorer = LinearFrozenScorer(weights=weights, topic_ids=("T1",), input_dim=8)

    reg = CertificateRegistry()
    reg.register_phase_start(1, ["T1"], removed_topics=["T_OLD"])
    reg.promote_to_serving("T1", _make_cert("T1", phase_id=1, tau=0.5), scorer)
    bundle_dir = tmp_path / "bundle"
    reg.save_bundle(bundle_dir, encoder_version="mock8@v1", learner_type="l3a")

    loaded_pred = VIGILPredictor.from_bundle(bundle_dir, encoder=enc)
    out = loaded_pred.predict("Neural Scaling", "Empirical study.")
    assert [p.topic_id for p in out.predicted_topics] == ["T1"]


def test_abstention_monitoring_alert() -> None:
    assert check_abstention_alert([], min_served_ratio=0.70) is False
    assert check_abstention_alert([0.80, 0.90], min_served_ratio=0.70) is False
    assert check_abstention_alert([0.50, 0.60], min_served_ratio=0.70) is True
