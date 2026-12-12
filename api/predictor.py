"""VIGILPredictor: loads FrozenTextEncoder + Serving certificates and enforces abstention/masking."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from api.schemas import PredictedTopic, PredictResponse
from ml.certification.pace import Certificate
from ml.embeddings.formatter import format_work_text
from ml.embeddings.text_encoder import Specter2Encoder, TextEncoderProtocol
from ml.learners.base import FrozenScorer
from ml.lifecycle.registry import CertificateRegistry


class VIGILPredictor:
    """Risk-controlled predictor that only serves phase-valid certified topics."""

    def __init__(
        self,
        encoder: TextEncoderProtocol,
        phase_id: int,
        active_topics: Sequence[str],
        removed_topics: Sequence[str],
        serving_pairs: Mapping[str, tuple[Certificate, FrozenScorer]],
    ) -> None:
        self.encoder = encoder
        self.phase_id = int(phase_id)
        self.removed_topics: frozenset[str] = frozenset(removed_topics)
        # Mask removed topics out of active_topics and serving_pairs unconditionally
        self.active_topics: tuple[str, ...] = tuple(
            tid for tid in active_topics if tid not in self.removed_topics
        )
        self.serving_pairs: dict[str, tuple[Certificate, FrozenScorer]] = {
            tid: pair
            for tid, pair in serving_pairs.items()
            if tid not in self.removed_topics and pair[0].phase_id == self.phase_id
        }

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str | Path,
        encoder: TextEncoderProtocol | None = None,
    ) -> VIGILPredictor:
        """Load a saved Serving bundle and pair it with the matching FrozenTextEncoder."""
        manifest, pairs = CertificateRegistry.load_bundle(bundle_dir)
        enc = encoder or Specter2Encoder(encoder_version=manifest["encoder_version"])
        return cls(
            encoder=enc,
            phase_id=int(manifest["phase_id"]),
            active_topics=manifest.get("active_topics", []),
            removed_topics=manifest.get("removed_topics", []),
            serving_pairs=pairs,
        )

    def predict(self, title: str, abstract: str | None = None) -> PredictResponse:
        """Encode text and return certified predictions + abstained topics."""
        t0 = time.perf_counter()
        formatted = format_work_text(title, abstract, sep_token=self.encoder.sep_token)
        embedding = self.encoder.encode([formatted], batch_size=1)

        predicted: list[PredictedTopic] = []
        abstained: list[str] = []
        certified_count = 0

        for tid in self.active_topics:
            if tid in self.removed_topics:
                continue
            pair = self.serving_pairs.get(tid)
            if pair is None or pair[0].phase_id != self.phase_id:
                abstained.append(tid)
                continue

            cert, scorer = pair
            certified_count += 1
            score = float(scorer.score(embedding, tid)[0])
            if score > cert.threshold_tau:
                predicted.append(
                    PredictedTopic(
                        topic_id=tid,
                        score=score,
                        threshold=cert.threshold_tau,
                        fpr_limit=cert.alpha,
                        certificate_id=cert.certificate_id,
                    )
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        served_ratio = certified_count / max(len(self.active_topics), 1)
        return PredictResponse(
            encoder_version=self.encoder.encoder_version,
            phase_id=self.phase_id,
            predicted_topics=predicted,
            abstained_topics=abstained,
            metadata={
                "served_ratio": round(served_ratio, 4),
                "has_abstract": bool(abstract and abstract.strip()),
                "latency_ms": round(latency_ms, 2),
            },
        )

    def list_certificates(self) -> list[dict]:
        """Return metadata for all active phase-valid Serving certificates."""
        return [asdict(cert) for cert, _ in self.serving_pairs.values()]
