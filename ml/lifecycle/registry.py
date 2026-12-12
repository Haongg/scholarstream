"""State machine (Working/Candidate/Held/Serving/Removed) and bundle/MLflow persistence."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.certification.pace import Certificate
from ml.learners.base import FrozenScorer, LinearFrozenScorer
from ml.learners.wps import WPSFrozenScorer


@dataclass
class TopicEntry:
    """Lifecycle state for a single topic across phases."""

    topic_id: str
    intro_phase: int
    state: str = "WORKING"  # WORKING, HELD, SERVING, REMOVED
    serving_cert: Certificate | None = None
    serving_scorer: FrozenScorer | None = None
    held_cert: Certificate | None = None
    held_scorer: FrozenScorer | None = None
    current_attempts: int = 0
    old_slot_index: int = 0


class CertificateRegistry:
    """Tracks per-topic certification roles and persists Serving bundles for FastAPI."""

    def __init__(self) -> None:
        self._entries: dict[str, TopicEntry] = {}
        self._removed_topics: set[str] = set()
        self.current_phase_id: int = 0
        self.history: list[dict] = []

    def register_phase_start(
        self,
        phase_id: int,
        new_topics: Sequence[str],
        removed_topics: Sequence[str] = (),
    ) -> None:
        """Transition previous Serving pairs to Held, mark removed topics, and add new topics."""
        self.current_phase_id = phase_id
        for tid in removed_topics:
            self._removed_topics.add(tid)
            if tid in self._entries:
                entry = self._entries[tid]
                entry.state = "REMOVED"
                entry.serving_cert = None
                entry.serving_scorer = None
                entry.held_cert = None
                entry.held_scorer = None

        # Suspend all previous Serving pairs into Held before any phase data is seen
        for entry in self._entries.values():
            if entry.state == "REMOVED":
                continue
            if entry.serving_cert is not None and entry.serving_scorer is not None:
                entry.held_cert = entry.serving_cert
                entry.held_scorer = entry.serving_scorer
                entry.serving_cert = None
                entry.serving_scorer = None
                entry.state = "HELD"
            entry.old_slot_index = 0

        for tid in new_topics:
            if tid in self._removed_topics:
                continue
            if tid not in self._entries:
                self._entries[tid] = TopicEntry(topic_id=tid, intro_phase=phase_id, state="WORKING")

    def promote_to_serving(
        self,
        topic_id: str,
        cert: Certificate,
        scorer: FrozenScorer,
        encoder_version: str = "",
        learner_type: str = "",
        dataset_version: str = "",
    ) -> None:
        """Promote a certified (scorer, threshold) pair to active Serving for current phase."""
        if topic_id in self._removed_topics:
            raise ValueError(f"Cannot promote removed topic {topic_id!r} to Serving")
        entry = self._entries[topic_id]
        entry.serving_cert = cert
        entry.serving_scorer = scorer
        entry.state = "SERVING"

        record = asdict(cert)
        record["encoder_version"] = encoder_version
        record["learner_type"] = learner_type
        record["dataset_version"] = dataset_version
        record["created_at"] = datetime.now(UTC).isoformat()
        self.history.append(record)

    def get_entry(self, topic_id: str) -> TopicEntry:
        return self._entries[topic_id]

    def active_topic_ids(self) -> list[str]:
        return [tid for tid, e in self._entries.items() if e.state != "REMOVED"]

    def old_active_topic_ids(self, phase_id: int) -> list[str]:
        return [
            tid
            for tid, e in self._entries.items()
            if e.state != "REMOVED" and e.intro_phase < phase_id
        ]

    @property
    def removed_topics(self) -> tuple[str, ...]:
        return tuple(sorted(self._removed_topics))

    def active_serving_pairs(self) -> dict[str, tuple[Certificate, FrozenScorer]]:
        """Return only pairs certified for `current_phase_id` (excludes Held and Removed)."""
        out: dict[str, tuple[Certificate, FrozenScorer]] = {}
        for tid, entry in self._entries.items():
            if (
                entry.state == "SERVING"
                and entry.serving_cert is not None
                and entry.serving_scorer is not None
                and entry.serving_cert.phase_id == self.current_phase_id
            ):
                out[tid] = (entry.serving_cert, entry.serving_scorer)
        return out

    def save_bundle(
        self,
        bundle_dir: str | Path,
        encoder_version: str,
        learner_type: str,
        dataset_version: str = "v1",
        mlflow_tracking_uri: str | None = None,
        experiment_name: str = "scholarstream_vigil",
        extra_metrics: Mapping[str, float] | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> Path:
        """Persist active Serving certificates + scorers to disk (and optionally MLflow)."""
        out_dir = Path(bundle_dir)
        scorers_dir = out_dir / "scorers"
        scorers_dir.mkdir(parents=True, exist_ok=True)

        serving = self.active_serving_pairs()
        cert_entries: list[dict] = []
        for tid, (cert, scorer) in sorted(serving.items()):
            scorer_path = scorers_dir / f"{tid}.npz"
            scorer.save(scorer_path)
            scorer_kind = "wps" if isinstance(scorer, WPSFrozenScorer) else "linear"
            cert_dict = asdict(cert)
            cert_dict["scorer_file"] = f"scorers/{tid}.npz"
            cert_dict["scorer_kind"] = scorer_kind
            cert_entries.append(cert_dict)

        manifest = {
            "phase_id": self.current_phase_id,
            "encoder_version": encoder_version,
            "learner_type": learner_type,
            "dataset_version": dataset_version,
            "active_topics": self.active_topic_ids(),
            "removed_topics": list(self.removed_topics),
            "certificates": cert_entries,
            "created_at": datetime.now(UTC).isoformat(),
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if mlflow_tracking_uri:
            import mlflow

            mlflow.set_tracking_uri(mlflow_tracking_uri)
            mlflow.set_experiment(experiment_name)
            with mlflow.start_run(run_name=f"phase_{self.current_phase_id}_{learner_type}"):
                params: dict[str, Any] = {
                    "phase_id": self.current_phase_id,
                    "encoder_version": encoder_version,
                    "learner_type": learner_type,
                    "dataset_version": dataset_version,
                }
                if extra_params:
                    params.update(extra_params)
                mlflow.log_params(params)

                curr_recalls = [
                    float(c["estimated_recall"])
                    for c in cert_entries
                    if c.get("estimated_recall") is not None
                ]
                old_fire_rates = [
                    float(c["estimated_fire_rate"])
                    for c in cert_entries
                    if c.get("estimated_recall") is None and c.get("estimated_fire_rate") is not None
                ]
                metrics: dict[str, float] = {
                    "served_certificates": float(len(cert_entries)),
                    "active_topics": float(len(manifest["active_topics"])),
                    "removed_topics": float(len(manifest["removed_topics"])),
                    "held_certificates": float(sum(1 for c in cert_entries if c["role"] == "HELD")),
                    "candidate_certificates": float(
                        sum(1 for c in cert_entries if c["role"] == "CANDIDATE")
                    ),
                }
                if curr_recalls:
                    metrics["mean_current_recall"] = sum(curr_recalls) / len(curr_recalls)
                if old_fire_rates:
                    metrics["mean_old_fire_rate"] = sum(old_fire_rates) / len(old_fire_rates)
                if extra_metrics:
                    metrics.update({k: float(v) for k, v in extra_metrics.items()})
                mlflow.log_metrics(metrics)
                mlflow.log_artifacts(str(out_dir), artifact_path="vigil_bundle")

        return manifest_path

    @staticmethod
    def load_bundle(
        bundle_dir: str | Path,
    ) -> tuple[dict, dict[str, tuple[Certificate, FrozenScorer]]]:
        """Load manifest and active (Certificate, FrozenScorer) pairs from a saved bundle."""
        in_dir = Path(bundle_dir)
        manifest = json.loads((in_dir / "manifest.json").read_text(encoding="utf-8"))
        pairs: dict[str, tuple[Certificate, FrozenScorer]] = {}

        for entry in manifest.get("certificates", []):
            scorer_path = in_dir / entry["scorer_file"]
            scorer_cls = WPSFrozenScorer if entry["scorer_kind"] == "wps" else LinearFrozenScorer
            scorer = scorer_cls.load(scorer_path)
            cert = Certificate(
                certificate_id=entry["certificate_id"],
                topic_id=entry["topic_id"],
                phase_id=entry["phase_id"],
                slot_id=entry["slot_id"],
                role=entry["role"],
                threshold_tau=entry["threshold_tau"],
                alpha=entry["alpha"],
                alpha_0=entry["alpha_0"],
                delta_spent=entry["delta_spent"],
                recall_lower_bound=entry["recall_lower_bound"],
                queries_used=entry["queries_used"],
                estimated_recall=entry.get("estimated_recall"),
                estimated_fire_rate=entry.get("estimated_fire_rate"),
            )
            pairs[cert.topic_id] = (cert, scorer)

        return manifest, pairs
