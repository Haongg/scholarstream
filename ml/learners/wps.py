"""WPS (Whitened Prototype Stacking) learner supporting within-phase incremental updates."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ml.learners.base import AnalyticRidgeLearnerBase, LinearFrozenScorer


def _safe_l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class WPSFrozenScorer:
    """Immutable snapshot combining Whitened Class Prototypes and an analytic Ridge head."""

    def __init__(
        self,
        ridge_scorer: LinearFrozenScorer,
        global_mean: np.ndarray,
        whitening: np.ndarray,
        pos_protos: np.ndarray,
        neg_protos: np.ndarray,
        has_neg_proto: np.ndarray,
        proto_priors: np.ndarray,
        proto_weight: float,
    ) -> None:
        self._ridge = ridge_scorer
        self.topic_ids = ridge_scorer.topic_ids
        self._topic_to_idx = {tid: i for i, tid in enumerate(self.topic_ids)}
        self.proto_weight = float(proto_weight)

        self._mean = np.array(global_mean, dtype=np.float32, copy=True)
        self._whitening = np.array(whitening, dtype=np.float32, copy=True)
        self._pos = np.array(pos_protos, dtype=np.float32, copy=True)
        self._neg = np.array(neg_protos, dtype=np.float32, copy=True)
        self._has_neg = np.array(has_neg_proto, dtype=bool, copy=True)
        self._priors = np.array(proto_priors, dtype=np.float32, copy=True)

        for arr in (self._mean, self._whitening, self._pos, self._neg, self._has_neg, self._priors):
            arr.flags.writeable = False

    def _proto_scores(self, embeddings: np.ndarray) -> np.ndarray:
        n = embeddings.shape[0]
        k = len(self.topic_ids)
        if n == 0 or k == 0:
            return np.empty((n, k), dtype=np.float32)

        x_w = _safe_l2_normalize((embeddings.astype(np.float32) - self._mean) @ self._whitening)
        pos_w = _safe_l2_normalize((self._pos - self._mean) @ self._whitening)
        pos_sim = x_w @ pos_w.T

        neg_w = _safe_l2_normalize((self._neg - self._mean) @ self._whitening)
        neg_sim = x_w @ neg_w.T
        neg_sim = np.where(self._has_neg[None, :], neg_sim, np.float32(0.0))

        return (pos_sim - neg_sim + self._priors[None, :]).astype(np.float32, copy=False)

    def score(self, embeddings: np.ndarray, topic_id: str) -> np.ndarray:
        """Return stacked whitened-prototype + ridge score for `topic_id`."""
        idx = self._topic_to_idx[topic_id]
        if embeddings.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        ridge_s = self._ridge.score(embeddings, topic_id)
        proto_s = self._proto_scores(embeddings)[:, idx]
        return (self.proto_weight * proto_s + (1.0 - self.proto_weight) * ridge_s).astype(np.float32)

    def score_all(self, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        """Return stacked scores for all active topics."""
        ridge_all = self._ridge.score_all(embeddings)
        if not self.topic_ids:
            return {}
        proto_all = self._proto_scores(embeddings)
        return {
            tid: (
                self.proto_weight * proto_all[:, idx]
                + (1.0 - self.proto_weight) * ridge_all[tid]
            ).astype(np.float32)
            for idx, tid in enumerate(self.topic_ids)
        }

    def save(self, path: Path) -> None:
        """Persist WPSFrozenScorer to an .npz archive."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self._ridge._weights,
            topic_ids=np.array(self.topic_ids, dtype=str),
            input_dim=np.array([self._ridge.input_dim], dtype=np.int64),
            projection_dim=np.array(
                [-1 if self._ridge.projection_dim is None else self._ridge.projection_dim],
                dtype=np.int64,
            ),
            projection_seed=np.array(
                [-1 if self._ridge.projection_seed is None else self._ridge.projection_seed],
                dtype=np.int64,
            ),
            global_mean=self._mean,
            whitening=self._whitening,
            pos_protos=self._pos,
            neg_protos=self._neg,
            has_neg_proto=self._has_neg,
            proto_priors=self._priors,
            proto_weight=np.array([self.proto_weight], dtype=np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> WPSFrozenScorer:
        """Load a WPSFrozenScorer from an .npz archive."""
        with np.load(Path(path), allow_pickle=False) as data:
            p_dim = int(data["projection_dim"][0])
            p_seed = int(data["projection_seed"][0])
            ridge = LinearFrozenScorer(
                weights=data["weights"],
                topic_ids=[str(t) for t in data["topic_ids"].tolist()],
                input_dim=int(data["input_dim"][0]),
                projection_dim=None if p_dim < 0 else p_dim,
                projection_seed=None if p_seed < 0 else p_seed,
            )
            return cls(
                ridge_scorer=ridge,
                global_mean=data["global_mean"],
                whitening=data["whitening"],
                pos_protos=data["pos_protos"],
                neg_protos=data["neg_protos"],
                has_neg_proto=data["has_neg_proto"],
                proto_priors=data["proto_priors"],
                proto_weight=float(data["proto_weight"][0]),
            )


class WPSLearner:
    """Whitened Prototype Stacking combining FeCAM shrunk whitening, PU prior, and Ridge stacking."""

    def __init__(
        self,
        embedding_dim: int = 768,
        ridge_lambda: float = 1.0,
        pseudo_weight: float = 1.0,
        shrinkage: float = 0.1,
        proto_weight: float = 0.5,
        projection_dim: int | None = 1024,
        projection_seed: int = 42,
    ) -> None:
        if not (0.0 <= shrinkage <= 1.0):
            raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")
        if not (0.0 <= proto_weight <= 1.0):
            raise ValueError(f"proto_weight must be in [0, 1], got {proto_weight}")

        self.embedding_dim = int(embedding_dim)
        self.shrinkage = float(shrinkage)
        self.proto_weight = float(proto_weight)

        self._ridge = AnalyticRidgeLearnerBase(
            embedding_dim=embedding_dim,
            ridge_lambda=ridge_lambda,
            pseudo_weight=pseudo_weight,
            projection_dim=projection_dim,
            projection_seed=projection_seed if projection_dim is not None else None,
        )

        self._count: int = 0
        self._sum_x = np.zeros(self.embedding_dim, dtype=np.float64)
        self._sum_xx = np.zeros((self.embedding_dim, self.embedding_dim), dtype=np.float64)

        self._topic_ids: list[str] = []
        self._pos_sum: dict[str, np.ndarray] = {}
        self._neg_sum: dict[str, np.ndarray] = {}
        self._pos_count: dict[str, int] = {}
        self._neg_count: dict[str, int] = {}

    def register_phase_topics(
        self,
        new_topic_ids: Sequence[str],
        removed_topic_ids: Sequence[str] = (),
    ) -> None:
        """Register new topics and prune removed topics from both prototypes and Ridge head."""
        self._ridge.register_phase_topics(new_topic_ids, removed_topic_ids)
        removed = set(removed_topic_ids)
        self._topic_ids = [t for t in self._topic_ids if t not in removed]
        for tid in removed:
            self._pos_sum.pop(tid, None)
            self._neg_sum.pop(tid, None)
            self._pos_count.pop(tid, None)
            self._neg_count.pop(tid, None)

        for tid in new_topic_ids:
            if tid in removed or tid in self._pos_sum:
                continue
            self._topic_ids.append(tid)
            self._pos_sum[tid] = np.zeros(self.embedding_dim, dtype=np.float64)
            self._neg_sum[tid] = np.zeros(self.embedding_dim, dtype=np.float64)
            self._pos_count[tid] = 0
            self._neg_count[tid] = 0

    def update(self, embeddings: np.ndarray, current_labels: dict[str, np.ndarray]) -> None:
        """Incrementally update global covariance, class prototypes, and Ridge head."""
        if embeddings.shape[0] == 0 or not self._topic_ids:
            return

        x = np.asarray(embeddings, dtype=np.float64)
        self._count += x.shape[0]
        self._sum_x += x.sum(axis=0)
        self._sum_xx += x.T @ x

        for tid, labels in current_labels.items():
            if tid not in self._pos_sum:
                continue
            y_bool = np.asarray(labels, dtype=bool)
            if np.any(y_bool):
                self._pos_sum[tid] += x[y_bool].sum(axis=0)
                self._pos_count[tid] += int(y_bool.sum())
            if np.any(~y_bool):
                self._neg_sum[tid] += x[~y_bool].sum(axis=0)
                self._neg_count[tid] += int((~y_bool).sum())

        self._ridge.update(embeddings, current_labels)

    def _compute_whitening(self) -> tuple[np.ndarray, np.ndarray]:
        if self._count < 2:
            mean = self._sum_x / max(self._count, 1)
            return mean.astype(np.float32), np.eye(self.embedding_dim, dtype=np.float32)

        mean = self._sum_x / self._count
        cov = (self._sum_xx / self._count) - np.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        avg_var = max(float(np.trace(cov)) / self.embedding_dim, 1e-6)
        cov_reg = (
            (1.0 - self.shrinkage) * cov
            + (self.shrinkage * avg_var + 1e-6) * np.eye(self.embedding_dim, dtype=np.float64)
        )
        evals, evecs = np.linalg.eigh(cov_reg)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 1e-6))
        whitening = (evecs * inv_sqrt) @ evecs.T
        return mean.astype(np.float32), whitening.astype(np.float32)

    def snapshot(self) -> WPSFrozenScorer:
        """Create an immutable WPSFrozenScorer snapshot."""
        ridge_snap = self._ridge.snapshot()
        mean, whitening = self._compute_whitening()

        k = len(self._topic_ids)
        pos_protos = np.zeros((k, self.embedding_dim), dtype=np.float32)
        neg_protos = np.zeros((k, self.embedding_dim), dtype=np.float32)
        has_neg = np.zeros(k, dtype=bool)
        priors = np.zeros(k, dtype=np.float32)

        for idx, tid in enumerate(self._topic_ids):
            pc = self._pos_count[tid]
            nc = self._neg_count[tid]
            pos_protos[idx] = (self._pos_sum[tid] / pc).astype(np.float32) if pc > 0 else mean
            if nc > 0:
                neg_protos[idx] = (self._neg_sum[tid] / nc).astype(np.float32)
                has_neg[idx] = True
            else:
                neg_protos[idx] = mean
            prior_est = (pc + 1.0) / (pc + nc + 2.0)
            priors[idx] = np.float32(0.1 * np.log(prior_est / (1.0 - prior_est)))

        return WPSFrozenScorer(
            ridge_scorer=ridge_snap,
            global_mean=mean,
            whitening=whitening,
            pos_protos=pos_protos,
            neg_protos=neg_protos,
            has_neg_proto=has_neg,
            proto_priors=priors,
            proto_weight=self.proto_weight,
        )
