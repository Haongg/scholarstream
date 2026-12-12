"""Shared interfaces and analytic Ridge base for frozen-feature continual learners."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from scipy import linalg


def make_random_projection(input_dim: int, projection_dim: int, seed: int) -> np.ndarray:
    """Create a deterministic Gaussian random projection matrix P in R^{d x M}."""
    rng = np.random.default_rng(seed)
    scale = np.float32(1.0 / np.sqrt(projection_dim))
    return (rng.standard_normal((input_dim, projection_dim)) * scale).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@runtime_checkable
class FrozenScorer(Protocol):
    """Immutable scorer snapshot used for Candidate, Held, and Serving."""

    topic_ids: tuple[str, ...]

    def score(self, embeddings: np.ndarray, topic_id: str) -> np.ndarray: ...

    def score_all(self, embeddings: np.ndarray) -> dict[str, np.ndarray]: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> FrozenScorer: ...


@runtime_checkable
class FrozenFeatureLearner(Protocol):
    """Incremental Working learner (never serves directly)."""

    def register_phase_topics(
        self,
        new_topic_ids: Sequence[str],
        removed_topic_ids: Sequence[str] = (),
    ) -> None: ...

    def update(self, embeddings: np.ndarray, current_labels: dict[str, np.ndarray]) -> None: ...

    def snapshot(self) -> FrozenScorer: ...


class LinearFrozenScorer:
    """Immutable linear/RanPAC scorer backed by read-only weight arrays."""

    def __init__(
        self,
        weights: np.ndarray,
        topic_ids: Sequence[str],
        input_dim: int,
        projection_dim: int | None = None,
        projection_seed: int | None = None,
    ) -> None:
        w = np.array(weights, dtype=np.float32, copy=True)
        w.flags.writeable = False
        self._weights = w
        self.topic_ids = tuple(topic_ids)
        self._topic_to_idx = {tid: idx for idx, tid in enumerate(self.topic_ids)}
        self.input_dim = int(input_dim)
        self.projection_dim = int(projection_dim) if projection_dim is not None else None
        self.projection_seed = int(projection_seed) if projection_seed is not None else None
        self._proj: np.ndarray | None = (
            make_random_projection(self.input_dim, self.projection_dim, self.projection_seed)
            if self.projection_dim is not None and self.projection_seed is not None
            else None
        )

    def _features(self, embeddings: np.ndarray) -> np.ndarray:
        x = np.asarray(embeddings, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected embeddings of shape (N, {self.input_dim}), got {x.shape}")
        if self._proj is not None:
            x = np.maximum(x @ self._proj, np.float32(0.0))
        ones = np.ones((x.shape[0], 1), dtype=np.float32)
        return np.hstack([x, ones])

    def _raw_scores(self, embeddings: np.ndarray) -> np.ndarray:
        if len(self.topic_ids) == 0 or embeddings.shape[0] == 0:
            return np.empty((embeddings.shape[0], len(self.topic_ids)), dtype=np.float32)
        feats = self._features(embeddings)
        return (feats @ self._weights).astype(np.float32, copy=False)

    def score(self, embeddings: np.ndarray, topic_id: str) -> np.ndarray:
        """Return 1D float32 scores for `topic_id`."""
        idx = self._topic_to_idx[topic_id]
        if embeddings.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        feats = self._features(embeddings)
        return (feats @ self._weights[:, idx]).astype(np.float32, copy=False)

    def score_all(self, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        """Return scores for all active topics."""
        raw = self._raw_scores(embeddings)
        return {tid: raw[:, idx].copy() for idx, tid in enumerate(self.topic_ids)}

    def save(self, path: Path) -> None:
        """Persist weights and projection metadata to a compressed .npz archive."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self._weights,
            topic_ids=np.array(self.topic_ids, dtype=str),
            input_dim=np.array([self.input_dim], dtype=np.int64),
            projection_dim=np.array([-1 if self.projection_dim is None else self.projection_dim], dtype=np.int64),
            projection_seed=np.array([-1 if self.projection_seed is None else self.projection_seed], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: Path) -> LinearFrozenScorer:
        """Load a LinearFrozenScorer from an .npz archive."""
        with np.load(Path(path), allow_pickle=False) as data:
            p_dim = int(data["projection_dim"][0])
            p_seed = int(data["projection_seed"][0])
            return cls(
                weights=data["weights"],
                topic_ids=[str(t) for t in data["topic_ids"].tolist()],
                input_dim=int(data["input_dim"][0]),
                projection_dim=None if p_dim < 0 else p_dim,
                projection_seed=None if p_seed < 0 else p_seed,
            )


class AnalyticRidgeLearnerBase:
    """Shared closed-form incremental Ridge + pseudo-label base for L3A and RanPAC-ML."""

    def __init__(
        self,
        embedding_dim: int,
        ridge_lambda: float = 1.0,
        pseudo_weight: float = 1.0,
        projection_dim: int | None = None,
        projection_seed: int | None = None,
    ) -> None:
        if ridge_lambda <= 0.0:
            raise ValueError(f"ridge_lambda must be positive, got {ridge_lambda}")
        if not (0.0 <= pseudo_weight <= 1.0):
            raise ValueError(f"pseudo_weight must be in [0, 1], got {pseudo_weight}")

        self.embedding_dim = int(embedding_dim)
        self.ridge_lambda = float(ridge_lambda)
        self.pseudo_weight = float(pseudo_weight)
        self.projection_dim = int(projection_dim) if projection_dim is not None else None
        self.projection_seed = int(projection_seed) if projection_seed is not None else None

        self._proj: np.ndarray | None = (
            make_random_projection(self.embedding_dim, self.projection_dim, self.projection_seed)
            if self.projection_dim is not None and self.projection_seed is not None
            else None
        )
        feat_dim = (self.projection_dim if self.projection_dim is not None else self.embedding_dim) + 1
        self._feat_dim = feat_dim
        self._gram = np.zeros((feat_dim, feat_dim), dtype=np.float64)
        self._corr = np.zeros((feat_dim, 0), dtype=np.float64)
        self._weights = np.zeros((feat_dim, 0), dtype=np.float64)
        self._topic_ids: list[str] = []
        self._prev_scorer: LinearFrozenScorer | None = None

    def _transform(self, embeddings: np.ndarray) -> np.ndarray:
        x = np.asarray(embeddings, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.embedding_dim:
            raise ValueError(f"Expected shape (N, {self.embedding_dim}), got {x.shape}")
        if self._proj is not None:
            x = np.maximum(x @ self._proj, np.float32(0.0))
        ones = np.ones((x.shape[0], 1), dtype=np.float64)
        return np.hstack([x.astype(np.float64), ones])

    def _solve_weights(self) -> None:
        if len(self._topic_ids) == 0:
            self._weights = np.zeros((self._feat_dim, 0), dtype=np.float64)
            return
        lhs = self._gram + self.ridge_lambda * np.eye(self._feat_dim, dtype=np.float64)
        self._weights = linalg.solve(lhs, self._corr, assume_a="pos")

    def register_phase_topics(
        self,
        new_topic_ids: Sequence[str],
        removed_topic_ids: Sequence[str] = (),
    ) -> None:
        """Freeze previous-phase scorer for pseudo-labeling, prune removed topics, add new topics."""
        if self._topic_ids:
            self._prev_scorer = self.snapshot()

        removed = set(removed_topic_ids)
        if removed:
            keep_indices = [i for i, tid in enumerate(self._topic_ids) if tid not in removed]
            self._topic_ids = [self._topic_ids[i] for i in keep_indices]
            self._corr = self._corr[:, keep_indices]
            if self._prev_scorer is not None:
                kept_prev = [tid for tid in self._prev_scorer.topic_ids if tid not in removed]
                if kept_prev:
                    idx_prev = [self._prev_scorer.topic_ids.index(t) for t in kept_prev]
                    self._prev_scorer = LinearFrozenScorer(
                        weights=self._prev_scorer._weights[:, idx_prev],
                        topic_ids=kept_prev,
                        input_dim=self.embedding_dim,
                        projection_dim=self.projection_dim,
                        projection_seed=self.projection_seed,
                    )
                else:
                    self._prev_scorer = None

        to_add = [tid for tid in new_topic_ids if tid not in self._topic_ids and tid not in removed]
        if to_add:
            self._topic_ids.extend(to_add)
            pad = np.zeros((self._feat_dim, len(to_add)), dtype=np.float64)
            self._corr = np.hstack([self._corr, pad]) if self._corr.shape[1] > 0 else pad

        self._solve_weights()

    def update(self, embeddings: np.ndarray, current_labels: dict[str, np.ndarray]) -> None:
        """Update sufficient statistics G and C with current labels + pseudo-labels for old topics."""
        if embeddings.shape[0] == 0 or not self._topic_ids:
            return

        z = self._transform(embeddings)
        n_rows = z.shape[0]
        y = np.zeros((n_rows, len(self._topic_ids)), dtype=np.float64)

        prev_scores = self._prev_scorer.score_all(embeddings) if self._prev_scorer is not None else {}
        for col_idx, tid in enumerate(self._topic_ids):
            if tid in current_labels:
                y[:, col_idx] = np.asarray(current_labels[tid], dtype=np.float64)
            elif tid in prev_scores and self.pseudo_weight > 0.0:
                y[:, col_idx] = np.clip(prev_scores[tid].astype(np.float64), 0.0, 1.0) * self.pseudo_weight

        self._gram += z.T @ z
        self._corr += z.T @ y
        self._solve_weights()

    def snapshot(self) -> LinearFrozenScorer:
        """Return an immutable FrozenScorer copy of current weights."""
        return LinearFrozenScorer(
            weights=self._weights.astype(np.float32),
            topic_ids=self._topic_ids,
            input_dim=self.embedding_dim,
            projection_dim=self.projection_dim,
            projection_seed=self.projection_seed,
        )
