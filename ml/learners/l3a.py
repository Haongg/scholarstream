"""L3A (Label-Augmented Analytic Adaptation) learner on frozen text embeddings."""

from __future__ import annotations

from ml.learners.base import AnalyticRidgeLearnerBase


class L3ALearner(AnalyticRidgeLearnerBase):
    """Closed-form Ridge regression with previous-phase pseudo-label augmentation."""

    def __init__(
        self,
        embedding_dim: int = 768,
        ridge_lambda: float = 1.0,
        pseudo_weight: float = 1.0,
    ) -> None:
        super().__init__(
            embedding_dim=embedding_dim,
            ridge_lambda=ridge_lambda,
            pseudo_weight=pseudo_weight,
            projection_dim=None,
            projection_seed=None,
        )
