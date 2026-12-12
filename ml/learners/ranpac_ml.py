"""RanPAC-ML (Random Projections + Analytic Classification) learner on frozen text embeddings."""

from __future__ import annotations

from ml.learners.base import AnalyticRidgeLearnerBase


class RanPACMLLearner(AnalyticRidgeLearnerBase):
    """Random ReLU projection + incremental closed-form Ridge classification."""

    def __init__(
        self,
        embedding_dim: int = 768,
        projection_dim: int = 2048,
        projection_seed: int = 42,
        ridge_lambda: float = 1.0,
        pseudo_weight: float = 1.0,
    ) -> None:
        if projection_dim <= 0:
            raise ValueError(f"projection_dim must be positive, got {projection_dim}")
        super().__init__(
            embedding_dim=embedding_dim,
            ridge_lambda=ridge_lambda,
            pseudo_weight=pseudo_weight,
            projection_dim=projection_dim,
            projection_seed=projection_seed,
        )
