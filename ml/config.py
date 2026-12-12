"""Configuration for the ScholarStream VIGIL ML pipeline."""

from dataclasses import dataclass

SCOPE_FIELD_ID = "17"  # Computer Science in OpenAlex

DEFAULT_TREND_WORK_TYPES: tuple[str, ...] = (
    "article",
    "preprint",
    "conference-paper",
    "review",
    "book-chapter",
    "book",
    "dissertation",
    "software-paper",
    "data-paper",
)


@dataclass(frozen=True)
class VIGILConfig:
    """Central configuration for frozen text encoding, firewall, and PACE/TAIL_H."""

    # Text encoder settings
    encoder_id: str = "allenai/specter2_base"
    adapter_name: str | None = "allenai/specter2"
    adapter_task: str = "classification"
    encoder_version: str = "specter2_base+cls@v1"
    max_length: int = 512
    embedding_dim: int = 768
    l2_normalize: bool = True

    # Gold scope filtering (aligned with dbt/dbt_project.yml)
    require_abstract: bool = True
    language: str | None = "en"
    scope_field_id: str = SCOPE_FIELD_ID
    allowed_work_types: tuple[str, ...] = DEFAULT_TREND_WORK_TYPES

    # VIGIL risk-control parameters
    alpha: float = 0.10
    alpha_0: float = 0.05
    delta: float = 0.05
    beta: float = 0.10
    spending_rule: str = "open"

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not (0.0 < self.alpha_0 <= self.alpha):
            raise ValueError(f"alpha_0 must be in (0, alpha], got {self.alpha_0}")
        if not (0.0 < self.delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {self.delta}")
        if not (0.0 < self.beta <= 1.0):
            raise ValueError(f"beta must be in (0, 1], got {self.beta}")
        if self.spending_rule not in ("open", "registered"):
            raise ValueError(f"spending_rule must be 'open' or 'registered', got {self.spending_rule!r}")
        if self.max_length <= 0:
            raise ValueError(f"max_length must be positive, got {self.max_length}")
        if self.embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {self.embedding_dim}")
