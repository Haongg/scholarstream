"""Paper Table 1 evaluation metrics for risk-controlled continual multi-label learning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ml.certification.bounds import clopper_pearson_lower
from ml.lifecycle.runner import RoundEvalRecord


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregated Table 1 metrics across seen class-rounds."""

    r_round: float
    r_end: float
    test_valid_recall: float
    kept: float | None
    exposure: float
    detectably_wrong: int
    served_share: float
    total_class_rounds: int
    removed_topics_count: int


def _safe_recall(rec: RoundEvalRecord) -> float:
    if not rec.served:
        return 0.0
    return rec.tp / rec.n_pos if rec.n_pos > 0 else 0.0


def _safe_fpr(rec: RoundEvalRecord) -> float:
    if not rec.served or rec.n_neg <= 0:
        return 0.0
    return rec.fp / rec.n_neg


def compute_metrics(
    records: Sequence[RoundEvalRecord],
    full_label_r_round: float | None = None,
    removed_topics_count: int = 0,
) -> EvaluationSummary:
    """Compute R/round, R/end, Test-valid recall, Kept, Exposure, Detectably wrong, Served share."""
    if not records:
        return EvaluationSummary(
            r_round=0.0,
            r_end=0.0,
            test_valid_recall=0.0,
            kept=None,
            exposure=0.0,
            detectably_wrong=0,
            served_share=0.0,
            total_class_rounds=0,
            removed_topics_count=removed_topics_count,
        )

    pos_records = [r for r in records if r.n_pos > 0]
    recalls = [_safe_recall(r) for r in pos_records]
    r_round = sum(recalls) / len(recalls) if recalls else 0.0

    # Final round per phase for R/end and Test-valid recall
    last_round_by_phase: dict[int, int] = {}
    for r in records:
        if r.phase_id not in last_round_by_phase or r.round_id > last_round_by_phase[r.phase_id]:
            last_round_by_phase[r.phase_id] = r.round_id

    end_records = [r for r in records if r.round_id == last_round_by_phase[r.phase_id]]
    end_pos_records = [r for r in end_records if r.n_pos > 0]
    r_end = (
        sum(_safe_recall(r) for r in end_pos_records) / len(end_pos_records)
        if end_pos_records
        else 0.0
    )
    valid_recalls = [
        0.0 if (r.served and _safe_fpr(r) > r.alpha) else _safe_recall(r)
        for r in end_pos_records
    ]
    test_valid_recall = sum(valid_recalls) / len(valid_recalls) if valid_recalls else 0.0

    served_records = [r for r in records if r.served]
    served_share = len(served_records) / len(records)
    if served_records:
        exposed = sum(1 for r in served_records if _safe_fpr(r) > r.alpha)
        exposure = exposed / len(served_records)
        detectably_wrong = sum(
            1
            for r in served_records
            if clopper_pearson_lower(r.fp, r.n_neg, 0.05) > r.alpha
        )
    else:
        exposure = 0.0
        detectably_wrong = 0

    kept = (r_round / full_label_r_round) if (full_label_r_round and full_label_r_round > 0) else None

    return EvaluationSummary(
        r_round=r_round,
        r_end=r_end,
        test_valid_recall=test_valid_recall,
        kept=kept,
        exposure=exposure,
        detectably_wrong=detectably_wrong,
        served_share=served_share,
        total_class_rounds=len(records),
        removed_topics_count=removed_topics_count,
    )
