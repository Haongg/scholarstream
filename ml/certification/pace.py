"""PACE: Lifetime certification orchestrator for current-class and old-class gating."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

import numpy as np

from ml.certification.bounds import (
    clopper_pearson_lower,
    min_negatives_for_np,
    np_threshold,
)
from ml.certification.fpr_zone import select_zone_threshold
from ml.certification.held import HeldRecertifier
from ml.certification.spending import ErrorSpendingSchedule
from ml.certification.tail_h import TAILHAuditor
from ml.firewall.oracle import CappedLabelOracle


@dataclass(frozen=True)
class Certificate:
    """Valid phase-scoped risk certificate for a (scorer, threshold) pair."""

    certificate_id: str
    topic_id: str
    phase_id: int
    slot_id: str
    role: str  # "CANDIDATE" or "HELD"
    threshold_tau: float
    alpha: float
    alpha_0: float
    delta_spent: float
    recall_lower_bound: float
    queries_used: int
    estimated_recall: float | None = None
    estimated_fire_rate: float | None = None


class PACEEngine:
    """Coordinates error spending, opening rules, TAIL_H, Held re-certification, and FPR Zone."""

    def __init__(
        self,
        alpha: float = 0.10,
        alpha_0: float = 0.05,
        delta: float = 0.05,
        beta: float = 0.10,
        spending_rule: str = "open",
        registered_milestones: int = 0,
        min_current_pos: int = 15,
        min_current_neg_pooled: int = 300,
    ) -> None:
        self.alpha = float(alpha)
        self.alpha_0 = float(alpha_0)
        self.delta = float(delta)
        self.beta = float(beta)
        self.min_current_pos = int(min_current_pos)
        self.min_current_neg_pooled = int(min_current_neg_pooled)

        self.spending = ErrorSpendingSchedule(
            delta=delta,
            rule=spending_rule,
            registered_milestones=registered_milestones,
        )
        self.tail_h = TAILHAuditor()
        self.held_recertifier = HeldRecertifier()

    def can_open_current_exam(
        self,
        n_neg_P: int,
        n_neg_N: int,
        n_pos_total: int,
        attempt_k: int,
        stratified: bool = True,
    ) -> bool:
        """Label-count-only exam opening rule (never inspects scores)."""
        if n_pos_total < self.min_current_pos:
            return False
        eta_k = self.spending.current_attempt_budget(attempt_k)
        if stratified:
            n_min = min_negatives_for_np(self.alpha, eta_k / 4.0)
            return n_neg_P >= n_min and n_neg_N >= n_min
        n_min_pooled = max(self.min_current_neg_pooled, min_negatives_for_np(self.alpha, eta_k / 2.0))
        return (n_neg_P + n_neg_N) >= n_min_pooled

    def certify_current_class(
        self,
        topic_id: str,
        phase_id: int,
        attempt_k: int,
        scores_P: np.ndarray,
        labels_P: np.ndarray,
        scores_N: np.ndarray,
        labels_N: np.ndarray,
        stratified: bool = True,
        use_fpr_zone: bool = True,
    ) -> Certificate | None:
        """Certify a fresh current-class Candidate using NP order statistics."""
        pos_P = scores_P[labels_P == 1]
        neg_P = scores_P[labels_P == 0]
        pos_N = scores_N[labels_N == 1]
        neg_N = scores_N[labels_N == 0]

        n_pos_total = len(pos_P) + len(pos_N)
        if not self.can_open_current_exam(len(neg_P), len(neg_N), n_pos_total, attempt_k, stratified):
            return None

        eta_k = self.spending.current_attempt_budget(attempt_k)
        total_spent = self.spending.record_spend(topic_id, eta_k)

        if stratified:
            eps_fpr = eta_k / 4.0
            tau_alpha = max(
                np_threshold(neg_P, self.alpha, eps_fpr),
                np_threshold(neg_N, self.alpha, eps_fpr),
            )
            tau_0 = max(
                np_threshold(neg_P, self.alpha_0, eps_fpr),
                np_threshold(neg_N, self.alpha_0, eps_fpr),
            )
        else:
            all_neg = np.concatenate([neg_P, neg_N])
            eps_fpr = eta_k / 2.0
            tau_alpha = np_threshold(all_neg, self.alpha, eps_fpr)
            tau_0 = np_threshold(all_neg, self.alpha_0, eps_fpr)

        if not math.isfinite(tau_alpha):
            return None

        all_pos = np.concatenate([pos_P, pos_N])
        all_neg = np.concatenate([neg_P, neg_N])
        if use_fpr_zone and math.isfinite(tau_0):
            r_alpha = float(np.mean(all_pos > tau_alpha))
            r_0 = float(np.mean(all_pos > tau_0))
            f_alpha = float(np.mean(all_neg > tau_alpha))
            f_0 = float(np.mean(all_neg > tau_0))
            tau = select_zone_threshold(tau_0, tau_alpha, r_alpha - r_0, f_alpha - f_0)
        else:
            tau = tau_alpha

        k_pos = int(np.sum(all_pos > tau))
        recall_lb = clopper_pearson_lower(k_pos, len(all_pos), eta_k / 2.0)
        est_recall = k_pos / max(len(all_pos), 1)
        all_scores = np.concatenate([all_pos, all_neg])
        est_fire = float(np.mean(all_scores > tau)) if len(all_scores) else 0.0

        return Certificate(
            certificate_id=f"cert_{uuid.uuid4().hex[:12]}",
            topic_id=topic_id,
            phase_id=phase_id,
            slot_id=f"curr_k{attempt_k}",
            role="CANDIDATE",
            threshold_tau=float(tau),
            alpha=self.alpha,
            alpha_0=self.alpha_0,
            delta_spent=total_spent,
            recall_lower_bound=recall_lb,
            queries_used=0,
            estimated_recall=est_recall,
            estimated_fire_rate=est_fire,
        )

    @staticmethod
    def milestone_reached(n_P: int, n_N: int, slot_index: int) -> bool:
        """Check whether min(|U_P|, |U_N|) >= 150 * 2^j."""
        return min(n_P, n_N) >= 150 * (2 ** slot_index)

    def certify_old_class(
        self,
        topic_id: str,
        phase_id: int,
        age_q: int,
        k_current_attempts: int,
        slot_index: int | None,
        is_closing: bool,
        work_ids_P: list[str],
        work_ids_N: list[str],
        candidate_scores_P: np.ndarray,
        candidate_scores_N: np.ndarray,
        oracle: CappedLabelOracle,
        held_threshold: float | None = None,
        held_scores_P: np.ndarray | None = None,
        held_scores_N: np.ndarray | None = None,
    ) -> Certificate | None:
        """Run Held re-certification + TAIL_H for an old class at a milestone or closing slot."""
        if not is_closing and (
            slot_index is None
            or not self.milestone_reached(len(work_ids_P), len(work_ids_N), slot_index)
        ):
            return None

        eta_slot = self.spending.old_slot_budget(
            k_current_attempts=k_current_attempts,
            age_q=age_q,
            slot_index=slot_index,
            is_closing=is_closing,
        )
        total_spent = self.spending.record_spend(topic_id, eta_slot)

        has_held = held_threshold is not None and held_scores_P is not None and held_scores_N is not None
        eta_H = eta_slot / 2.0 if has_held else 0.0
        eta_C = eta_slot / 2.0 if has_held else eta_slot
        slot_id = "close" if is_closing else f"m{slot_index}"

        held_cert: Certificate | None = None
        if has_held and held_threshold is not None and held_scores_P is not None and held_scores_N is not None:
            held_res = self.held_recertifier.recertify(
                phase_id=phase_id,
                topic_id=topic_id,
                threshold_H=held_threshold,
                work_ids_P=work_ids_P,
                scores_P=held_scores_P,
                work_ids_N=work_ids_N,
                scores_N=held_scores_N,
                alpha=self.alpha,
                eta_H=eta_H,
                beta=self.beta,
                oracle=oracle,
            )
            if held_res.certified:
                all_held = np.concatenate([held_scores_P, held_scores_N])
                est_fire = float(np.mean(all_held > held_threshold)) if len(all_held) else 0.0
                held_cert = Certificate(
                    certificate_id=f"cert_{uuid.uuid4().hex[:12]}",
                    topic_id=topic_id,
                    phase_id=phase_id,
                    slot_id=slot_id,
                    role="HELD",
                    threshold_tau=float(held_threshold),
                    alpha=self.alpha,
                    alpha_0=self.alpha_0,
                    delta_spent=total_spent,
                    recall_lower_bound=0.0,
                    queries_used=held_res.queries_used,
                    estimated_recall=None,
                    estimated_fire_rate=est_fire,
                )

        tail_res = self.tail_h.audit(
            phase_id=phase_id,
            topic_id=topic_id,
            work_ids_P=work_ids_P,
            scores_P=candidate_scores_P,
            work_ids_N=work_ids_N,
            scores_N=candidate_scores_N,
            alpha=self.alpha,
            eta_C=eta_C,
            beta=self.beta,
            oracle=oracle,
        )

        cand_cert: Certificate | None = None
        if tail_res.certified:
            all_cand = np.concatenate([candidate_scores_P, candidate_scores_N])
            est_fire = float(np.mean(all_cand > tail_res.threshold)) if len(all_cand) else 0.0
            cand_cert = Certificate(
                certificate_id=f"cert_{uuid.uuid4().hex[:12]}",
                topic_id=topic_id,
                phase_id=phase_id,
                slot_id=slot_id,
                role="CANDIDATE",
                threshold_tau=tail_res.threshold,
                alpha=self.alpha,
                alpha_0=self.alpha_0,
                delta_spent=total_spent,
                recall_lower_bound=0.0,
                queries_used=tail_res.queries_used,
                estimated_recall=None,
                estimated_fire_rate=est_fire,
            )

        if cand_cert is not None and held_cert is not None:
            cand_rate = cand_cert.estimated_fire_rate or 0.0
            held_rate = held_cert.estimated_fire_rate or 0.0
            return cand_cert if cand_rate >= held_rate else held_cert
        return cand_cert or held_cert
