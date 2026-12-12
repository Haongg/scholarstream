"""Held Re-Certification: verify previous Serving (f_H, t_H) on new phase strata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.certification.bounds import clopper_pearson_upper, hypergeom_upper_bound
from ml.firewall.hashing import SALT_HELD_RECHECK, select_by_hash
from ml.firewall.oracle import CappedLabelOracle


@dataclass(frozen=True)
class HeldRecertResult:
    """Result of Held re-certification across U_P and U_N."""

    certified: bool
    fpr_upper_P: float
    fpr_upper_N: float
    queries_used: int
    reason: str = "ok"


class HeldRecertifier:
    """Re-certifies a previous-phase Serving pair (f_H, t_H) under hard query cap."""

    def recertify(
        self,
        phase_id: int,
        topic_id: str,
        threshold_H: float,
        work_ids_P: list[str],
        scores_P: np.ndarray,
        work_ids_N: list[str],
        scores_N: np.ndarray,
        alpha: float,
        eta_H: float,
        beta: float,
        oracle: CappedLabelOracle,
    ) -> HeldRecertResult:
        """Query firing sets F_s and non-firing anchors in U_P, U_N and bound FPR <= alpha."""
        eps_hg = eta_H / 4.0
        eps_cp = eta_H / 4.0
        b = min(0.10, beta / 2.0)

        firing_P = [i for i, s in enumerate(scores_P) if float(s) > threshold_H]
        non_firing_P = [i for i, s in enumerate(scores_P) if float(s) <= threshold_H]
        anchor_P = [
            i
            for i in non_firing_P
            if select_by_hash(SALT_HELD_RECHECK, b, work_ids_P[i], str(phase_id), topic_id, "P")
        ]

        firing_N = [i for i, s in enumerate(scores_N) if float(s) > threshold_H]
        non_firing_N = [i for i, s in enumerate(scores_N) if float(s) <= threshold_H]
        anchor_N = [
            i
            for i in non_firing_N
            if select_by_hash(SALT_HELD_RECHECK, b, work_ids_N[i], str(phase_id), topic_id, "N")
        ]

        all_wids = (
            [work_ids_P[i] for i in firing_P + anchor_P]
            + [work_ids_N[i] for i in firing_N + anchor_N]
        )

        q_before = oracle.queries_used(phase_id, topic_id)
        if not oracle.can_afford_batch(phase_id, topic_id, all_wids):
            return HeldRecertResult(
                certified=False,
                fpr_upper_P=1.0,
                fpr_upper_N=1.0,
                queries_used=0,
                reason="budget_exceeded",
            )

        labels = oracle.query_batch(phase_id, topic_id, all_wids)
        if labels is None:
            return HeldRecertResult(
                certified=False,
                fpr_upper_P=1.0,
                fpr_upper_N=1.0,
                queries_used=0,
                reason="budget_exceeded",
            )

        fpr_P = self._stratum_fpr_upper(
            work_ids_P, firing_P, non_firing_P, anchor_P, labels, eps_hg, eps_cp
        )
        fpr_N = self._stratum_fpr_upper(
            work_ids_N, firing_N, non_firing_N, anchor_N, labels, eps_hg, eps_cp
        )
        q_after = oracle.queries_used(phase_id, topic_id)

        passed = fpr_P <= alpha and fpr_N <= alpha
        return HeldRecertResult(
            certified=passed,
            fpr_upper_P=fpr_P,
            fpr_upper_N=fpr_N,
            queries_used=q_after - q_before,
            reason="ok" if passed else "fpr_upper_above_alpha",
        )

    @staticmethod
    def _stratum_fpr_upper(
        work_ids: list[str],
        firing_idx: list[int],
        non_firing_idx: list[int],
        anchor_idx: list[int],
        labels: dict[str, int],
        eps_hg: float,
        eps_cp: float,
    ) -> float:
        v_s = sum(1 for i in firing_idx if labels[work_ids[i]] == 0)
        firing_neg = v_s

        if not non_firing_idx:
            l_lower = len(firing_idx) - (len(firing_idx) - v_s)
            return clopper_pearson_upper(v_s, l_lower, eps_cp)

        if not anchor_idx:
            return 1.0

        k_rest = sum(1 for i in anchor_idx if labels[work_ids[i]] == 1)
        m_rest_upper = hypergeom_upper_bound(
            n=len(non_firing_idx),
            m_anchor=len(anchor_idx),
            k_pos=k_rest,
            eps=eps_hg,
        )
        non_firing_neg_lower = max(0, len(non_firing_idx) - m_rest_upper)
        l_lower = firing_neg + non_firing_neg_lower
        return clopper_pearson_upper(v_s, l_lower, eps_cp)
