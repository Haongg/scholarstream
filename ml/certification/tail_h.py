"""TAIL_H: Old-class auditor with uniform anchor + adaptive scan under hard query cap."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ml.certification.bounds import hypergeom_upper_bound, np_rank, np_threshold
from ml.firewall.hashing import SALT_TAILH_ANCHOR, select_by_hash
from ml.firewall.oracle import CappedLabelOracle


@dataclass(frozen=True)
class TAILHResult:
    """Output of TAIL_H certification across U_P and U_N strata."""

    certified: bool
    threshold: float
    tau_P: float
    tau_N: float
    tau_uni_P: float
    tau_uni_N: float
    tau_scan_P: float
    tau_scan_N: float
    hidden_pos_upper_P: int
    hidden_pos_upper_N: int
    queries_used: int
    reason: str = "ok"


@dataclass
class _StratumState:
    name: str
    work_ids: list[str]
    scores: np.ndarray
    anchor_indices: list[int]
    m_upper: int
    l_lower: int
    rho: int | None
    tau_uni: float
    verified_pos: set[int]
    queried: set[int]

    def tau_scan(self) -> float:
        if self.rho is None:
            return math.inf
        mask = np.ones(len(self.scores), dtype=bool)
        if self.verified_pos:
            mask[list(self.verified_pos)] = False
        remaining = self.scores[mask]
        if len(remaining) < self.rho:
            return math.inf
        sorted_desc = np.sort(remaining)[::-1]
        return float(sorted_desc[self.rho - 1])

    def tau_eff(self) -> float:
        return min(self.tau_uni, self.tau_scan())

    def hidden_pos_upper(self) -> int:
        return max(0, self.m_upper - len(self.verified_pos))


class TAILHAuditor:
    """Certifies frozen old-class Candidates with incomplete labels under beta cap."""

    def __init__(self, scan_batch_size: int = 16, max_scan_steps: int = 100) -> None:
        self.scan_batch_size = scan_batch_size
        self.max_scan_steps = max_scan_steps

    def audit(
        self,
        phase_id: int,
        topic_id: str,
        work_ids_P: list[str],
        scores_P: np.ndarray,
        work_ids_N: list[str],
        scores_N: np.ndarray,
        alpha: float,
        eta_C: float,
        beta: float,
        oracle: CappedLabelOracle,
    ) -> TAILHResult:
        """Run TAIL_H (Eq. 5-6) across U_P and U_N and return a valid threshold or +inf."""
        if len(work_ids_P) != len(scores_P) or len(work_ids_N) != len(scores_N):
            raise ValueError("work_ids length must match scores length in both strata")

        eps = eta_C / 6.0
        b = min(0.10, beta / 2.0)

        anchor_idx_P = [
            i
            for i, wid in enumerate(work_ids_P)
            if select_by_hash(SALT_TAILH_ANCHOR, b, wid, str(phase_id), topic_id, "P")
        ]
        anchor_idx_N = [
            i
            for i, wid in enumerate(work_ids_N)
            if select_by_hash(SALT_TAILH_ANCHOR, b, wid, str(phase_id), topic_id, "N")
        ]

        anchor_wids_P = [work_ids_P[i] for i in anchor_idx_P]
        anchor_wids_N = [work_ids_N[i] for i in anchor_idx_N]
        combined_anchors = anchor_wids_P + anchor_wids_N

        q_before = oracle.queries_used(phase_id, topic_id)
        if not combined_anchors or not oracle.can_afford_batch(phase_id, topic_id, combined_anchors):
            return TAILHResult(
                certified=False,
                threshold=math.inf,
                tau_P=math.inf,
                tau_N=math.inf,
                tau_uni_P=math.inf,
                tau_uni_N=math.inf,
                tau_scan_P=math.inf,
                tau_scan_N=math.inf,
                hidden_pos_upper_P=len(work_ids_P),
                hidden_pos_upper_N=len(work_ids_N),
                queries_used=0,
                reason="anchor_budget_exceeded" if combined_anchors else "empty_anchor",
            )

        labels_map = oracle.query_batch(phase_id, topic_id, combined_anchors)
        if labels_map is None:
            return TAILHResult(
                certified=False,
                threshold=math.inf,
                tau_P=math.inf,
                tau_N=math.inf,
                tau_uni_P=math.inf,
                tau_uni_N=math.inf,
                tau_scan_P=math.inf,
                tau_scan_N=math.inf,
                hidden_pos_upper_P=len(work_ids_P),
                hidden_pos_upper_N=len(work_ids_N),
                queries_used=0,
                reason="anchor_budget_exceeded",
            )

        state_P = self._init_stratum("P", work_ids_P, scores_P, anchor_idx_P, labels_map, alpha, eps)
        state_N = self._init_stratum("N", work_ids_N, scores_N, anchor_idx_N, labels_map, alpha, eps)

        # Adaptive scan loop (Theorem 1 allows stopping safely at any step after anchors)
        for _ in range(self.max_scan_steps):
            bottleneck = state_P if state_P.tau_eff() >= state_N.tau_eff() else state_N
            tau_scan = bottleneck.tau_scan()
            if not math.isfinite(tau_scan):
                break

            candidates = [
                i
                for i in range(len(bottleneck.scores))
                if i not in bottleneck.queried and float(bottleneck.scores[i]) >= tau_scan
            ]
            if not candidates:
                break

            candidates.sort(key=lambda idx: float(bottleneck.scores[idx]), reverse=True)
            rem_budget = oracle.remaining_budget(phase_id, topic_id)
            batch_indices = candidates[: min(self.scan_batch_size, max(rem_budget, 0))]
            if not batch_indices:
                # Try cached-only items if any exist, otherwise stop
                cached_indices = [
                    i for i in candidates if oracle.is_cached(bottleneck.work_ids[i], topic_id)
                ]
                if not cached_indices:
                    break
                batch_indices = cached_indices[: self.scan_batch_size]

            batch_wids = [bottleneck.work_ids[i] for i in batch_indices]
            batch_labels = oracle.query_batch(phase_id, topic_id, batch_wids)
            if batch_labels is None:
                break

            for idx in batch_indices:
                bottleneck.queried.add(idx)
                if batch_labels[bottleneck.work_ids[idx]] == 1:
                    bottleneck.verified_pos.add(idx)

        tau_P = state_P.tau_eff()
        tau_N = state_N.tau_eff()
        tau = max(tau_P, tau_N)
        q_after = oracle.queries_used(phase_id, topic_id)

        return TAILHResult(
            certified=math.isfinite(tau),
            threshold=tau,
            tau_P=tau_P,
            tau_N=tau_N,
            tau_uni_P=state_P.tau_uni,
            tau_uni_N=state_N.tau_uni,
            tau_scan_P=state_P.tau_scan(),
            tau_scan_N=state_N.tau_scan(),
            hidden_pos_upper_P=state_P.hidden_pos_upper(),
            hidden_pos_upper_N=state_N.hidden_pos_upper(),
            queries_used=q_after - q_before,
            reason="ok" if math.isfinite(tau) else "infeasible_sample_size",
        )

    @staticmethod
    def _init_stratum(
        name: str,
        work_ids: list[str],
        scores: np.ndarray,
        anchor_indices: list[int],
        labels_map: dict[str, int],
        alpha: float,
        eps: float,
    ) -> _StratumState:
        n = len(work_ids)
        m_anchor = len(anchor_indices)
        anchor_pos_idx = [i for i in anchor_indices if labels_map[work_ids[i]] == 1]
        anchor_neg_idx = [i for i in anchor_indices if labels_map[work_ids[i]] == 0]

        m_upper = hypergeom_upper_bound(n=n, m_anchor=m_anchor, k_pos=len(anchor_pos_idx), eps=eps)
        l_lower = max(0, n - m_upper)
        rho = np_rank(l_lower, alpha, eps)

        neg_scores = scores[anchor_neg_idx] if anchor_neg_idx else np.empty(0, dtype=np.float64)
        tau_uni = np_threshold(neg_scores, alpha, eps)

        return _StratumState(
            name=name,
            work_ids=work_ids,
            scores=np.asarray(scores, dtype=np.float64),
            anchor_indices=anchor_indices,
            m_upper=m_upper,
            l_lower=l_lower,
            rho=rho,
            tau_uni=tau_uni,
            verified_pos=set(anchor_pos_idx),
            queried=set(anchor_indices),
        )
