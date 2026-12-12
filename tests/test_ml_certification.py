"""Unit tests for Step 4: statistical bounds, error spending, TAIL_H, Held, FPR zone, and PACE."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.stats import binom, hypergeom

from ml.certification import (
    ErrorSpendingSchedule,
    HeldRecertifier,
    PACEEngine,
    TAILHAuditor,
    clopper_pearson_lower,
    clopper_pearson_upper,
    hypergeom_upper_bound,
    min_negatives_for_np,
    np_rank,
    np_threshold,
    select_zone_threshold,
)
from ml.firewall.oracle import CappedLabelOracle


def test_bounds_exactness_and_edge_cases() -> None:
    alpha, eps = 0.05, 1e-3
    n_min = min_negatives_for_np(alpha, eps)
    assert np_rank(n_min - 1, alpha, eps) is None
    r = np_rank(n_min, alpha, eps)
    assert r is not None
    assert binom.cdf(r - 1, n_min, alpha) <= eps
    if r < n_min:
        assert binom.cdf(r, n_min, alpha) > eps

    assert np_rank(0, alpha, eps) is None
    assert np_threshold(np.array([0.1, 0.2]), alpha, eps) == math.inf

    # Clopper-Pearson boundaries
    assert clopper_pearson_lower(0, 100, 0.05) == 0.0
    assert clopper_pearson_upper(100, 100, 0.05) == 1.0
    assert 0.0 < clopper_pearson_lower(100, 100, 0.05) < 1.0
    assert 0.0 < clopper_pearson_upper(0, 100, 0.05) < 1.0

    # Hypergeometric upper bound exactness
    n, m_anchor, k_pos, hg_eps = 1000, 50, 3, 0.01
    m_ub = hypergeom_upper_bound(n, m_anchor, k_pos, hg_eps)
    assert hypergeom.cdf(k_pos, n, m_ub, m_anchor) > hg_eps
    if m_ub < n - (m_anchor - k_pos):
        assert hypergeom.cdf(k_pos, n, m_ub + 1, m_anchor) <= hg_eps


def test_error_spending_lifetime_invariant() -> None:
    for rule in ("open", "registered"):
        sched = ErrorSpendingSchedule(delta=0.05, rule=rule, registered_milestones=4)
        k_attempts = 3
        total = sum(sched.current_attempt_budget(k) for k in range(1, k_attempts + 1))

        for q in range(1, 10):
            if rule == "registered":
                for j in range(4):
                    total += sched.old_slot_budget(k_attempts, q, slot_index=j, is_closing=False)
                total += sched.old_slot_budget(k_attempts, q, slot_index=None, is_closing=True)
            else:
                for j in range(6):
                    total += sched.old_slot_budget(k_attempts, q, slot_index=j, is_closing=False)
                total += sched.old_slot_budget(k_attempts, q, slot_index=None, is_closing=True)

        assert total <= sched.delta


def test_tail_h_adaptive_scan_reduces_threshold_and_respects_cap() -> None:
    rng = np.random.default_rng(123)
    n_P, n_N = 1500, 1500
    wids_P = [f"WP{i}" for i in range(n_P)]
    wids_N = [f"WN{i}" for i in range(n_N)]

    # First 80 items in each stratum are true positives with high scores
    y_P = np.zeros(n_P, dtype=np.int8)
    y_P[:80] = 1
    y_N = np.zeros(n_N, dtype=np.int8)
    y_N[:80] = 1

    scores_P = rng.normal(0.0, 1.0, size=n_P)
    scores_P[:80] = rng.normal(3.5, 0.3, size=80)
    scores_N = rng.normal(0.0, 1.0, size=n_N)
    scores_N[:80] = rng.normal(3.5, 0.3, size=80)

    gt = {wid: int(lbl) for wid, lbl in zip(wids_P + wids_N, np.concatenate([y_P, y_N]), strict=True)}
    oracle = CappedLabelOracle(beta=0.10, ground_truth={(w, "T1"): lbl for w, lbl in gt.items()})
    oracle.observe_items(phase_id=2, count=n_P + n_N)

    auditor = TAILHAuditor(scan_batch_size=16, max_scan_steps=20)
    res = auditor.audit(
        phase_id=2,
        topic_id="T1",
        work_ids_P=wids_P,
        scores_P=scores_P,
        work_ids_N=wids_N,
        scores_N=scores_N,
        alpha=0.10,
        eta_C=0.01,
        beta=0.10,
        oracle=oracle,
    )

    assert res.certified is True
    assert math.isfinite(res.threshold)
    # Adaptive scan removes top positives and lowers tau_scan below tau_uni
    assert res.tau_scan_P < res.tau_uni_P or res.tau_scan_N < res.tau_uni_N
    assert oracle.queries_used(2, "T1") <= oracle.hard_cap(2)

    # Tight budget just enough for anchors should still produce a valid threshold without exceeding cap
    oracle_tight = CappedLabelOracle(beta=0.055, ground_truth={(w, "T1"): lbl for w, lbl in gt.items()})
    oracle_tight.observe_items(phase_id=2, count=n_P + n_N)
    res_tight = auditor.audit(
        phase_id=2,
        topic_id="T1",
        work_ids_P=wids_P,
        scores_P=scores_P,
        work_ids_N=wids_N,
        scores_N=scores_N,
        alpha=0.10,
        eta_C=0.01,
        beta=0.055,
        oracle=oracle_tight,
    )
    assert oracle_tight.queries_used(2, "T1") <= oracle_tight.hard_cap(2)
    assert res_tight.certified is True


def test_held_recertification_pass_and_fail() -> None:
    rng = np.random.default_rng(77)
    n_P, n_N = 1000, 1000
    wids_P = [f"HP{i}" for i in range(n_P)]
    wids_N = [f"HN{i}" for i in range(n_N)]

    # Well-calibrated scores with threshold 2.0 (true FPR ~ 0.023 < alpha=0.10)
    scores_P = rng.normal(0.0, 1.0, size=n_P)
    scores_N = rng.normal(0.0, 1.0, size=n_N)
    gt = {(w, "T1"): 0 for w in wids_P + wids_N}

    oracle = CappedLabelOracle(beta=0.10, ground_truth=gt)
    oracle.observe_items(phase_id=2, count=n_P + n_N)

    recert = HeldRecertifier()
    ok = recert.recertify(
        phase_id=2,
        topic_id="T1",
        threshold_H=2.0,
        work_ids_P=wids_P,
        scores_P=scores_P,
        work_ids_N=wids_N,
        scores_N=scores_N,
        alpha=0.10,
        eta_H=0.01,
        beta=0.10,
        oracle=oracle,
    )
    assert ok.certified is True

    # Score inversion / drift: threshold 0.5 has FPR ~ 0.31 > alpha=0.10 -> must fail
    oracle_bad = CappedLabelOracle(beta=0.50, ground_truth=gt)
    oracle_bad.observe_items(phase_id=2, count=n_P + n_N)
    bad = recert.recertify(
        phase_id=2,
        topic_id="T1",
        threshold_H=0.5,
        work_ids_P=wids_P,
        scores_P=scores_P,
        work_ids_N=wids_N,
        scores_N=scores_N,
        alpha=0.10,
        eta_H=0.01,
        beta=0.10,
        oracle=oracle_bad,
    )
    assert bad.certified is False


def test_fpr_zone_and_pace_abstain_on_insufficient_samples() -> None:
    assert select_zone_threshold(tau_0=2.0, tau_alpha=1.5, delta_r=0.01, delta_f=0.001) == 2.0
    assert select_zone_threshold(tau_0=2.0, tau_alpha=1.5, delta_r=0.10, delta_f=0.01) == 1.5
    assert select_zone_threshold(tau_0=math.inf, tau_alpha=1.5, delta_r=0.0, delta_f=0.0) == 1.5

    pace = PACEEngine(alpha=0.10, alpha_0=0.05, delta=0.05, beta=0.10)

    # Insufficient sample size -> must return None (ABSTAIN)
    small_scores = np.zeros(20, dtype=np.float32)
    small_labels = np.zeros(20, dtype=np.int8)
    small_labels[:5] = 1
    cert_none = pace.certify_current_class(
        topic_id="T_NEW",
        phase_id=1,
        attempt_k=1,
        scores_P=small_scores,
        labels_P=small_labels,
        scores_N=small_scores,
        labels_N=small_labels,
    )
    assert cert_none is None

    # Sufficient sample size -> certified
    rng = np.random.default_rng(5)
    n_s = 300
    labels_P = np.zeros(n_s, dtype=np.int8)
    labels_P[:20] = 1
    labels_N = np.zeros(n_s, dtype=np.int8)
    labels_N[:20] = 1
    scores_P = rng.normal(0.0, 1.0, size=n_s)
    scores_P[:20] = 3.0
    scores_N = rng.normal(0.0, 1.0, size=n_s)
    scores_N[:20] = 3.0

    cert = pace.certify_current_class(
        topic_id="T_NEW",
        phase_id=1,
        attempt_k=1,
        scores_P=scores_P,
        labels_P=labels_P,
        scores_N=scores_N,
        labels_N=labels_N,
    )
    assert cert is not None
    assert cert.role == "CANDIDATE"
    assert math.isfinite(cert.threshold_tau)
    assert cert.recall_lower_bound > 0.5
