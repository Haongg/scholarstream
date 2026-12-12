"""Synthetic finite-sample stress test reproducing Table 2 of the VIGIL paper."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ml.certification.bounds import clopper_pearson_lower
from ml.certification.tail_h import TAILHAuditor
from ml.firewall.oracle import CappedLabelOracle


@dataclass(frozen=True)
class StressTestConfigResult:
    """Empirical violation rate for one (n_exam, pos_rate, eta, score_inversion) configuration."""

    n_exam: int
    pos_rate: float
    eta: float
    score_inversion: bool
    n_trials: int
    violations: int
    empirical_rate: float
    ci_lower_95: float
    flagged: bool


def run_finite_sample_stress_test(
    n_exams: tuple[int, ...] = (600, 1500),
    pos_rates: tuple[float, ...] = (0.02, 0.10, 0.30),
    etas: tuple[float, ...] = (0.05, 0.01),
    inversions: tuple[bool, ...] = (False, True),
    alpha: float = 0.10,
    beta: float = 0.10,
    n_trials: int = 200,
    seed: int = 42,
) -> list[StressTestConfigResult]:
    """Verify TAIL_H finite-sample FPR validity across 2 strata and score inversion."""
    rng = np.random.default_rng(seed)
    auditor = TAILHAuditor(scan_batch_size=16, max_scan_steps=10)
    results: list[StressTestConfigResult] = []

    for n_exam in n_exams:
        n_half = n_exam // 2
        wids_P = [f"SP{i}" for i in range(n_half)]
        wids_N = [f"SN{i}" for i in range(n_half)]

        for pos_rate in pos_rates:
            for eta in etas:
                for inv in inversions:
                    violations = 0
                    for trial in range(n_trials):
                        y_P = (rng.random(n_half) < pos_rate).astype(np.int8)
                        y_N = (rng.random(n_half) < pos_rate).astype(np.int8)
                        neg_mean = 0.0
                        pos_mean = -1.5 if inv else 2.0

                        scores_P = np.where(
                            y_P == 1,
                            rng.normal(pos_mean, 1.0, size=n_half),
                            rng.normal(neg_mean, 1.0, size=n_half),
                        )
                        scores_N = np.where(
                            y_N == 1,
                            rng.normal(pos_mean, 1.0, size=n_half),
                            rng.normal(neg_mean, 1.0, size=n_half),
                        )

                        gt = {
                            (w, "T_STRESS"): int(lbl)
                            for w, lbl in zip(wids_P + wids_N, np.concatenate([y_P, y_N]), strict=True)
                        }
                        oracle = CappedLabelOracle(beta=beta, ground_truth=gt)
                        oracle.observe_items(phase_id=trial + 1, count=n_exam)

                        res = auditor.audit(
                            phase_id=trial + 1,
                            topic_id="T_STRESS",
                            work_ids_P=wids_P,
                            scores_P=scores_P,
                            work_ids_N=wids_N,
                            scores_N=scores_N,
                            alpha=alpha,
                            eta_C=eta,
                            beta=beta,
                            oracle=oracle,
                        )
                        if res.certified:
                            # Exact population FPR under N(0, 1) negative law: 1 - Phi(tau)
                            pop_fpr = 0.5 * math.erfc(res.threshold / math.sqrt(2.0))
                            if pop_fpr > alpha:
                                violations += 1

                    ci_low = clopper_pearson_lower(violations, n_trials, 0.05)
                    results.append(
                        StressTestConfigResult(
                            n_exam=n_exam,
                            pos_rate=pos_rate,
                            eta=eta,
                            score_inversion=inv,
                            n_trials=n_trials,
                            violations=violations,
                            empirical_rate=violations / n_trials,
                            ci_lower_95=ci_low,
                            flagged=ci_low > eta,
                        )
                    )
    return results
