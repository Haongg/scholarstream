"""Finite-sample statistical bounds for Neyman-Pearson gating, Clopper-Pearson, and Hypergeometric."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta, binom, hypergeom


def min_negatives_for_np(alpha: float, eps: float) -> int:
    """Corollary 1(a): minimum negative sample size n_min(alpha, eps) for feasible NP rank."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps}")
    return math.ceil(math.log(1.0 / eps) / (-math.log(1.0 - alpha)))


def np_rank(n: int, alpha: float, eps: float) -> int | None:
    """Eq. (3): largest r in {1..n} with P(Bin(n, alpha) <= r - 1) <= eps, or None if infeasible."""
    if n <= 0 or (1.0 - alpha) ** n > eps:
        return None

    lo, hi, best = 1, n, None
    while lo <= hi:
        mid = (lo + hi) // 2
        if float(binom.cdf(mid - 1, n, alpha)) <= eps:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def np_threshold(neg_scores: np.ndarray, alpha: float, eps: float) -> float:
    """Return the r_eps(n)-th largest negative score, or +inf if infeasible."""
    scores = np.asarray(neg_scores, dtype=np.float64)
    r = np_rank(len(scores), alpha, eps)
    if r is None:
        return math.inf
    sorted_desc = np.sort(scores)[::-1]
    return float(sorted_desc[r - 1])


def clopper_pearson_lower(k: int, n: int, eps: float) -> float:
    """One-sided (1 - eps) Clopper-Pearson lower confidence bound for Binomial proportion."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return float(eps ** (1.0 / n))
    return float(beta.ppf(eps, k, n - k + 1))


def clopper_pearson_upper(k: int, n: int, eps: float) -> float:
    """One-sided (1 - eps) Clopper-Pearson upper confidence bound for Binomial proportion."""
    if n <= 0 or k >= n:
        return 1.0
    if k <= 0:
        return float(1.0 - eps ** (1.0 / n))
    return float(beta.ppf(1.0 - eps, k + 1, n - k))


def hypergeom_upper_bound(n: int, m_anchor: int, k_pos: int, eps: float) -> int:
    """Largest M in [k_pos, n - (m_anchor - k_pos)] with P(HyperGeom(n, M, m_anchor) <= k_pos) > eps."""
    if n <= 0:
        return 0
    if m_anchor <= 0:
        return n
    lo = k_pos
    hi = n - (m_anchor - k_pos)
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if float(hypergeom.cdf(k_pos, n, mid, m_anchor)) > eps:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
