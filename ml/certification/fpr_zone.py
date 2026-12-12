"""Optional FPR Zone Gate (tau_0 vs tau_alpha) without extra error-budget cost."""

from __future__ import annotations

import math


def select_zone_threshold(
    tau_0: float,
    tau_alpha: float,
    delta_r: float,
    delta_f: float,
) -> float:
    """Prefer stricter tau_0 unless relaxing to tau_alpha yields >5x FPR gain and >=0.02 recall."""
    if not math.isfinite(tau_alpha):
        return math.inf
    if math.isfinite(tau_0):
        if delta_r > 5.0 * delta_f and delta_r >= 0.02:
            return max(tau_alpha, min(tau_0, tau_alpha))
        return tau_0
    return tau_alpha
