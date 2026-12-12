"""Lifetime error-spending schedule (Eq. 4) for PACE."""

from __future__ import annotations

from collections import defaultdict


class ErrorSpendingSchedule:
    """Allocates per-class error budget delta across intro attempts and future phases."""

    def __init__(
        self,
        delta: float = 0.05,
        rule: str = "open",
        registered_milestones: int = 0,
    ) -> None:
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if rule not in ("open", "registered"):
            raise ValueError(f"rule must be 'open' or 'registered', got {rule!r}")
        if registered_milestones < 0:
            raise ValueError(f"registered_milestones must be >= 0, got {registered_milestones}")

        self.delta = float(delta)
        self.rule = rule
        self.registered_milestones = int(registered_milestones)
        self._spent_by_topic: dict[str, float] = defaultdict(float)

    def current_attempt_budget(self, attempt_k: int) -> float:
        """Return eta_k = delta / (k * (k + 1)) for current-class attempt k >= 1."""
        if attempt_k < 1:
            raise ValueError(f"attempt_k must be >= 1, got {attempt_k}")
        return self.delta / (attempt_k * (attempt_k + 1))

    def old_phase_reserve(self, k_current_attempts: int) -> float:
        """Return remaining budget delta / (K + 1) reserved for all future phases."""
        if k_current_attempts < 0:
            raise ValueError(f"k_current_attempts must be >= 0, got {k_current_attempts}")
        return self.delta / (k_current_attempts + 1)

    def slot_weight(self, slot_index: int | None = None, is_closing: bool = False) -> float:
        """Return w_p(j) under 'registered' or 'open' rule (sum_j w_p(j) <= 1)."""
        if self.rule == "registered":
            return 1.0 / (self.registered_milestones + 1)
        if is_closing:
            return 0.5
        if slot_index is None or slot_index < 0:
            raise ValueError(f"slot_index must be >= 0 for non-closing open slot, got {slot_index}")
        return 1.0 / (2.0 * (slot_index + 1) * (slot_index + 2))

    def old_slot_budget(
        self,
        k_current_attempts: int,
        age_q: int,
        slot_index: int | None = None,
        is_closing: bool = False,
    ) -> float:
        """Return eta_{q, j} for class age q >= 1 and slot j."""
        if age_q < 1:
            raise ValueError(f"age_q must be >= 1, got {age_q}")
        reserve = self.old_phase_reserve(k_current_attempts)
        phase_share = reserve / (age_q * (age_q + 1))
        return phase_share * self.slot_weight(slot_index=slot_index, is_closing=is_closing)

    def record_spend(self, topic_id: str, eta: float) -> float:
        """Record spent error budget and enforce lifetime bound <= delta."""
        if eta < 0.0:
            raise ValueError(f"eta must be non-negative, got {eta}")
        new_total = self._spent_by_topic[topic_id] + eta
        if new_total > self.delta + 1e-12:
            raise RuntimeError(
                f"Error budget exceeded for {topic_id}: {new_total} > delta={self.delta}"
            )
        self._spent_by_topic[topic_id] = new_total
        return new_total

    def spent(self, topic_id: str) -> float:
        return self._spent_by_topic[topic_id]
