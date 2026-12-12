"""Hard-capped label oracle enforcing Q_{c,p,t} <= floor(beta * N_{p,t}) at all times."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence


class CappedLabelOracle:
    """Oracle for old-class labels with per-(phase, topic) hard query caps and free caching."""

    def __init__(
        self,
        beta: float,
        ground_truth: Mapping[tuple[str, str], int] | Callable[[str, str], int],
    ) -> None:
        if not (0.0 < beta <= 1.0):
            raise ValueError(f"beta must be in (0, 1], got {beta}")
        self.beta = beta
        self._ground_truth = ground_truth
        self._n_observed: dict[int, int] = defaultdict(int)
        self._queries_used: dict[tuple[int, str], int] = defaultdict(int)
        self._cache: dict[tuple[str, str], int] = {}

    def observe_items(self, phase_id: int, count: int) -> None:
        """Advance N_{p,t} by `count` observed items in `phase_id`."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        self._n_observed[phase_id] += count

    def n_observed(self, phase_id: int) -> int:
        return self._n_observed[phase_id]

    def hard_cap(self, phase_id: int) -> int:
        """Return floor(beta * N_{p,t}) for `phase_id`."""
        return math.floor(self.beta * self._n_observed[phase_id])

    def queries_used(self, phase_id: int, topic_id: str) -> int:
        return self._queries_used[(phase_id, topic_id)]

    def remaining_budget(self, phase_id: int, topic_id: str) -> int:
        return max(0, self.hard_cap(phase_id) - self._queries_used[(phase_id, topic_id)])

    def _uncached_work_ids(self, topic_id: str, work_ids: Sequence[str]) -> list[str]:
        seen: set[str] = set()
        uncached: list[str] = []
        for wid in work_ids:
            if wid in seen:
                continue
            seen.add(wid)
            if (wid, topic_id) not in self._cache:
                uncached.append(wid)
        return uncached

    def can_afford_batch(self, phase_id: int, topic_id: str, work_ids: Sequence[str]) -> bool:
        """Check whether querying all uncached `work_ids` fits within the remaining hard cap."""
        new_queries = len(self._uncached_work_ids(topic_id, work_ids))
        return new_queries <= self.remaining_budget(phase_id, topic_id)

    def _lookup(self, work_id: str, topic_id: str) -> int:
        if callable(self._ground_truth):
            return int(self._ground_truth(work_id, topic_id))
        return int(self._ground_truth.get((work_id, topic_id), 0))

    def query_batch(
        self,
        phase_id: int,
        topic_id: str,
        work_ids: Sequence[str],
    ) -> dict[str, int] | None:
        """All-or-nothing batch query. Returns None if budget would be exceeded."""
        uncached = self._uncached_work_ids(topic_id, work_ids)
        if len(uncached) > self.remaining_budget(phase_id, topic_id):
            return None

        for wid in uncached:
            self._cache[(wid, topic_id)] = self._lookup(wid, topic_id)
        self._queries_used[(phase_id, topic_id)] += len(uncached)

        return {wid: self._cache[(wid, topic_id)] for wid in work_ids}

    def is_cached(self, work_id: str, topic_id: str) -> bool:
        return (work_id, topic_id) in self._cache
