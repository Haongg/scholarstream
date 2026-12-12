"""Topic schedule, partial-label round streaming, U_P/U_N stratification, and Data Firewall."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from ml.firewall.hashing import SALT_CURRENT_EXAM, deterministic_unit_hash


@dataclass(frozen=True)
class TopicSchedule:
    """Sequential phase-to-topic assignment with removed-topic tracking."""

    phases: tuple[tuple[str, ...], ...]
    removed_topics: tuple[str, ...] = ()
    dataset_version: str = "v1"

    def __post_init__(self) -> None:
        if not self.phases:
            raise ValueError("TopicSchedule must contain at least one phase")
        seen: set[str] = set()
        for phase in self.phases:
            for tid in phase:
                if tid in seen:
                    raise ValueError(f"Duplicate topic_id {tid!r} across phases")
                seen.add(tid)

    @property
    def num_phases(self) -> int:
        return len(self.phases)

    def current_topics(self, phase_id: int) -> tuple[str, ...]:
        """Return C_p (new topics introduced in 1-indexed phase_id)."""
        self._validate_phase_id(phase_id)
        return self.phases[phase_id - 1]

    def old_topics(self, phase_id: int) -> tuple[str, ...]:
        """Return C_{<p} (topics introduced before 1-indexed phase_id)."""
        self._validate_phase_id(phase_id)
        out: list[str] = []
        for idx in range(phase_id - 1):
            out.extend(self.phases[idx])
        return tuple(out)

    def seen_topics(self, phase_id: int) -> tuple[str, ...]:
        """Return all topics introduced up to and including phase_id."""
        self._validate_phase_id(phase_id)
        out: list[str] = []
        for idx in range(phase_id):
            out.extend(self.phases[idx])
        return tuple(out)

    def intro_phase(self, topic_id: str) -> int:
        """Return the 1-indexed phase_id where topic_id was introduced."""
        for idx, phase in enumerate(self.phases, start=1):
            if topic_id in phase:
                return idx
        raise KeyError(f"Unknown topic_id: {topic_id!r}")

    def _validate_phase_id(self, phase_id: int) -> None:
        if not (1 <= phase_id <= len(self.phases)):
            raise ValueError(f"phase_id must be in 1..{len(self.phases)}, got {phase_id}")


def build_topic_schedule(
    fact_work_topics: pl.DataFrame,
    dim_topics: pl.DataFrame,
    removed_topics: Sequence[str] = (),
    base_count: int = 20,
    step_count: int = 10,
    min_topic_works: int = 50,
    scope_field_id: str = "17",
    dataset_version: str = "v1",
) -> TopicSchedule:
    """Build a sequential TopicSchedule from Gold tables excluding out-of-scope/removed topics."""
    removed_set = set(removed_topics)
    in_scope = dim_topics.filter(
        (pl.col("field_id").cast(pl.String) == scope_field_id)
        & (~pl.col("topic_id").is_in(list(removed_set)))
    ).select("topic_id")

    counts = (
        fact_work_topics.join(in_scope, on="topic_id", how="inner")
        .group_by("topic_id")
        .agg(pl.len().alias("work_count"))
        .filter(pl.col("work_count") >= min_topic_works)
        .sort(["work_count", "topic_id"], descending=[True, False])
    )

    ordered_topics = counts["topic_id"].to_list()
    if not ordered_topics:
        raise ValueError("No topics satisfy min_topic_works and scope criteria")

    phases: list[tuple[str, ...]] = [tuple(ordered_topics[:base_count])]
    cursor = base_count
    while cursor < len(ordered_topics):
        phases.append(tuple(ordered_topics[cursor : cursor + step_count]))
        cursor += step_count

    return TopicSchedule(
        phases=tuple(phases),
        removed_topics=tuple(sorted(removed_set)),
        dataset_version=dataset_version,
    )


@dataclass(frozen=True)
class RoundBatch:
    """One round of works with only current-phase labels exposed (old labels masked)."""

    phase_id: int
    round_id: int
    work_ids: list[str]
    embeddings: np.ndarray
    y_current: dict[str, np.ndarray]


def stratify_by_current_labels(
    y_current: dict[str, np.ndarray],
    n_items: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition items into U_P (>=1 positive in C_p) and U_N (no positives in C_p)."""
    if n_items == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty

    if not y_current:
        u_p = np.zeros(n_items, dtype=bool)
        return u_p, np.ones(n_items, dtype=bool)

    any_pos = np.zeros(n_items, dtype=bool)
    for labels in y_current.values():
        any_pos |= np.asarray(labels, dtype=bool)
    return any_pos, ~any_pos


def iter_phase_rounds(
    phase_id: int,
    work_ids: Sequence[str],
    embeddings: np.ndarray,
    ground_truth_labels: dict[tuple[str, str], int],
    schedule: TopicSchedule,
    round_size: int = 1000,
) -> Iterator[RoundBatch]:
    """Yield RoundBatches for `phase_id` with old-class labels strictly masked."""
    if round_size <= 0:
        raise ValueError(f"round_size must be positive, got {round_size}")
    if len(work_ids) != embeddings.shape[0]:
        raise ValueError("work_ids length must match embeddings row count")

    curr_topics = schedule.current_topics(phase_id)
    n_total = len(work_ids)
    for round_idx, start in enumerate(range(0, n_total, round_size), start=1):
        end = min(start + round_size, n_total)
        batch_wids = list(work_ids[start:end])
        batch_emb = embeddings[start:end]
        y_curr = {
            tid: np.array([ground_truth_labels.get((wid, tid), 0) for wid in batch_wids], dtype=np.int8)
            for tid in curr_topics
        }
        yield RoundBatch(
            phase_id=phase_id,
            round_id=round_idx,
            work_ids=batch_wids,
            embeddings=batch_emb,
            y_current=y_curr,
        )


@dataclass
class _ExamItem:
    work_id: str
    embedding: np.ndarray
    labels: dict[str, int]


@dataclass
class LearningSplit:
    """Training items safe for WorkingLearner (disjoint from all open exams)."""

    work_ids: list[str]
    embeddings: np.ndarray
    y_current: dict[str, np.ndarray]


class DataFirewall:
    """Enforces strict separation between Working learning splits and open Exam pools."""

    def __init__(self, exam_fraction: float = 0.25) -> None:
        if not (0.0 < exam_fraction < 1.0):
            raise ValueError(f"exam_fraction must be in (0, 1), got {exam_fraction}")
        self.exam_fraction = exam_fraction
        # phase_id -> work_id -> _ExamItem (held out from Working until released)
        self._exam_pool: dict[int, dict[str, _ExamItem]] = defaultdict(dict)
        # (phase_id, topic_id) -> set of work_ids already consumed by an exam attempt
        self._consumed_by_topic: dict[tuple[int, str], set[str]] = defaultdict(set)
        # work_ids already sent to Working learning split
        self._learning_ids: set[str] = set()
        # work_ids currently held in any open exam pool
        self._open_exam_ids: set[str] = set()

    def route_round(self, batch: RoundBatch) -> LearningSplit:
        """Split an incoming RoundBatch into a Working LearningSplit and held-out Exam items."""
        learn_indices: list[int] = []
        learn_wids: list[str] = []
        phase_pool = self._exam_pool[batch.phase_id]

        for idx, wid in enumerate(batch.work_ids):
            u = deterministic_unit_hash(SALT_CURRENT_EXAM, wid, str(batch.phase_id))
            if u < self.exam_fraction:
                if wid in self._learning_ids:
                    raise RuntimeError(f"Firewall violation: {wid} already in learning split")
                phase_pool[wid] = _ExamItem(
                    work_id=wid,
                    embedding=batch.embeddings[idx],
                    labels={tid: int(arr[idx]) for tid, arr in batch.y_current.items()},
                )
                self._open_exam_ids.add(wid)
            else:
                if wid in self._open_exam_ids:
                    raise RuntimeError(f"Firewall violation: {wid} currently in open exam")
                learn_indices.append(idx)
                learn_wids.append(wid)
                self._learning_ids.add(wid)

        if not learn_indices:
            dim = batch.embeddings.shape[1] if batch.embeddings.ndim == 2 else 0
            return LearningSplit(
                work_ids=[],
                embeddings=np.empty((0, dim), dtype=batch.embeddings.dtype),
                y_current={tid: np.empty(0, dtype=np.int8) for tid in batch.y_current},
            )

        idx_arr = np.array(learn_indices, dtype=np.intp)
        return LearningSplit(
            work_ids=learn_wids,
            embeddings=batch.embeddings[idx_arr],
            y_current={tid: arr[idx_arr] for tid, arr in batch.y_current.items()},
        )

    def available_exam_counts(self, phase_id: int, topic_id: str) -> tuple[int, int]:
        """Return (n_neg, n_pos) of unused fresh exam items for (phase_id, topic_id).

        Only inspects label counts (never scores), preserving Assumption 1.
        """
        consumed = self._consumed_by_topic[(phase_id, topic_id)]
        n_pos = 0
        n_neg = 0
        for wid, item in self._exam_pool[phase_id].items():
            if wid in consumed:
                continue
            if item.labels.get(topic_id, 0) == 1:
                n_pos += 1
            else:
                n_neg += 1
        return n_neg, n_pos

    def consume_exam_items(
        self,
        phase_id: int,
        topic_id: str,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Pop all unused fresh exam items for (phase_id, topic_id) and mark them consumed.

        Guarantees disjointness across attempts k = 1, 2, ... of the same topic_id.
        """
        consumed = self._consumed_by_topic[(phase_id, topic_id)]
        items = [
            item
            for wid, item in self._exam_pool[phase_id].items()
            if wid not in consumed
        ]
        if not items:
            return [], np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int8)

        wids = [item.work_id for item in items]
        consumed.update(wids)
        embs = np.stack([item.embedding for item in items]).astype(np.float32, copy=False)
        labels = np.array([item.labels.get(topic_id, 0) for item in items], dtype=np.int8)
        return wids, embs, labels

    def release_closed_exam_items(
        self,
        phase_id: int,
        current_topics: Sequence[str],
    ) -> LearningSplit:
        """Release exam items consumed by ALL `current_topics` into Working's learning split."""
        phase_pool = self._exam_pool[phase_id]
        if not phase_pool or not current_topics:
            return LearningSplit([], np.empty((0, 0), dtype=np.float32), {})

        releasable: list[_ExamItem] = []
        for wid, item in list(phase_pool.items()):
            if all(wid in self._consumed_by_topic[(phase_id, tid)] for tid in current_topics):
                releasable.append(item)
                del phase_pool[wid]
                self._open_exam_ids.discard(wid)
                self._learning_ids.add(wid)

        if not releasable:
            return LearningSplit([], np.empty((0, 0), dtype=np.float32), {})

        wids = [item.work_id for item in releasable]
        embs = np.stack([item.embedding for item in releasable]).astype(np.float32, copy=False)
        y_curr = {
            tid: np.array([item.labels.get(tid, 0) for item in releasable], dtype=np.int8)
            for tid in current_topics
        }
        return LearningSplit(work_ids=wids, embeddings=embs, y_current=y_curr)

    @property
    def learning_ids(self) -> frozenset[str]:
        return frozenset(self._learning_ids)

    @property
    def open_exam_ids(self) -> frozenset[str]:
        return frozenset(self._open_exam_ids)
