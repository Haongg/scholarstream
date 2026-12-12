"""Unit tests for Step 2: hashing, TopicSchedule, DataFirewall, stratification, and CappedLabelOracle."""

from __future__ import annotations

import polars as pl
import pytest

np = pytest.importorskip("numpy")

from ml.firewall.hashing import (
    SALT_CURRENT_EXAM,
    SALT_HELD_RECHECK,
    SALT_TAILH_ANCHOR,
    deterministic_unit_hash,
    select_by_hash,
)
from ml.firewall.oracle import CappedLabelOracle
from ml.firewall.stream import (
    DataFirewall,
    TopicSchedule,
    build_topic_schedule,
    iter_phase_rounds,
    stratify_by_current_labels,
)


def test_deterministic_unit_hash_properties() -> None:
    u1 = deterministic_unit_hash(SALT_CURRENT_EXAM, "W123", "1")
    u2 = deterministic_unit_hash(SALT_CURRENT_EXAM, "W123", "1")
    assert u1 == u2
    assert 0.0 <= u1 < 1.0

    # Independent salts produce independent hashes
    u_anchor = deterministic_unit_hash(SALT_TAILH_ANCHOR, "W123", "1")
    u_held = deterministic_unit_hash(SALT_HELD_RECHECK, "W123", "1")
    assert len({u1, u_anchor, u_held}) == 3

    assert select_by_hash(SALT_TAILH_ANCHOR, 0.0, "W1") is False
    assert select_by_hash(SALT_TAILH_ANCHOR, 1.0, "W1") is True


def test_build_topic_schedule_excludes_removed_and_out_of_scope() -> None:
    dim_topics = pl.DataFrame(
        {
            "topic_id": ["T1", "T2", "T3", "T_MOVED", "T_PHYS"],
            "field_id": ["17", "17", "17", "17", "31"],
        }
    )
    rows = (
        [("W" + str(i), "T1") for i in range(60)]
        + [("W" + str(i), "T2") for i in range(55)]
        + [("W" + str(i), "T3") for i in range(50)]
        + [("W" + str(i), "T_MOVED") for i in range(80)]
        + [("W" + str(i), "T_PHYS") for i in range(90)]
    )
    fact_work_topics = pl.DataFrame(rows, schema=["work_id", "topic_id"], orient="row")

    schedule = build_topic_schedule(
        fact_work_topics=fact_work_topics,
        dim_topics=dim_topics,
        removed_topics=["T_MOVED"],
        base_count=2,
        step_count=1,
        min_topic_works=50,
    )
    assert schedule.phases == (("T1", "T2"), ("T3",))
    assert schedule.current_topics(1) == ("T1", "T2")
    assert schedule.old_topics(1) == ()
    assert schedule.current_topics(2) == ("T3",)
    assert schedule.old_topics(2) == ("T1", "T2")
    assert schedule.seen_topics(2) == ("T1", "T2", "T3")
    assert schedule.intro_phase("T3") == 2


def test_data_firewall_zero_leakage_and_disjoint_attempts() -> None:
    schedule = TopicSchedule(phases=(("T1", "T2"), ("T3",)))
    work_ids = [f"W{i}" for i in range(200)]
    embeddings = np.arange(200 * 8, dtype=np.float32).reshape(200, 8)
    gt = {(wid, "T1"): int(i % 4 == 0) for i, wid in enumerate(work_ids)}
    gt.update({(wid, "T2"): int(i % 5 == 0) for i, wid in enumerate(work_ids)})
    gt.update({(wid, "T3"): int(i % 3 == 0) for i, wid in enumerate(work_ids)})

    firewall = DataFirewall(exam_fraction=0.30)

    # Phase 1, Round 1
    rounds_p1 = list(iter_phase_rounds(1, work_ids[:100], embeddings[:100], gt, schedule, round_size=100))
    assert len(rounds_p1) == 1
    assert set(rounds_p1[0].y_current.keys()) == {"T1", "T2"}  # T3 not in phase 1

    learn1 = firewall.route_round(rounds_p1[0])
    assert firewall.learning_ids.isdisjoint(firewall.open_exam_ids)
    assert len(learn1.work_ids) + len(firewall.open_exam_ids) == 100

    # Attempt k=1 for T1
    exam_wids_k1, _, _ = firewall.consume_exam_items(phase_id=1, topic_id="T1")
    assert len(exam_wids_k1) > 0
    assert set(exam_wids_k1).isdisjoint(firewall.learning_ids)

    # Phase 1, Round 2 arrives
    rounds_p1_r2 = list(iter_phase_rounds(1, work_ids[100:], embeddings[100:], gt, schedule, round_size=100))
    learn2 = firewall.route_round(rounds_p1_r2[0])
    assert set(learn2.work_ids).isdisjoint(firewall.open_exam_ids)

    # Attempt k=2 for T1 must be 100% disjoint from k=1
    exam_wids_k2, _, _ = firewall.consume_exam_items(phase_id=1, topic_id="T1")
    assert len(exam_wids_k2) > 0
    assert set(exam_wids_k1).isdisjoint(set(exam_wids_k2))
    assert set(exam_wids_k2).isdisjoint(firewall.learning_ids)

    # T2 consumes its exam items -> now items consumed by both T1 & T2 can be released to Working
    firewall.consume_exam_items(phase_id=1, topic_id="T2")
    released = firewall.release_closed_exam_items(phase_id=1, current_topics=("T1", "T2"))
    assert len(released.work_ids) > 0
    assert firewall.learning_ids.isdisjoint(firewall.open_exam_ids)

    # Phase 2 masks old-class labels (T1, T2) in RoundBatch
    rounds_p2 = list(iter_phase_rounds(2, work_ids[:50], embeddings[:50], gt, schedule, round_size=50))
    assert set(rounds_p2[0].y_current.keys()) == {"T3"}


def test_stratify_by_current_labels_partition() -> None:
    y_curr = {
        "T3": np.array([1, 0, 0, 1, 0], dtype=np.int8),
        "T4": np.array([0, 0, 1, 0, 0], dtype=np.int8),
    }
    u_p, u_n = stratify_by_current_labels(y_curr, n_items=5)
    assert not np.any(u_p & u_n)
    assert np.all(u_p | u_n)
    assert u_p.tolist() == [True, False, True, True, False]
    assert u_n.tolist() == [False, True, False, False, True]


def test_capped_label_oracle_hard_cap_and_free_cache() -> None:
    gt = {("W1", "T1"): 1, ("W2", "T1"): 0, ("W3", "T1"): 1, ("W1", "T2"): 0}
    oracle = CappedLabelOracle(beta=0.10, ground_truth=gt)
    oracle.observe_items(phase_id=2, count=25)  # floor(0.10 * 25) = 2

    assert oracle.hard_cap(2) == 2
    assert oracle.remaining_budget(2, "T1") == 2

    # Oversized batch of 3 uncached items must be rejected atomically
    assert oracle.can_afford_batch(2, "T1", ["W1", "W2", "W3"]) is False
    assert oracle.query_batch(2, "T1", ["W1", "W2", "W3"]) is None
    assert oracle.queries_used(2, "T1") == 0
    assert not oracle.is_cached("W1", "T1")

    # Affordable batch of 2 items succeeds
    res = oracle.query_batch(2, "T1", ["W1", "W2"])
    assert res == {"W1": 1, "W2": 0}
    assert oracle.queries_used(2, "T1") == 2
    assert oracle.remaining_budget(2, "T1") == 0

    # Re-querying cached items costs 0 extra queries
    assert oracle.can_afford_batch(2, "T1", ["W1", "W2"]) is True
    assert oracle.query_batch(2, "T1", ["W1", "W2"]) == {"W1": 1, "W2": 0}
    assert oracle.queries_used(2, "T1") == 2

    # Budget is independent per topic
    assert oracle.remaining_budget(2, "T2") == 2
    assert oracle.query_batch(2, "T2", ["W1"]) == {"W1": 0}
    assert oracle.queries_used(2, "T2") == 1
