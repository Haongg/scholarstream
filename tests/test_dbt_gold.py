"""Build gold with the real dbt project from a small silver lake on disk, and check numbers.

dbt's own tests check invariants; these also pin down values. The sample silver goes through
the real transform and the quality gate's checks, so it cannot drift from real silver.

dbt runs from its own environment: DBT_BIN, default .venv-dbt/bin/dbt. Without it the test is
skipped, unless REQUIRE_DBT is set (CI's dbt job). DBT_PROJECT_DIR points at another copy of
the project.
"""

from pathlib import Path

import polars as pl
import pytest

from tests.conftest import WEEK_1, WEEK_2, WEEK_3, fetched_at


def read(gold: Path, table: str) -> pl.DataFrame:
    return pl.read_parquet(gold / f"{table}.parquet")


def trend(gold: Path, topic_id: str) -> list[dict]:
    mart = read(gold, "mart_topic_trends")
    return mart.filter(pl.col("topic_id") == topic_id).sort("week_start").to_dicts()


def column(rows: list[dict], name: str) -> list:
    return [row[name] for row in rows]


def test_unchecked_day_stays_out_of_gold(gold):
    works = read(gold, "dim_works")

    assert "W99" not in works["work_id"].to_list()
    assert works.height == 17


def test_author_slot_without_id_is_kept(gold):
    slots = read(gold, "fact_work_authors").filter(pl.col("work_id") == "W1").sort("author_order")

    assert slots["author_id"].to_list() == ["A1", None]


def test_mart_keeps_only_in_scope_topics_and_is_dense(gold):
    mart = read(gold, "mart_topic_trends")

    assert sorted(mart["topic_id"].unique().to_list()) == ["T1", "T2", "T3", "T4"]  # not T9 (Physics)
    assert mart.height == 4 * 3
    assert column(trend(gold, "T1"), "week_start") == [WEEK_1, WEEK_2, WEEK_3]


def test_mart_counts_only_research_types(gold):
    stable = trend(gold, "T2")

    assert column(stable, "works") == [2, 7, 1]
    assert column(stable, "works_all_types") == [3, 7, 1]  # week 1 has one software work
    assert column(stable, "week_works") == [3, 7, 5]


def test_mart_shares_and_changes(gold):
    moved = trend(gold, "T1")

    assert column(moved, "works") == [1, 0, 2]
    assert column(moved, "share") == pytest.approx([1 / 3, 0, 2 / 5])
    assert moved[0]["share_prev_week"] is None and moved[0]["share_change_pp"] is None
    assert column(moved[1:], "share_prev_week") == pytest.approx([1 / 3, 0])
    assert column(moved[1:], "share_change_pp") == pytest.approx([-100 / 3, 40])


def test_mart_flags(gold):
    moved, stable = trend(gold, "T1"), trend(gold, "T2")

    assert column(moved, "days_in_gold") == [2, 7, 2]  # the unchecked day is not counted
    assert column(moved, "is_complete_week") == [False, True, False]
    assert column(moved, "is_first_week") == [True, False, False]
    assert column(moved, "hierarchy_changed") == [True] * 3
    assert column(stable, "hierarchy_changed") == [False] * 3
    # The newest hierarchy applies to the whole history.
    assert column(moved, "subfield_name") == ["Hardware and Architecture"] * 3


def subfield_trend(gold: Path, subfield_id: str) -> list[dict]:
    mart = read(gold, "mart_subfield_trends")
    return mart.filter(pl.col("subfield_id") == subfield_id).sort("week_start").to_dicts()


def test_subfield_mart_rolls_up_under_the_current_hierarchy(gold):
    mart = read(gold, "mart_subfield_trends")
    ai, vision, hardware = (subfield_trend(gold, i) for i in ("1702", "1707", "1708"))

    assert sorted(mart["subfield_id"].unique().to_list()) == ["1702", "1707", "1708"]
    assert mart.height == 3 * 3
    assert column(vision, "works") == [2, 7, 2]  # T2 + T4
    assert column(vision, "works_all_types") == [3, 7, 2]
    # T1 was filed under AI in week 1; the whole history follows it to Hardware.
    assert column(hardware, "works") == [1, 0, 2]
    assert column(ai, "works") == [0, 0, 1]


def test_subfield_mart_shares_and_flags(gold):
    ai, vision, hardware = (subfield_trend(gold, i) for i in ("1702", "1707", "1708"))

    assert column(vision, "share") == pytest.approx([2 / 3, 1, 2 / 5])
    assert column(vision[1:], "share_change_pp") == pytest.approx([100 / 3, -60])
    assert vision[0]["share_change_pp"] is None
    assert column(vision, "is_complete_week") == [False, True, False]
    # Both ends of the move are flagged: the subfield that lost T1 and the one that gained it.
    assert column(ai, "has_reclassified_topics") == [True] * 3
    assert column(hardware, "has_reclassified_topics") == [True] * 3
    assert column(vision, "has_reclassified_topics") == [False] * 3


def test_countries_are_counted_whole_and_fractional(gold):
    mart = read(gold, "mart_topic_countries")
    week = mart.filter((pl.col("topic_id") == "T2") & (pl.col("week_start") == WEEK_1)).sort("country_code")

    assert week["country_code"].to_list() == ["US", "VN"]
    assert week["works"].to_list() == [1, 1]  # W2 counts for both; W3 is software
    assert [float(v) for v in week["works_fractional"]] == pytest.approx([0.5, 0.5])
    assert week["topic_week_works"].to_list() == [2, 2]  # W2 and W4
    assert week["topic_week_works_with_country"].to_list() == [1, 1]  # W4 has none
    assert week["share_of_known"].to_list() == pytest.approx([1, 1])
    assert [float(v) for v in week["share_fractional"]] == pytest.approx([0.5, 0.5])


def test_topic_history_has_one_version_per_hierarchy_period(gold):
    history = read(gold, "dim_topic_history")
    moved = history.filter(pl.col("topic_id") == "T1").sort("version").to_dicts()

    assert column(moved, "subfield_id") == ["1702", "1708"]
    assert column(moved, "is_current") == [False, True]
    assert moved[0]["valid_from"].date() == fetched_at(WEEK_1).date()
    assert moved[0]["valid_to"] == moved[1]["valid_from"]
    assert moved[1]["valid_to"] is None
    assert history.filter(pl.col("topic_id") == "T2").height == 1
