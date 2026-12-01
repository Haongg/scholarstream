"""Build gold with the real dbt project from a small silver lake on disk, and check numbers.

dbt's own tests check invariants; these also pin down values. The sample silver goes through
the real transform and the quality gate's checks, so it cannot drift from real silver.

dbt runs from its own environment: DBT_BIN, default .venv-dbt/bin/dbt. Without it the test is
skipped, unless REQUIRE_DBT is set (CI's dbt job). DBT_PROJECT_DIR points at another copy of
the project.
"""

import os
import subprocess
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import polars as pl
import pytest

from quality.checks import run_checks
from tests.fixtures import raw_authorship, raw_institution, raw_topic, raw_work
from transform.run import PARTITION, QUALITY_MARKER
from transform.silver import SILVER_TABLES, to_tables
from transform.topic_history import HISTORY_KEY, merge, observations

ROOT = Path(__file__).resolve().parents[1]
DBT_BIN = Path(os.getenv("DBT_BIN", ROOT / ".venv-dbt" / "bin" / "dbt"))
DBT_PROJECT = Path(os.getenv("DBT_PROJECT_DIR", ROOT / "dbt"))

WEEK_1, WEEK_2, WEEK_3 = date(2026, 10, 5), date(2026, 10, 12), date(2026, 10, 19)  # Mondays
UNCHECKED_DAY = date(2026, 10, 20)  # between checked days, so dim_date spans it

AI = ("1702", "Artificial Intelligence")
HARDWARE = ("1708", "Hardware and Architecture")


def moved_topic(subfield=AI):  # T1: changes subfield between week 1 and week 3
    return raw_topic("T1", 0.9, subfield=subfield)


def stable_topic():  # T2
    return raw_topic("T2", 0.8)


def ai_topic():  # T3: stays in the subfield T1 moves out of
    return raw_topic("T3", 0.8, subfield=AI)


def vision_topic():  # T4: shares T2's subfield
    return raw_topic("T4", 0.8)


def out_of_scope_topic():  # T9: filed under Physics
    return raw_topic("T9", 0.9, subfield=("3107", "Atomic Physics"), field=("31", "Physics and Astronomy"))


def work(number: int, day: date, topic: dict, work_type="article", authorships=None) -> dict:
    return raw_work(
        f"https://openalex.org/W{number}",
        publication_date=day.isoformat(),
        type=work_type,
        topics=[topic],
        authorships=authorships or [raw_authorship("A1", "first", [raw_institution()])],
    )


def sample_works() -> dict[date, list[dict]]:
    tuesday = WEEK_1 + timedelta(days=1)
    # The second slot has no author id.
    two_slots = [raw_authorship("A1", "first", [raw_institution()]), raw_authorship(None, "last", name="Unresolved")]
    # W2 has authors in two countries; W4 names no institution at all.
    vietnam = raw_institution("I2", "FPT University", "VN")
    two_countries = [raw_authorship("A1", "first", [raw_institution()]), raw_authorship("A2", "last", [vietnam])]
    days = {
        WEEK_1: [
            work(1, WEEK_1, moved_topic(), authorships=two_slots),
            work(2, WEEK_1, stable_topic(), authorships=two_countries),
            work(3, WEEK_1, stable_topic(), work_type="software"),
        ],
        tuesday: [
            work(4, tuesday, stable_topic(), authorships=[raw_authorship("A1", "first")]),
            work(5, tuesday, out_of_scope_topic()),
        ],
    }
    # Week 2 is complete (7 days) and has no T1 work at all.
    for offset in range(7):
        day = WEEK_2 + timedelta(days=offset)
        days[day] = [work(10 + offset, day, stable_topic())]
    wednesday = WEEK_3 + timedelta(days=2)
    days[WEEK_3] = [work(20, WEEK_3, moved_topic(HARDWARE))]
    days[UNCHECKED_DAY] = [work(99, UNCHECKED_DAY, moved_topic(HARDWARE))]
    days[wednesday] = [
        work(21, wednesday, moved_topic(HARDWARE), work_type="preprint"),
        work(22, wednesday, stable_topic()),
        work(23, wednesday, ai_topic()),
        work(24, wednesday, vision_topic()),
    ]
    return days


def fetched_at(day: date) -> datetime:
    """As if each day had been loaded 8 days after its publication date."""
    return datetime.combine(day + timedelta(days=8), time(1), UTC)


def write_silver(root: Path) -> None:
    today = datetime.now(UTC).date()
    history = []
    for day, works in sample_works().items():
        tables = to_tables(works)
        for name in SILVER_TABLES:
            partition = root / name / f"{PARTITION}{day.isoformat()}"
            partition.mkdir(parents=True)
            tables[name].write_parquet(partition / f"{name}.parquet")
        if day == UNCHECKED_DAY:
            continue
        problems = {name: found for name, found in run_checks(tables, day, today, {}).items() if found}
        assert not problems, f"sample silver of {day} would not pass the gate: {problems}"
        (root / "works" / f"{PARTITION}{day.isoformat()}" / QUALITY_MARKER).touch()
        history.append(observations(tables["topics"], fetched_at(day)))
    (root / HISTORY_KEY).parent.mkdir()
    merge(history).write_parquet(root / HISTORY_KEY)


@pytest.fixture(scope="module")
def gold(tmp_path_factory) -> Path:
    if not DBT_BIN.exists():
        if os.getenv("REQUIRE_DBT"):
            pytest.fail(f"REQUIRE_DBT is set but there is no dbt at {DBT_BIN}")
        pytest.skip(f"no dbt at {DBT_BIN} (see requirements-dbt.txt)")
    tmp = tmp_path_factory.mktemp("lake")
    silver, gold_dir = tmp / "silver", tmp / "gold"
    gold_dir.mkdir()
    write_silver(silver)
    env = os.environ | {
        "SILVER_ROOT": str(silver),
        "GOLD_ROOT": str(gold_dir),
        "DBT_DUCKDB_PATH": str(tmp / "catalog.duckdb"),
        "DBT_TARGET_PATH": str(tmp / "target"),
        "DBT_LOG_PATH": str(tmp / "logs"),
    }
    command = [str(DBT_BIN), "build", "--project-dir", str(DBT_PROJECT), "--profiles-dir", str(DBT_PROJECT)]
    run = subprocess.run(command, check=False, env=env, capture_output=True, text=True)
    assert run.returncode == 0, f"dbt build failed:\n{run.stdout[-5000:]}\n{run.stderr[-2000:]}"
    return gold_dir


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
