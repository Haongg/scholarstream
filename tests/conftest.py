"""Shared pytest fixtures for building a sample gold lake with dbt."""

import os
import subprocess
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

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
