"""Silver -> gold with dbt. Triggered by SILVER_WORKS; emits GOLD.

First record_topic_history appends the checked days' topic hierarchies to the history file in
silver (transform/topic_history.py), which dim_topic_history is built from.

`dbt build` rebuilds every gold table in full from the silver days marked _QUALITY_OK, then
runs the dbt tests. So the event's list of days is not needed: a full rebuild is idempotent,
and it also picks up days marked by a run whose event was folded into this one.

GOLD is emitted only if the build and every test pass (a non-zero exit fails the task), so
consumers downstream (ML) never start on gold that failed its tests.

dbt runs from its own venv in the image (/opt/dbt), apart from Airflow's pinned libraries.
The project is mounted read-only, so dbt's target/, logs/ and DuckDB catalog go to /tmp;
the catalog only holds views over gold's Parquet, which lives in the gold bucket.
"""

import logging
from datetime import UTC, datetime

from airflow.sdk import dag, task
from scholarstream_assets import GOLD, SILVER_WORKS

from monitoring.callbacks import TASK_CALLBACKS

DBT = "/opt/dbt/bin/dbt"
PROJECT = "/opt/airflow/project/dbt"
SCRATCH = "/tmp/dbt"

log = logging.getLogger(__name__)


@dag(
    dag_id="silver_to_gold",
    schedule=[SILVER_WORKS],
    start_date=datetime(2026, 11, 1, tzinfo=UTC),
    catchup=False,
    default_args=TASK_CALLBACKS,  # record each task's outcome; failures log an ALERT
    max_active_runs=1,  # one writer of the gold files at a time
    tags=["scholarstream", "gold"],
    doc_md=__doc__,
)
def silver_to_gold():
    @task
    def record_topic_history() -> None:
        from ingestion.bronze_writer import s3_client
        from transform.topic_history import record

        record(s3_client())

    @task.bash(
        outlets=[GOLD],
        env={
            "DBT_DUCKDB_PATH": f"{SCRATCH}/scholarstream.duckdb",
            "DBT_TARGET_PATH": f"{SCRATCH}/target",
            "DBT_LOG_PATH": f"{SCRATCH}/logs",
        },
        append_env=True,  # keep MinIO credentials and S3_ENDPOINT_URL from the container
    )
    def dbt_build() -> str:
        return f"cd {PROJECT} && {DBT} build --profiles-dir ."

    @task
    def gold_metrics() -> None:
        """Works per day in the gold just built. Best-effort: never fails the run, since gold
        is already built, tested and announced by dbt_build."""
        from airflow.sdk import get_current_context

        from ingestion.bronze_writer import s3_client
        from monitoring.gold import works_per_day
        from monitoring.metrics import DayMetric, record_days

        try:
            counts = works_per_day(s3_client())
        except Exception as exc:  # noqa: BLE001 -- metrics must never fail the pipeline
            log.warning("Could not read gold for metrics: %s: %s", type(exc).__name__, exc)
            return
        record_days(get_current_context(), "gold", [DayMetric(d, n, "built") for d, n in sorted(counts.items())])

    record_topic_history() >> dbt_build() >> gold_metrics()


silver_to_gold()
