"""DAG wiring: all DAGs parse, and the asset chain ingest -> silver -> gold is intact.

Needs Airflow, which lives in its own environment (.venv-airflow, see requirements-airflow.txt)
because its constraints pin library versions; skipped when Airflow is not installed.
"""

import os
import sys
import tempfile
from pathlib import Path

DAGS = Path(__file__).resolve().parent.parent / "dags"
# Before Airflow is imported: keep its home out of ~/airflow. dags/ goes on sys.path the same
# way the containers do it (PYTHONPATH in docker-compose.yml), so the shared assets resolve.
os.environ.setdefault("AIRFLOW_HOME", tempfile.mkdtemp(prefix="airflow-test-"))
os.environ["AIRFLOW__CORE__DAGS_FOLDER"] = str(DAGS)
os.environ["AIRFLOW__CORE__LOAD_EXAMPLES"] = "false"
sys.path.insert(0, str(DAGS))

import pytest

pytest.importorskip("airflow")

from airflow.dag_processing.dagbag import DagBag


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=str(DAGS))


def uris(assets):
    return {a.uri for a in assets}


def test_dags_import_cleanly(dagbag):
    assert dagbag.import_errors == {}
    assert set(dagbag.dag_ids) == {
        "ingest_openalex",
        "refresh_openalex",
        "bronze_to_silver",
        "silver_to_gold",
        "pipeline_health",
        "ml_embed_daily",
        "ml_vigil_round",
    }


def test_health_runs_daily_after_the_nightly_chain_without_retries(dagbag):
    dag = dagbag.dags["pipeline_health"]
    assert dag.timetable.expression == "0 6 * * *"
    assert dag.max_active_runs == 1
    assert dag.get_task("check").retries == 0
    assert dag.get_task("check").outlets == []


def as_list(callback):
    return callback if isinstance(callback, list) else [callback]


def test_every_task_records_its_outcome_and_alerts_on_failure(dagbag):
    from monitoring.callbacks import TASK_CALLBACKS

    for dag in dagbag.dags.values():
        for task in dag.tasks:
            for name, callback in TASK_CALLBACKS.items():
                assert callback in as_list(getattr(task, name)), f"{dag.dag_id}.{task.task_id} lacks {name}"


def test_ingest_runs_daily_after_budget_reset_and_emits_bronze(dagbag):
    dag = dagbag.dags["ingest_openalex"]
    assert dag.timetable.expression == "15 0 * * *"
    assert dag.max_active_runs == 1
    assert uris(dag.get_task("ingest").outlets) == {"s3://bronze/works"}


def test_refresh_runs_weekly_after_the_daily_load_and_emits_bronze(dagbag):
    dag = dagbag.dags["refresh_openalex"]
    assert dag.timetable.expression == "0 1 * * 0"  # Sunday 01:00, after the 00:15 daily run
    assert dag.max_active_runs == 1
    assert uris(dag.get_task("refresh").outlets) == {"s3://bronze/works"}


def test_silver_is_triggered_by_bronze(dagbag):
    dag = dagbag.dags["bronze_to_silver"]
    assert {a.uri for a in dag.timetable.asset_condition.objects} == {"s3://bronze/works"}
    assert dag.max_active_runs == 1


def test_silver_asset_is_emitted_only_after_the_quality_gate(dagbag):
    dag = dagbag.dags["bronze_to_silver"]
    transform, gate = dag.get_task("transform"), dag.get_task("quality_gate")

    assert gate.upstream_task_ids == {"transform"}
    assert transform.outlets == []  # silver that has not been checked must not trigger gold
    assert uris(gate.outlets) == {"s3://silver/works"}


def test_gold_is_triggered_only_by_checked_silver_and_emits_gold(dagbag):
    dag = dagbag.dags["silver_to_gold"]
    assert {a.uri for a in dag.timetable.asset_condition.objects} == {"s3://silver/works"}
    assert dag.max_active_runs == 1  # one writer of the gold files at a time
    assert uris(dag.get_task("dbt_build").outlets) == {"s3://gold/"}


def test_topic_history_is_recorded_before_the_build(dagbag):
    dag = dagbag.dags["silver_to_gold"]
    assert dag.get_task("dbt_build").upstream_task_ids == {"record_topic_history"}
    assert dag.get_task("record_topic_history").outlets == []


def test_gold_metrics_run_after_the_build_and_announce_nothing(dagbag):
    dag = dagbag.dags["silver_to_gold"]
    metrics = dag.get_task("gold_metrics")
    assert metrics.upstream_task_ids == {"dbt_build"}
    assert metrics.outlets == []  # GOLD comes from dbt_build alone


def test_ml_embed_daily_is_triggered_by_gold_and_emits_ml_embeddings(dagbag):
    dag = dagbag.dags["ml_embed_daily"]
    assert {a.uri for a in dag.timetable.asset_condition.objects} == {"s3://gold/"}
    assert dag.max_active_runs == 1
    assert uris(dag.get_task("embed_gold_works").outlets) == {"s3://ml-features/embeddings"}


def test_ml_vigil_round_runs_weekly_monday_after_refresh_and_gold(dagbag):
    dag = dagbag.dags["ml_vigil_round"]
    assert dag.timetable.expression == "0 3 * * 1"
    assert dag.max_active_runs == 1
    assert dag.get_task("run_vigil_certification_round").outlets == []
