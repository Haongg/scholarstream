"""Weekly VIGIL continual learning & certification round (Data Firewall -> PACE/TAIL_H -> Bundle).

Runs every Monday at 03:00 UTC after the Sunday refresh and nightly Gold + embedding jobs settle.
Executes VIGILRunner across CS-scoped Gold works & cached embeddings, updates the Serving bundle
shared with FastAPI, logs artifacts/metrics to MLflow, and records run metrics in Postgres.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from airflow.sdk import dag, get_current_context, task

from ml import PROJECT_ROOT, resolve_ml_python
from monitoring.callbacks import TASK_CALLBACKS

log = logging.getLogger(__name__)


@dag(
    dag_id="ml_vigil_round",
    schedule="0 3 * * 1",  # Weekly Monday 03:00 UTC
    start_date=datetime(2026, 11, 1, tzinfo=UTC),
    catchup=False,
    default_args=TASK_CALLBACKS,
    max_active_runs=1,
    tags=["scholarstream", "ml", "vigil"],
    doc_md=__doc__,
)
def ml_vigil_round():
    @task
    def run_vigil_certification_round() -> dict:
        from monitoring.metrics import DayMetric, record_days

        gold_root = os.getenv("GOLD_ROOT", "s3://gold")
        features_root = os.getenv("ML_FEATURES_ROOT", "s3://ml-features")
        bundle_dir = os.getenv("VIGIL_BUNDLE_DIR", "/var/lib/vigil/bundle")
        learner_type = os.getenv("VIGIL_LEARNER", "l3a")
        base_topics = int(os.getenv("VIGIL_BASE_TOPICS", "20"))
        step_topics = int(os.getenv("VIGIL_STEP_TOPICS", "10"))
        min_topic_works = int(os.getenv("VIGIL_MIN_TOPIC_WORKS", "50"))
        round_size = int(os.getenv("VIGIL_ROUND_SIZE", "1000"))
        mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "")

        ml_python = resolve_ml_python()
        if ml_python is not None:
            with NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                out_path = Path(tmp.name)
            try:
                cmd = [
                    str(ml_python),
                    "-m",
                    "ml.lifecycle.run_round",
                    "--gold-root",
                    gold_root,
                    "--features-root",
                    features_root,
                    "--bundle-dir",
                    bundle_dir,
                    "--learner",
                    learner_type,
                    "--base-topics",
                    str(base_topics),
                    "--step-topics",
                    str(step_topics),
                    "--min-topic-works",
                    str(min_topic_works),
                    "--round-size",
                    str(round_size),
                    "--json-out",
                    str(out_path),
                ]
                if mlflow_uri:
                    cmd.extend(["--mlflow-tracking-uri", mlflow_uri])

                env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
                subprocess.run(cmd, check=True, env=env)
                result = json.loads(out_path.read_text(encoding="utf-8"))
            finally:
                out_path.unlink(missing_ok=True)
        else:
            from ml.lifecycle.run_round import run_vigil_round_pipeline

            result = run_vigil_round_pipeline(
                gold_root=gold_root,
                features_root=features_root,
                bundle_dir=bundle_dir,
                learner_type=learner_type,
                base_topics=base_topics,
                step_topics=step_topics,
                min_topic_works=min_topic_works,
                round_size=round_size,
                mlflow_tracking_uri=mlflow_uri or None,
            )

        latest_day = date.fromisoformat(result["latest_publication_date"])
        detail = (
            f"learner={result['learner_type']}, phases={result['num_phases']}, "
            f"active={result['active_topics']}, r_end={result['r_end']:.3f}, "
            f"exposure={result['exposure']:.4f}"
        )
        record_days(
            get_current_context(),
            "vigil",
            [DayMetric(latest_day, int(result["served_certificates"]), "certified", detail)],
        )
        log.info("Completed VIGIL round: %s", detail)
        return result

    run_vigil_certification_round()


ml_vigil_round()
