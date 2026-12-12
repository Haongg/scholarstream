"""Daily frozen text embedding job triggered after silver_to_gold passes dbt tests.

Runs in the isolated ML Python environment (/opt/ml in Docker, .venv-ml locally) when present so
PyTorch/Transformers never clash with Airflow's Python 3.14 constraints, falling back to in-process
execution otherwise. Records per-day embedding counts into pipeline_day_metrics.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from airflow.sdk import dag, get_current_context, task
from scholarstream_assets import GOLD, ML_EMBEDDINGS

from ml import PROJECT_ROOT, resolve_ml_python
from monitoring.callbacks import TASK_CALLBACKS


@dag(
    dag_id="ml_embed_daily",
    schedule=[GOLD],
    start_date=datetime(2026, 11, 1, tzinfo=UTC),
    catchup=False,
    default_args=TASK_CALLBACKS,
    max_active_runs=1,
    tags=["scholarstream", "ml", "embeddings"],
    doc_md=__doc__,
)
def ml_embed_daily():
    @task(outlets=[ML_EMBEDDINGS])
    def embed_gold_works() -> dict:
        from monitoring.metrics import DayMetric, record_days

        gold_root = os.getenv("GOLD_ROOT", "s3://gold")
        features_root = os.getenv("ML_FEATURES_ROOT", "s3://ml-features")
        encoder_kind = os.getenv("VIGIL_ENCODER", "specter2")
        batch_size = int(os.getenv("VIGIL_EMBED_BATCH_SIZE", "32"))

        ml_python = resolve_ml_python()
        if ml_python is not None:
            with NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                out_path = Path(tmp.name)
            try:
                env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
                subprocess.run(
                    [
                        str(ml_python),
                        "-m",
                        "ml.embeddings.run",
                        "--gold-root",
                        gold_root,
                        "--features-root",
                        features_root,
                        "--encoder",
                        encoder_kind,
                        "--batch-size",
                        str(batch_size),
                        "--json-out",
                        str(out_path),
                    ],
                    check=True,
                    env=env,
                )
                result = json.loads(out_path.read_text(encoding="utf-8"))
            finally:
                out_path.unlink(missing_ok=True)
        else:
            from ml.embeddings.run import run_daily_embeddings

            result = run_daily_embeddings(
                gold_root=gold_root,
                features_root=features_root,
                encoder_kind=encoder_kind,
                batch_size=batch_size,
            )

        day_metrics = [
            DayMetric(
                day=date.fromisoformat(d["day"]),
                rows=int(d["encoded"]),
                verdict="embedded",
                detail=f"{d['reused']} reused of {d['total_works']} ({result['encoder_version']})",
            )
            for d in result.get("days", [])
        ]
        if day_metrics:
            record_days(get_current_context(), "embeddings", day_metrics)

        return result

    embed_gold_works()


ml_embed_daily()
