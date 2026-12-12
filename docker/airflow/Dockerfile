# Airflow plus the libraries the pipeline code needs. The project code itself is mounted at
# runtime (see docker-compose.yml), so editing a DAG or module needs no rebuild.
FROM apache/airflow:3.3.2-python3.14

ARG AIRFLOW_VERSION=3.3.2
ARG PYTHON_VERSION=3.14
COPY requirements.txt /tmp/requirements.txt
# Pin apache-airflow and use its constraints so the extra libraries cannot upgrade Airflow's own.
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /tmp/requirements.txt \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"

# dbt pins many libraries of its own, so it gets a separate venv rather than Airflow's
# environment; the silver_to_gold DAG calls /opt/dbt/bin/dbt.
COPY requirements-dbt.txt /tmp/requirements-dbt.txt
USER root
RUN python -m venv /opt/dbt && /opt/dbt/bin/pip install --no-cache-dir -r /tmp/requirements-dbt.txt

# VIGIL ML tasks (PyTorch CPU, Transformers, Adapters, MLflow) run on Python 3.12 in an isolated
# /opt/ml venv so their wheels and pins stay independent of Airflow's Python 3.14 runtime.
COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv
COPY requirements-ml.txt /tmp/requirements-ml.txt
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN uv venv --python 3.12 /opt/ml && \
    uv pip install --python /opt/ml/bin/python --no-cache \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/requirements-ml.txt && \
    mkdir -p /var/lib/vigil/bundle && \
    chown -R airflow:0 /var/lib/vigil
USER airflow
