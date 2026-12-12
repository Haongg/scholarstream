# Shared Python 3.12 CPU runtime for the VIGIL FastAPI prediction service and MLflow server.
# Project code is mounted at /app in docker-compose.yml so code edits apply without rebuilding.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Match Airflow's UID (50000) so the shared vigil_bundle volume is readable/writable by both.
RUN useradd -u 50000 -m -d /home/vigil vigil && \
    mkdir -p /app /var/lib/vigil/bundle && \
    chown -R 50000:0 /app /var/lib/vigil

COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r /tmp/requirements-ml.txt

WORKDIR /app
ENV PYTHONPATH=/app
EXPOSE 8000

USER vigil
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
