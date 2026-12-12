FROM eclipse-temurin:21-jre-jammy

ARG METABASE_VERSION=0.65.2
ARG DUCKDB_DRIVER_VERSION=1.5.6.0

ENV MB_PLUGINS_DIR=/home/metabase/plugins

RUN groupadd -r metabase && useradd -r -g metabase -m -d /home/metabase metabase

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /home/metabase/plugins /home/metabase/data && \
    chown -R metabase:metabase /home/metabase

WORKDIR /home/metabase

RUN curl -fsSL -o /home/metabase/metabase.jar \
    "https://downloads.metabase.com/v${METABASE_VERSION}/metabase.jar" && \
    curl -fsSL -o /home/metabase/plugins/duckdb.metabase-driver.jar \
    "https://github.com/motherduckdb/metabase_duckdb_driver/releases/download/${DUCKDB_DRIVER_VERSION}/duckdb.metabase-driver.jar" && \
    chown -R metabase:metabase /home/metabase

EXPOSE 3000

USER metabase

CMD ["java", "-jar", "/home/metabase/metabase.jar"]
