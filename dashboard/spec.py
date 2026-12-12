"""Pure dashboard specification: card definitions, layout, and DuckDB init SQL."""

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERIES_DIR = Path(__file__).resolve().parent / "queries"
GOLD_MODELS_DIR = ROOT / "dbt" / "models" / "gold"

COLLECTION_NAME = "ScholarStream"
DATABASE_NAME = "ScholarStream gold"
DASHBOARD_NAME = "ScholarStream: CS topic trends"
DASHBOARD_DESCRIPTION = (
    "Weekly Computer Science topic trends from OpenAlex gold Parquet on MinIO."
)
DEFAULT_TOPIC = "Topic Modeling"


@dataclass(frozen=True)
class CardSpec:
    """Definition and dashboard placement of a single Metabase native SQL card."""

    key: str
    name: str
    description: str
    display: str
    row: int
    col: int
    size_x: int
    size_y: int
    has_topic_filter: bool = False
    visualization_settings: dict = field(default_factory=dict)

    @property
    def sql_path(self) -> Path:
        return QUERIES_DIR / f"{self.key}.sql"

    def sql(self) -> str:
        return self.sql_path.read_text(encoding="utf-8").strip()


CARDS: tuple[CardSpec, ...] = (
    CardSpec(
        key="topic_weekly_share",
        name="Weekly share of a topic",
        description=(
            "Source: mart_topic_trends (primary CS topics, research work types). "
            "Incomplete weeks (days_in_gold < 7) are included; compare share across weeks."
        ),
        display="line",
        row=0,
        col=0,
        size_x=12,
        size_y=6,
        has_topic_filter=True,
        visualization_settings={
            "graph.dimensions": ["week_start"],
            "graph.metrics": ["share"],
        },
    ),
    CardSpec(
        key="topic_top_countries",
        name="Top countries for a topic",
        description=(
            "Source: mart_topic_countries. Only ~2/3 of works name an institution; "
            "works_fractional splits each multi-country work equally."
        ),
        display="table",
        row=0,
        col=12,
        size_x=12,
        size_y=6,
        has_topic_filter=True,
    ),
    CardSpec(
        key="top_rising_topics",
        name="Top rising topics (latest complete week)",
        description=(
            "Source: mart_topic_trends. Latest week with is_complete_week = true, "
            "filtered to works >= 20 to avoid small-topic share noise."
        ),
        display="table",
        row=6,
        col=0,
        size_x=12,
        size_y=6,
    ),
    CardSpec(
        key="top_falling_topics",
        name="Top falling topics (latest complete week)",
        description=(
            "Source: mart_topic_trends. Latest week with is_complete_week = true, "
            "filtered to works >= 20 to avoid small-topic share noise."
        ),
        display="table",
        row=6,
        col=12,
        size_x=12,
        size_y=6,
    ),
    CardSpec(
        key="daily_works_by_type",
        name="Daily works by type",
        description=(
            "Source: dim_works (all work types in gold). Shows the weekly publication "
            "cycle and bulk upload spikes (e.g. software)."
        ),
        display="bar",
        row=12,
        col=0,
        size_x=12,
        size_y=6,
        visualization_settings={
            "graph.dimensions": ["publication_date", "work_type"],
            "graph.metrics": ["works"],
            "stackable.stack_type": "stacked",
        },
    ),
    CardSpec(
        key="subfield_weekly_share",
        name="Weekly share by subfield",
        description=(
            "Source: mart_subfield_trends (current OpenAlex hierarchy applied to all "
            "history; see has_reclassified_topics for subfields affected by moves)."
        ),
        display="area",
        row=12,
        col=12,
        size_x=12,
        size_y=6,
        visualization_settings={
            "graph.dimensions": ["week_start", "subfield_name"],
            "graph.metrics": ["share"],
            "stackable.stack_type": "stacked",
        },
    ),
)


def gold_model_names(models_dir: Path = GOLD_MODELS_DIR) -> list[str]:
    """Return sorted dbt gold model names (one Parquet file per model in gold)."""
    return sorted(path.stem for path in models_dir.glob("*.sql"))


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def init_sql(
    access_key: str,
    secret_key: str,
    endpoint: str = "minio:9000",
    bucket: str = "gold",
    models: list[str] | None = None,
) -> str:
    """Build DuckDB Init SQL that configures S3 access and creates a view per gold model."""
    model_list = gold_model_names() if models is None else sorted(models)
    lines = [
        "INSTALL httpfs;",
        "LOAD httpfs;",
        (
            "CREATE OR REPLACE SECRET minio_gold ("
            f"TYPE s3, KEY_ID {_sql_quote(access_key)}, SECRET {_sql_quote(secret_key)}, "
            f"ENDPOINT {_sql_quote(endpoint)}, URL_STYLE 'path', USE_SSL false"
            ");"
        ),
    ]
    for model in model_list:
        uri = _sql_quote(f"s3://{bucket}/{model}.parquet")
        lines.append(f"CREATE OR REPLACE VIEW {model} AS SELECT * FROM read_parquet({uri});")
    return "\n".join(lines)
