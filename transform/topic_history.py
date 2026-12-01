"""Keep a history of the hierarchy OpenAlex filed each topic under, by when we fetched it.

    python -m transform.topic_history

Silver is partitioned by publication date and a re-fetch overwrites a day, so a past
classification disappears once the days holding it are re-fetched. This appends what the
checked silver days currently say to one file that is never rebuilt:
s3://silver/history/topic_hierarchies.parquet, one row per (topic, hierarchy, fetch date).

The time of an observation is when its bronze day was loaded (the _SUCCESS marker), not
when this runs, so re-running, or rebuilding silver from bronze, adds nothing new. A day
whose silver is older than that load, or that has not passed the gate, is skipped.
"""

import io
import logging
import sys
from datetime import datetime

import polars as pl
from dotenv import load_dotenv

from ingestion.bronze_writer import BronzeWriter, last_modified, s3_client
from quality.run import is_checked, read_table, silver_days
from transform.run import PARTITION, SILVER_BUCKET

HISTORY_KEY = "history/topic_hierarchies.parquet"
KEY = ["topic_id", "subfield_id", "field_id", "fetched_date"]

log = logging.getLogger("topic_history")


def observations(topics: pl.DataFrame, fetched_at: datetime) -> pl.DataFrame:
    """A day's topics table as history rows seen at `fetched_at`."""
    stamp = pl.lit(fetched_at).cast(pl.Datetime("us", "UTC"))
    return topics.with_columns(
        fetched_date=stamp.dt.date(), first_fetched_at=stamp, last_fetched_at=stamp
    )


def merge(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """Combine history rows; merging the same observations again changes nothing."""
    return (
        pl.concat(frames)
        .sort("last_fetched_at", "topic_name")
        .group_by(KEY)
        .agg(
            pl.col("topic_name", "subfield_name", "field_name", "domain_id", "domain_name").last(),
            pl.col("first_fetched_at").min(),
            pl.col("last_fetched_at").max(),
        )
        .sort(KEY)
    )


def read_history(s3) -> pl.DataFrame | None:
    """The history so far, or None if there is none yet. Any other read error raises: the
    file cannot be rebuilt, so it must never be overwritten because a read failed."""
    if last_modified(s3, SILVER_BUCKET, HISTORY_KEY) is None:
        return None
    return pl.read_parquet(io.BytesIO(s3.get_object(Bucket=SILVER_BUCKET, Key=HISTORY_KEY)["Body"].read()))


def record(s3) -> int:
    """Add what the checked silver days say to the history; returns its row count."""
    bronze = BronzeWriter(s3)
    seen = []
    for day in silver_days(s3):
        fetched_at = bronze.completed_at(day)
        built = last_modified(s3, SILVER_BUCKET, f"work_topics/{PARTITION}{day.isoformat()}/work_topics.parquet")
        if fetched_at is None or built is None or built <= fetched_at or not is_checked(s3, day):
            continue
        seen.append(observations(read_table(s3, "topics", day), fetched_at))
    history = read_history(s3)
    if not seen:
        log.info("No checked silver day to record")
        return 0 if history is None else history.height
    fresh = merge(seen)
    merged = fresh if history is None else merge_history(history, fresh)
    buffer = io.BytesIO()
    merged.write_parquet(buffer)
    s3.put_object(Bucket=SILVER_BUCKET, Key=HISTORY_KEY, Body=buffer.getvalue())
    added = merged.height - (0 if history is None else history.height)
    log.info("Topic history: %d rows (%d new) from %d days", merged.height, added, len(seen))
    return merged.height


def merge_history(history: pl.DataFrame, fresh: pl.DataFrame) -> pl.DataFrame:
    return merge([history, fresh.select(history.columns)])


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    record(s3_client())
    return 0


if __name__ == "__main__":
    sys.exit(main())
