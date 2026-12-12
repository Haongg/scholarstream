"""Text formatting, hashing, and CS-scope Gold data loading for VIGIL."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from ml.config import VIGILConfig
from ml.embeddings.s3_io import default_s3_client, is_s3_uri, read_parquet_uri


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.split())


def format_work_text(title: str | None, abstract: str | None, sep_token: str = " [SEP] ") -> str:
    """Normalize whitespace and join title + abstract with sep_token."""
    clean_title = _clean_text(title)
    clean_abstract = _clean_text(abstract)
    if clean_title and clean_abstract:
        return f"{clean_title}{sep_token}{clean_abstract}"
    return clean_title or clean_abstract


def compute_text_hash(text: str) -> str:
    """Return a deterministic BLAKE2b hex digest for detecting text updates."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def extract_removed_topics(
    dim_topics: pl.DataFrame,
    dim_topic_history: pl.DataFrame,
    scope_field_id: str = "17",
) -> list[str]:
    """Find topic_ids that were once in scope_field_id but currently have a different field_id."""
    if dim_topic_history.is_empty() or dim_topics.is_empty():
        return []

    ever_in_scope = (
        dim_topic_history.filter(pl.col("field_id").cast(pl.String) == scope_field_id)
        .select("topic_id")
        .unique()
    )
    currently_out_of_scope = dim_topics.filter(
        pl.col("field_id").cast(pl.String).ne_missing(scope_field_id)
    ).select("topic_id")

    removed = ever_in_scope.join(currently_out_of_scope, on="topic_id", how="inner")
    return sorted(removed["topic_id"].to_list())


def _table_uri(gold_root: str | Path, table_name: str) -> str:
    root_str = str(gold_root).rstrip("/")
    return f"{root_str}/{table_name}.parquet"


def load_gold_works_for_embedding(
    gold_root: str | Path,
    config: VIGILConfig,
    publication_date: date | str | None = None,
    *,
    s3: Any | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Load Gold works filtered to current Computer Science primary topics.

    Returns (works_df, removed_topics) where works_df contains:
    work_id, title, abstract, has_abstract, publication_date, primary_topic_id.
    """
    client = (s3 if s3 is not None else default_s3_client()) if is_s3_uri(gold_root) else None
    dim_works = read_parquet_uri(_table_uri(gold_root, "dim_works"), s3=client)
    fact_topics = read_parquet_uri(_table_uri(gold_root, "fact_work_topics"), s3=client)
    dim_topics = read_parquet_uri(_table_uri(gold_root, "dim_topics"), s3=client)
    assert dim_works is not None and fact_topics is not None and dim_topics is not None

    dim_history = read_parquet_uri(
        _table_uri(gold_root, "dim_topic_history"),
        allow_missing=True,
        s3=client,
    )
    removed_topics = (
        extract_removed_topics(dim_topics, dim_history, config.scope_field_id)
        if dim_history is not None
        else []
    )

    in_scope_topics = dim_topics.filter(
        pl.col("field_id").cast(pl.String) == config.scope_field_id
    ).select("topic_id")

    primary_in_scope = (
        fact_topics.filter(pl.col("is_primary"))
        .join(in_scope_topics, on="topic_id", how="inner")
        .select(["work_id", pl.col("topic_id").alias("primary_topic_id")])
    )

    works = dim_works.filter(
        (~pl.col("is_retracted")) & pl.col("work_type").is_in(list(config.allowed_work_types))
    )
    if config.require_abstract:
        works = works.filter(pl.col("has_abstract"))
    if config.language is not None:
        works = works.filter(pl.col("language") == config.language)
    if publication_date is not None:
        target_date = (
            publication_date.isoformat() if isinstance(publication_date, date) else str(publication_date)
        )
        works = works.filter(pl.col("publication_date").cast(pl.String) == target_date)

    scoped_works = works.join(primary_in_scope, on="work_id", how="inner").select(
        ["work_id", "title", "abstract", "has_abstract", "publication_date", "primary_topic_id"]
    )
    return scoped_works, removed_topics
