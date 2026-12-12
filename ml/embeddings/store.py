"""Idempotent Parquet feature store for frozen text embeddings."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml.embeddings.formatter import compute_text_hash, format_work_text
from ml.embeddings.s3_io import (
    default_s3_client,
    is_s3_uri,
    read_parquet_uri,
    write_parquet_uri,
)
from ml.embeddings.text_encoder import TextEncoderProtocol


def _format_date(value: date | str) -> str:
    return value.isoformat() if isinstance(value, date) else str(value)


class EmbeddingStore:
    """Manages date-partitioned Parquet embeddings on local disk or S3/MinIO."""

    def __init__(self, root_uri: str | Path, *, s3: Any | None = None) -> None:
        self.root_uri = str(root_uri).rstrip("/")
        self.is_s3 = is_s3_uri(self.root_uri)
        self._s3 = s3

    def _get_s3(self) -> Any | None:
        if not self.is_s3:
            return None
        if self._s3 is None:
            self._s3 = default_s3_client()
        return self._s3

    def partition_uri(self, encoder_version: str, publication_date: date | str) -> str:
        """Return the Parquet file URI for a given encoder version and publication date."""
        date_str = _format_date(publication_date)
        return (
            f"{self.root_uri}/embeddings/encoder={encoder_version}"
            f"/publication_date={date_str}/embeddings.parquet"
        )

    def read_partition(self, encoder_version: str, publication_date: date | str) -> pl.DataFrame | None:
        """Read an existing partition if present, else return None."""
        uri = self.partition_uri(encoder_version, publication_date)
        return read_parquet_uri(uri, allow_missing=True, s3=self._get_s3())

    def _write_partition(self, df: pl.DataFrame, encoder_version: str, publication_date: date | str) -> None:
        uri = self.partition_uri(encoder_version, publication_date)
        write_parquet_uri(df, uri, s3=self._get_s3())

    def upsert_works(
        self,
        works_df: pl.DataFrame,
        encoder: TextEncoderProtocol,
        batch_size: int = 32,
    ) -> dict[str, int]:
        """Encode only new or text-changed works per publication_date partition.

        Expects works_df to contain: work_id, title, abstract, has_abstract, publication_date.
        """
        if works_df.is_empty():
            return {"encoded": 0, "reused": 0, "partitions_written": 0}

        total_encoded = 0
        total_reused = 0
        partitions_written = 0

        for (pub_date,), part_works in works_df.group_by("publication_date", maintain_order=True):
            existing = self.read_partition(encoder.encoder_version, pub_date)
            existing_hashes: dict[str, str] = {}
            if existing is not None and not existing.is_empty():
                existing_hashes = dict(
                    zip(existing["work_id"].to_list(), existing["text_hash"].to_list(), strict=True)
                )

            records = part_works.select(
                ["work_id", "title", "abstract", "has_abstract", "publication_date"]
            ).to_dicts()

            to_encode_records: list[dict] = []
            to_encode_texts: list[str] = []
            to_encode_hashes: list[str] = []

            for rec in records:
                text = format_work_text(rec["title"], rec["abstract"], sep_token=encoder.sep_token)
                text_hash = compute_text_hash(text)
                if existing_hashes.get(rec["work_id"]) == text_hash:
                    total_reused += 1
                    continue
                to_encode_records.append(rec)
                to_encode_texts.append(text)
                to_encode_hashes.append(text_hash)

            if not to_encode_records:
                continue

            vectors = encoder.encode(to_encode_texts, batch_size=batch_size)
            token_counts = encoder.count_tokens(to_encode_texts)
            new_df = self._build_partition_df(
                records=to_encode_records,
                text_hashes=to_encode_hashes,
                token_counts=token_counts,
                vectors=vectors,
                encoder=encoder,
            )

            if existing is not None and not existing.is_empty():
                updated_ids = {rec["work_id"] for rec in to_encode_records}
                kept_existing = existing.filter(~pl.col("work_id").is_in(list(updated_ids)))
                merged = pl.concat([kept_existing, new_df], how="vertical")
            else:
                merged = new_df

            self._write_partition(merged, encoder.encoder_version, pub_date)
            total_encoded += len(to_encode_records)
            partitions_written += 1

        return {
            "encoded": total_encoded,
            "reused": total_reused,
            "partitions_written": partitions_written,
        }

    @staticmethod
    def _build_partition_df(
        records: list[dict],
        text_hashes: list[str],
        token_counts: list[int],
        vectors: np.ndarray,
        encoder: TextEncoderProtocol,
    ) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "work_id": [r["work_id"] for r in records],
                "publication_date": [r["publication_date"] for r in records],
                "has_abstract": [bool(r["has_abstract"]) for r in records],
                "text_hash": text_hashes,
                "token_count": token_counts,
                "embedding": vectors.astype(np.float32, copy=False),
                "encoder_version": [encoder.encoder_version] * len(records),
            },
            schema={
                "work_id": pl.String,
                "publication_date": pl.Date,
                "has_abstract": pl.Boolean,
                "text_hash": pl.String,
                "token_count": pl.Int32,
                "embedding": pl.Array(pl.Float32, encoder.dim),
                "encoder_version": pl.String,
            },
        )
