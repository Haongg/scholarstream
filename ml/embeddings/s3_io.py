"""Unified local filesystem and S3/MinIO Parquet I/O helpers for VIGIL."""

from __future__ import annotations

import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import boto3
import polars as pl
from botocore.exceptions import ClientError

from ingestion.bronze_writer import s3_client as minio_s3_client

_NOT_FOUND_CODES = frozenset({"NoSuchKey", "404", "NotFound"})


def is_s3_uri(uri: str | Path) -> bool:
    """Return True when `uri` uses the s3:// scheme."""
    return str(uri).startswith("s3://")


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Split 's3://bucket/key/path.parquet' into ('bucket', 'key/path.parquet')."""
    if not uri.startswith("s3://"):
        raise ValueError(f"Expected s3:// URI, got {uri!r}")
    remainder = uri[len("s3://") :]
    bucket, sep, key = remainder.partition("/")
    if not bucket or not sep or not key:
        raise ValueError(f"S3 URI must include both bucket and object key, got {uri!r}")
    return bucket, key


def default_s3_client() -> Any:
    """Build an S3 client using ScholarStream MinIO env vars, falling back to standard AWS credentials."""
    if os.getenv("MINIO_ROOT_USER") and os.getenv("MINIO_ROOT_PASSWORD"):
        return minio_s3_client()
    endpoint_url = os.getenv("S3_ENDPOINT_URL") or None
    return boto3.client("s3", endpoint_url=endpoint_url)


def read_parquet_uri(
    uri: str | Path,
    *,
    allow_missing: bool = False,
    s3: Any | None = None,
) -> pl.DataFrame | None:
    """Read a Parquet file from local disk or S3/MinIO.

    When `allow_missing=True`, returns `None` if the local file or S3 object key does not exist,
    while still raising permission, bucket, or network errors.
    """
    uri_str = str(uri)
    if is_s3_uri(uri_str):
        bucket, key = parse_s3_uri(uri_str)
        client = s3 if s3 is not None else default_s3_client()
        try:
            body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if allow_missing and code in _NOT_FOUND_CODES:
                return None
            raise
        return pl.read_parquet(io.BytesIO(body))

    path = Path(uri)
    if allow_missing and not path.exists():
        return None
    try:
        return pl.read_parquet(path)
    except FileNotFoundError:
        if allow_missing:
            return None
        raise


def write_parquet_uri(
    df: pl.DataFrame,
    uri: str | Path,
    *,
    s3: Any | None = None,
) -> None:
    """Atomically write a Parquet DataFrame to local disk or S3/MinIO."""
    uri_str = str(uri)
    if is_s3_uri(uri_str):
        bucket, key = parse_s3_uri(uri_str)
        client = s3 if s3 is not None else default_s3_client()
        buffer = io.BytesIO()
        df.write_parquet(buffer)
        client.put_object(Bucket=bucket, Key=key, Body=buffer.getvalue())
        return

    target = Path(uri)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".parquet.tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
