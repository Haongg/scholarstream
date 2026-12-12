"""CLI and programmatic runner for daily Gold -> Frozen Text Embedding extraction.

Can run in-process (when ML dependencies are installed) or in an isolated ML venv (/opt/ml or .venv-ml)
invoked by the `ml_embed_daily` Airflow DAG, returning per-day metrics as JSON.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from ml.config import VIGILConfig
from ml.embeddings.formatter import load_gold_works_for_embedding
from ml.embeddings.s3_io import default_s3_client, is_s3_uri
from ml.embeddings.store import EmbeddingStore
from ml.embeddings.text_encoder import (
    DeterministicMockEncoder,
    HuggingFaceMeanPoolEncoder,
    Specter2Encoder,
    TextEncoderProtocol,
)


@dataclass(frozen=True)
class EmbedDayStat:
    """Embedding summary for a single publication_date partition."""

    day: date
    total_works: int
    encoded: int
    reused: int


def build_encoder(kind: str, config: VIGILConfig) -> TextEncoderProtocol:
    """Instantiate a frozen text encoder by kind ('specter2', 'bge', or 'mock')."""
    if kind == "specter2":
        return Specter2Encoder(
            model_id=config.encoder_id,
            adapter_name=config.adapter_name,
            adapter_task=config.adapter_task,
            encoder_version=config.encoder_version,
            max_length=config.max_length,
            l2_normalize=config.l2_normalize,
        )
    if kind == "bge":
        return HuggingFaceMeanPoolEncoder(
            model_id="BAAI/bge-base-en-v1.5",
            encoder_version="bge-base-en-v1.5+mean@v1",
            max_length=config.max_length,
            l2_normalize=config.l2_normalize,
        )
    if kind == "mock":
        return DeterministicMockEncoder(
            dim=config.embedding_dim,
            encoder_version="mock+hash@v1",
            l2_normalize=config.l2_normalize,
        )
    raise ValueError(f"Unsupported encoder kind: {kind!r}")


def run_daily_embeddings(
    gold_root: str | Path = "s3://gold",
    features_root: str | Path = "s3://ml-features",
    encoder_kind: str = "specter2",
    batch_size: int = 32,
    publication_date: date | str | None = None,
    config: VIGILConfig | None = None,
    encoder: TextEncoderProtocol | None = None,
    s3: Any | None = None,
) -> dict[str, Any]:
    """Encode new or updated Gold CS works and return aggregate + per-day statistics."""
    cfg = config or VIGILConfig()
    client = s3
    if client is None and (is_s3_uri(gold_root) or is_s3_uri(features_root)):
        client = default_s3_client()

    enc = encoder or build_encoder(encoder_kind, cfg)
    works_df, removed_topics = load_gold_works_for_embedding(
        gold_root,
        cfg,
        publication_date=publication_date,
        s3=client,
    )
    store = EmbeddingStore(features_root, s3=client)

    day_stats: list[EmbedDayStat] = []
    total_encoded = 0
    total_reused = 0
    partitions_written = 0

    if not works_df.is_empty():
        for (pub_date,), part_df in works_df.sort("publication_date").group_by(
            "publication_date", maintain_order=True
        ):
            res = store.upsert_works(part_df, enc, batch_size=batch_size)
            day_obj = pub_date if isinstance(pub_date, date) else date.fromisoformat(str(pub_date))
            day_stats.append(
                EmbedDayStat(
                    day=day_obj,
                    total_works=part_df.height,
                    encoded=res["encoded"],
                    reused=res["reused"],
                )
            )
            total_encoded += res["encoded"]
            total_reused += res["reused"]
            partitions_written += res["partitions_written"]

    return {
        "encoder_version": enc.encoder_version,
        "encoded": total_encoded,
        "reused": total_reused,
        "partitions_written": partitions_written,
        "removed_topics_count": len(removed_topics),
        "days": [
            {
                "day": stat.day.isoformat(),
                "total_works": stat.total_works,
                "encoded": stat.encoded,
                "reused": stat.reused,
            }
            for stat in day_stats
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode Gold CS works into the Parquet EmbeddingStore.")
    parser.add_argument("--gold-root", default="s3://gold")
    parser.add_argument("--features-root", default="s3://ml-features")
    parser.add_argument("--encoder", choices=["specter2", "bge", "mock"], default="specter2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--publication-date", default=None)
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON result summary")
    args = parser.parse_args()

    result = run_daily_embeddings(
        gold_root=args.gold_root,
        features_root=args.features_root,
        encoder_kind=args.encoder,
        batch_size=args.batch_size,
        publication_date=args.publication_date,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result), encoding="utf-8")
    else:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
