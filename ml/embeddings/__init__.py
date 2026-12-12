"""Gold text formatting, CS scope filtering, frozen text encoders, and Parquet embedding store."""

from ml.embeddings.formatter import (
    compute_text_hash,
    extract_removed_topics,
    format_work_text,
    load_gold_works_for_embedding,
)
from ml.embeddings.store import EmbeddingStore
from ml.embeddings.text_encoder import (
    DeterministicMockEncoder,
    HuggingFaceMeanPoolEncoder,
    Specter2Encoder,
    TextEncoderProtocol,
    l2_normalize_rows,
)

__all__ = [
    "DeterministicMockEncoder",
    "EmbeddingStore",
    "HuggingFaceMeanPoolEncoder",
    "Specter2Encoder",
    "TextEncoderProtocol",
    "compute_text_hash",
    "extract_removed_topics",
    "format_work_text",
    "l2_normalize_rows",
    "load_gold_works_for_embedding",
]
