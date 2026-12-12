"""Unit tests for Step 1: VIGILConfig, Gold CS scope filtering, frozen text encoders, and EmbeddingStore."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

np = pytest.importorskip("numpy")

from ml.config import VIGILConfig
from ml.embeddings import (
    DeterministicMockEncoder,
    EmbeddingStore,
    Specter2Encoder,
    extract_removed_topics,
    format_work_text,
    l2_normalize_rows,
    load_gold_works_for_embedding,
)


def _write_sample_gold(gold_dir: Path) -> None:
    gold_dir.mkdir(parents=True, exist_ok=True)
    d1, d2 = date(2026, 10, 5), date(2026, 10, 6)

    dim_works = pl.DataFrame(
        {
            "work_id": ["W1", "W2", "W3", "W4", "W5", "W6"],
            "title": [
                "Graph Neural Networks",
                "Quantum Circuits",
                "Retracted Paper",
                "Bulk Dataset",
                "No Abstract Paper",
                "French CS Paper",
            ],
            "abstract": [
                "We study message passing.",
                "Moved to physics.",
                "Should be filtered.",
                "Should be filtered.",
                None,
                "Resume en francais.",
            ],
            "has_abstract": [True, True, True, True, False, True],
            "publication_date": [d1, d1, d1, d1, d2, d2],
            "publication_year": [2026, 2026, 2026, 2026, 2026, 2026],
            "work_type": ["article", "preprint", "article", "dataset", "article", "article"],
            "language": ["en", "en", "en", "en", "en", "fr"],
            "cited_by_count": [1, 2, 0, 0, 0, 0],
            "is_retracted": [False, False, True, False, False, False],
            "updated_date": [d1, d1, d1, d1, d2, d2],
        }
    )
    dim_works.write_parquet(gold_dir / "dim_works.parquet")

    fact_work_topics = pl.DataFrame(
        {
            "work_id": ["W1", "W2", "W3", "W4", "W5", "W6"],
            "topic_id": ["T1", "T_MOVED", "T1", "T1", "T1", "T1"],
            "publication_date": [d1, d1, d1, d1, d2, d2],
            "rank": [1, 1, 1, 1, 1, 1],
            "score": [0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
            "is_primary": [True, True, True, True, True, True],
        }
    )
    fact_work_topics.write_parquet(gold_dir / "fact_work_topics.parquet")

    dim_topics = pl.DataFrame(
        {
            "topic_id": ["T1", "T_MOVED"],
            "topic_name": ["Machine Learning", "Quantum Algo"],
            "subfield_id": ["1702", "3107"],
            "subfield_name": ["AI", "Atomic Physics"],
            "field_id": ["17", "31"],
            "field_name": ["Computer Science", "Physics"],
            "domain_id": ["3", "3"],
            "domain_name": ["Physical Sciences", "Physical Sciences"],
        }
    )
    dim_topics.write_parquet(gold_dir / "dim_topics.parquet")

    dim_topic_history = pl.DataFrame(
        {
            "topic_id": ["T1", "T_MOVED", "T_MOVED"],
            "version": [1, 1, 2],
            "topic_name": ["Machine Learning", "Quantum Algo", "Quantum Algo"],
            "subfield_id": ["1702", "1702", "3107"],
            "subfield_name": ["AI", "AI", "Atomic Physics"],
            "field_id": ["17", "17", "31"],
            "field_name": ["Computer Science", "Computer Science", "Physics"],
            "valid_from": [datetime(2026, 10, 1), datetime(2026, 10, 1), datetime(2026, 10, 10)],
            "valid_to": [None, datetime(2026, 10, 10), None],
            "last_seen_at": [datetime(2026, 10, 10), datetime(2026, 10, 9), datetime(2026, 10, 12)],
            "is_current": [True, False, True],
        }
    )
    dim_topic_history.write_parquet(gold_dir / "dim_topic_history.parquet")


def test_vigil_config_validation() -> None:
    cfg = VIGILConfig()
    assert cfg.scope_field_id == "17"
    assert cfg.embedding_dim == 768

    with pytest.raises(ValueError):
        VIGILConfig(alpha=1.2)
    with pytest.raises(ValueError):
        VIGILConfig(alpha=0.05, alpha_0=0.10)
    with pytest.raises(ValueError):
        VIGILConfig(spending_rule="invalid")


def test_format_work_text_edge_cases() -> None:
    assert format_work_text("  Title  One \n", " Abstract\t two  ") == "Title One [SEP] Abstract two"
    assert format_work_text("Only Title", None) == "Only Title"
    assert format_work_text(None, "Only Abstract") == "Only Abstract"
    assert format_work_text("  ", "") == ""
    assert format_work_text(None, None) == ""


def test_load_gold_works_scope_and_removed_topics(tmp_path: Path) -> None:
    gold_dir = tmp_path / "gold"
    _write_sample_gold(gold_dir)

    cfg = VIGILConfig(require_abstract=True, language="en")
    works, removed = load_gold_works_for_embedding(gold_dir, cfg)

    assert works["work_id"].to_list() == ["W1"]
    assert removed == ["T_MOVED"]

    # Including works without abstract keeps W5 on 2026-10-06
    cfg_no_abs = VIGILConfig(require_abstract=False, language="en")
    works_all, _ = load_gold_works_for_embedding(gold_dir, cfg_no_abs, publication_date="2026-10-06")
    assert works_all["work_id"].to_list() == ["W5"]


def test_extract_removed_topics_empty() -> None:
    empty = pl.DataFrame(schema={"topic_id": pl.String, "field_id": pl.String})
    assert extract_removed_topics(empty, empty) == []


def test_mock_encoder_determinism_and_unit_norm() -> None:
    enc = DeterministicMockEncoder(dim=64)
    texts = ["Graph Neural Networks [SEP] Message passing", "Conformal Prediction [SEP] Risk control"]

    v1 = enc.encode(texts)
    v2 = enc.encode(texts)

    assert v1.dtype == np.float32
    assert v1.shape == (2, 64)
    assert not np.isnan(v1).any()
    assert not np.isinf(v1).any()
    np.testing.assert_allclose(v1, v2, atol=0.0, rtol=0.0)

    norms = np.linalg.norm(v1, axis=1)
    assert np.all((norms >= 0.9999) & (norms <= 1.0001))
    assert enc.encode([]).shape == (0, 64)
    assert l2_normalize_rows(np.empty((0, 64), dtype=np.float32)).shape == (0, 64)


def test_specter2_encoder_frozen_and_deterministic() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertModel

    tiny_cfg = BertConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    tiny_model = BertModel(tiny_cfg)

    class _DummyTokenizer:
        sep_token = "[SEP]"

        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors=None):
            ids = [[1, (len(t) % 20) + 2, 2] for t in texts]
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.ones((len(texts), 3), dtype=torch.long),
                }
            return {"input_ids": ids}

    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()),
        patch("transformers.AutoModel.from_pretrained", return_value=tiny_model),
    ):
        encoder = Specter2Encoder(
            model_id="dummy-specter2",
            adapter_name=None,
            encoder_version="specter2_tiny@test",
            device="cpu",
        )

    assert encoder.dim == 16
    assert not encoder.model.training
    assert all(not p.requires_grad for p in encoder.model.parameters())

    v1 = encoder.encode(["paper one", "paper two"], batch_size=1)
    v2 = encoder.encode(["paper one", "paper two"], batch_size=2)
    assert v1.dtype == np.float32
    assert v1.shape == (2, 16)
    np.testing.assert_allclose(v1, v2, atol=1e-6)
    norms = np.linalg.norm(v1, axis=1)
    assert np.all((norms >= 0.9999) & (norms <= 1.0001))


def test_embedding_store_idempotency_and_partial_update(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "ml-features")
    encoder = DeterministicMockEncoder(dim=32, encoder_version="mock32@v1")
    d1 = date(2026, 10, 5)

    works = pl.DataFrame(
        {
            "work_id": ["W1", "W2"],
            "title": ["Title 1", "Title 2"],
            "abstract": ["Abstract 1", "Abstract 2"],
            "has_abstract": [True, True],
            "publication_date": [d1, d1],
        }
    )

    stats1 = store.upsert_works(works, encoder)
    assert stats1 == {"encoded": 2, "reused": 0, "partitions_written": 1}

    # Re-running the same day must encode 0 works and keep 2 unique rows
    stats2 = store.upsert_works(works, encoder)
    assert stats2 == {"encoded": 0, "reused": 2, "partitions_written": 0}

    part = store.read_partition(encoder.encoder_version, d1)
    assert part is not None
    assert part.height == 2
    assert part["work_id"].n_unique() == 2

    # Updating abstract of W2 only re-encodes W2
    updated_works = works.with_columns(
        pl.when(pl.col("work_id") == "W2")
        .then(pl.lit("Updated Abstract 2"))
        .otherwise(pl.col("abstract"))
        .alias("abstract")
    )
    stats3 = store.upsert_works(updated_works, encoder)
    assert stats3 == {"encoded": 1, "reused": 1, "partitions_written": 1}

    part_after = store.read_partition(encoder.encoder_version, d1)
    assert part_after is not None
    assert part_after.height == 2
    assert part_after["work_id"].n_unique() == 2

    w1_before = part.filter(pl.col("work_id") == "W1")["text_hash"].item()
    w1_after = part_after.filter(pl.col("work_id") == "W1")["text_hash"].item()
    w2_before = part.filter(pl.col("work_id") == "W2")["text_hash"].item()
    w2_after = part_after.filter(pl.col("work_id") == "W2")["text_hash"].item()
    assert w1_before == w1_after
    assert w2_before != w2_after


class _FakeMinIO:
    """In-memory S3/MinIO fake matching botocore ClientError semantics."""

    def __init__(self, buckets: set[str], error_code: str | None = None) -> None:
        self.buckets = set(buckets)
        self.objects: dict[tuple[str, str], bytes] = {}
        self.error_code = error_code

    def get_object(self, Bucket: str, Key: str) -> dict:
        import io

        from botocore.exceptions import ClientError

        if self.error_code is not None:
            raise ClientError({"Error": {"Code": self.error_code, "Message": Key}}, "GetObject")
        if Bucket not in self.buckets:
            raise ClientError({"Error": {"Code": "NoSuchBucket", "Message": Bucket}}, "GetObject")
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": Key}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:
        from botocore.exceptions import ClientError

        if self.error_code is not None:
            raise ClientError({"Error": {"Code": self.error_code, "Message": Key}}, "PutObject")
        if Bucket not in self.buckets:
            raise ClientError({"Error": {"Code": "NoSuchBucket", "Message": Bucket}}, "PutObject")
        self.objects[(Bucket, Key)] = bytes(Body)


def test_s3_minio_gold_loading_and_embedding_store_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from botocore.exceptions import ClientError

    from ml.embeddings.s3_io import default_s3_client, parse_s3_uri

    assert parse_s3_uri("s3://ml-features/embeddings/a.parquet") == (
        "ml-features",
        "embeddings/a.parquet",
    )
    with pytest.raises(ValueError):
        parse_s3_uri("s3://bucket-only")

    # Verify MinIO env vars route through ScholarStream's MinIO s3_client builder
    monkeypatch.setenv("MINIO_ROOT_USER", "minioadmin")
    monkeypatch.setenv("MINIO_ROOT_PASSWORD", "miniosecret")
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://minio:9000")
    with patch("ml.embeddings.s3_io.minio_s3_client", return_value="minio_client_sentinel") as mocked:
        assert default_s3_client() == "minio_client_sentinel"
        mocked.assert_called_once()

    # Seed FakeMinIO with the sample Gold Parquet tables
    local_gold = tmp_path / "gold"
    _write_sample_gold(local_gold)
    s3 = _FakeMinIO(buckets={"gold", "ml-features"})
    for parquet_file in local_gold.glob("*.parquet"):
        s3.put_object(Bucket="gold", Key=parquet_file.name, Body=parquet_file.read_bytes())

    cfg = VIGILConfig(require_abstract=True, language="en")
    works, removed = load_gold_works_for_embedding("s3://gold", cfg, s3=s3)
    assert works["work_id"].to_list() == ["W1"]
    assert removed == ["T_MOVED"]

    # Missing dim_topic_history on S3 (NoSuchKey) must gracefully return removed == []
    del s3.objects[("gold", "dim_topic_history.parquet")]
    works_no_hist, removed_no_hist = load_gold_works_for_embedding("s3://gold", cfg, s3=s3)
    assert works_no_hist["work_id"].to_list() == ["W1"]
    assert removed_no_hist == []

    # First run on s3://ml-features (partition not yet created -> NoSuchKey -> None -> write)
    encoder = DeterministicMockEncoder(dim=16, encoder_version="mock16@v1")
    store = EmbeddingStore("s3://ml-features", s3=s3)
    stats1 = store.upsert_works(works, encoder)
    assert stats1 == {"encoded": 1, "reused": 0, "partitions_written": 1}

    # Re-run on s3://ml-features reuses cached embedding idempotently
    stats2 = store.upsert_works(works, encoder)
    assert stats2 == {"encoded": 0, "reused": 1, "partitions_written": 0}

    part = store.read_partition(encoder.encoder_version, date(2026, 10, 5))
    assert part is not None and part.height == 1

    # Non-404 errors (AccessDenied / NoSuchBucket) must propagate, never be swallowed
    denied_store = EmbeddingStore("s3://ml-features", s3=_FakeMinIO({"ml-features"}, error_code="AccessDenied"))
    with pytest.raises(ClientError):
        denied_store.read_partition(encoder.encoder_version, date(2026, 10, 5))

    missing_bucket_store = EmbeddingStore("s3://missing-bucket", s3=s3)
    with pytest.raises(ClientError):
        missing_bucket_store.upsert_works(works, encoder)
