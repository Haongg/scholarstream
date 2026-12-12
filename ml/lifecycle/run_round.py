"""CLI and programmatic runner for a VIGIL continual learning & certification round.

Loads CS-scoped works from Gold + cached vectors from EmbeddingStore, constructs the TopicSchedule
(excluding removed topics), runs VIGILRunner across phases/rounds, persists the Serving bundle
locally for FastAPI, and optionally logs artifacts & metrics to MLflow.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml.certification.pace import PACEEngine
from ml.config import VIGILConfig
from ml.embeddings.formatter import load_gold_works_for_embedding
from ml.embeddings.run import build_encoder
from ml.embeddings.s3_io import default_s3_client, is_s3_uri, read_parquet_uri
from ml.embeddings.store import EmbeddingStore
from ml.embeddings.text_encoder import TextEncoderProtocol
from ml.evaluation.metrics import compute_metrics
from ml.firewall.oracle import CappedLabelOracle
from ml.firewall.stream import DataFirewall, build_topic_schedule, iter_phase_rounds
from ml.learners import L3ALearner, RanPACMLLearner, WPSLearner
from ml.learners.base import FrozenFeatureLearner
from ml.lifecycle.registry import CertificateRegistry
from ml.lifecycle.runner import VIGILRunner


def _make_learner(name: str, dim: int) -> FrozenFeatureLearner:
    if name == "l3a":
        return L3ALearner(embedding_dim=dim)
    if name == "ranpac_ml":
        return RanPACMLLearner(embedding_dim=dim, projection_dim=2048)
    if name == "wps":
        return WPSLearner(embedding_dim=dim, projection_dim=1024)
    raise ValueError(f"Unsupported learner type: {name!r}")


def _load_or_compute_embeddings(
    store: EmbeddingStore,
    works_df: pl.DataFrame,
    encoder_version: str,
    encoder: TextEncoderProtocol | None = None,
    batch_size: int = 32,
) -> tuple[list[str], np.ndarray]:
    if encoder is not None:
        store.upsert_works(works_df, encoder, batch_size=batch_size)

    ordered = works_df.sort(["publication_date", "work_id"])
    dates = ordered["publication_date"].unique(maintain_order=True).to_list()
    parts = [store.read_partition(encoder_version, d) for d in dates]
    valid_parts = [p for p in parts if p is not None and not p.is_empty()]
    if not valid_parts:
        raise RuntimeError(
            f"No cached embeddings found in {store.root_uri} for encoder_version={encoder_version!r}"
        )

    emb_df = pl.concat(valid_parts, how="vertical").select(["work_id", "embedding"])
    joined = ordered.select(["work_id"]).join(emb_df, on="work_id", how="inner", maintain_order="left")
    if joined.is_empty():
        raise RuntimeError("No Gold work_ids matched cached embeddings in EmbeddingStore")

    work_ids = joined["work_id"].to_list()
    embeddings = np.asarray(joined["embedding"].to_list(), dtype=np.float32)
    return work_ids, embeddings


def run_vigil_round_pipeline(
    gold_root: str | Path = "s3://gold",
    features_root: str | Path = "s3://ml-features",
    bundle_dir: str | Path = "/tmp/vigil_bundle",
    learner_type: str = "l3a",
    encoder_kind: str | None = None,
    encoder: TextEncoderProtocol | None = None,
    base_topics: int = 20,
    step_topics: int = 10,
    min_topic_works: int = 50,
    round_size: int = 1000,
    mlflow_tracking_uri: str | None = None,
    config: VIGILConfig | None = None,
    s3: Any | None = None,
) -> dict[str, Any]:
    """Execute VIGIL continual learning & certification over Gold + EmbeddingStore and save Serving bundle."""
    gold_str = str(gold_root).rstrip("/")
    client = s3
    if client is None and (is_s3_uri(gold_str) or is_s3_uri(features_root)):
        client = default_s3_client()

    base_cfg = config or VIGILConfig()
    enc = encoder or (build_encoder(encoder_kind, base_cfg) if encoder_kind else None)
    cfg = (
        VIGILConfig(
            encoder_id=base_cfg.encoder_id,
            adapter_name=base_cfg.adapter_name,
            adapter_task=base_cfg.adapter_task,
            encoder_version=enc.encoder_version if enc is not None else base_cfg.encoder_version,
            max_length=base_cfg.max_length,
            embedding_dim=enc.dim if enc is not None else base_cfg.embedding_dim,
            l2_normalize=base_cfg.l2_normalize,
            require_abstract=base_cfg.require_abstract,
            language=base_cfg.language,
            scope_field_id=base_cfg.scope_field_id,
            allowed_work_types=base_cfg.allowed_work_types,
            alpha=base_cfg.alpha,
            alpha_0=base_cfg.alpha_0,
            delta=base_cfg.delta,
            beta=base_cfg.beta,
            spending_rule=base_cfg.spending_rule,
        )
        if enc is not None
        else base_cfg
    )

    works_df, removed_topics = load_gold_works_for_embedding(gold_str, cfg, s3=client)
    if works_df.is_empty():
        raise RuntimeError(f"No CS-scoped works found in Gold at {gold_str}")

    latest_pub = works_df["publication_date"].max()
    latest_day_str = (
        latest_pub.isoformat() if isinstance(latest_pub, date) else str(latest_pub)
    )
    dataset_version = f"gold_{latest_day_str}"

    store = EmbeddingStore(features_root, s3=client)
    work_ids, embeddings = _load_or_compute_embeddings(
        store=store,
        works_df=works_df,
        encoder_version=cfg.encoder_version,
        encoder=enc,
    )

    emb_dim = int(embeddings.shape[1])
    fact_topics = read_parquet_uri(f"{gold_str}/fact_work_topics.parquet", s3=client)
    dim_topics = read_parquet_uri(f"{gold_str}/dim_topics.parquet", s3=client)
    assert fact_topics is not None and dim_topics is not None

    scoped_fact = fact_topics.filter(pl.col("work_id").is_in(work_ids))
    schedule = build_topic_schedule(
        fact_work_topics=scoped_fact,
        dim_topics=dim_topics,
        removed_topics=removed_topics,
        base_count=base_topics,
        step_count=step_topics,
        min_topic_works=min_topic_works,
        scope_field_id=cfg.scope_field_id,
        dataset_version=dataset_version,
    )

    scheduled_set = set(schedule.seen_topics(schedule.num_phases))
    gt_rows = scoped_fact.filter(pl.col("topic_id").is_in(list(scheduled_set))).select(
        ["work_id", "topic_id"]
    )
    ground_truth: dict[tuple[str, str], int] = {
        (row["work_id"], row["topic_id"]): 1 for row in gt_rows.to_dicts()
    }

    n_total = len(work_ids)
    chunk = max(1, n_total // schedule.num_phases)
    registry = CertificateRegistry()
    oracle = CappedLabelOracle(beta=cfg.beta, ground_truth=ground_truth)
    firewall = DataFirewall(exam_fraction=0.25)
    pace = PACEEngine(
        alpha=cfg.alpha,
        alpha_0=cfg.alpha_0,
        delta=cfg.delta,
        beta=cfg.beta,
        spending_rule=cfg.spending_rule,
    )
    runner = VIGILRunner(
        config=cfg,
        learner=_make_learner(learner_type, emb_dim),
        pace=pace,
        firewall=firewall,
        oracle=oracle,
        registry=registry,
        learner_type=learner_type,
    )

    all_records = []
    for p in range(1, schedule.num_phases + 1):
        start = (p - 1) * chunk
        end = n_total if p == schedule.num_phases else p * chunk
        p_wids = work_ids[start:end]
        p_embs = embeddings[start:end]
        rounds = iter_phase_rounds(p, p_wids, p_embs, ground_truth, schedule, round_size=round_size)
        recs = runner.run_phase(
            phase_id=p,
            new_topics=schedule.current_topics(p),
            rounds=rounds,
            ground_truth=ground_truth,
            removed_topics=schedule.removed_topics,
            dataset_version=dataset_version,
        )
        all_records.extend(recs)

    summary = compute_metrics(all_records, removed_topics_count=len(schedule.removed_topics))
    total_queries = sum(
        oracle.queries_used(p, tid)
        for p in range(1, schedule.num_phases + 1)
        for tid in schedule.old_topics(p)
    )
    queries_per_item = total_queries / max(n_total, 1)

    manifest_path = registry.save_bundle(
        bundle_dir=bundle_dir,
        encoder_version=cfg.encoder_version,
        learner_type=learner_type,
        dataset_version=dataset_version,
        mlflow_tracking_uri=mlflow_tracking_uri or None,
        extra_params={
            "alpha": cfg.alpha,
            "alpha_0": cfg.alpha_0,
            "delta": cfg.delta,
            "beta": cfg.beta,
            "spending_rule": cfg.spending_rule,
            "base_topics": base_topics,
            "step_topics": step_topics,
            "min_topic_works": min_topic_works,
            "round_size": round_size,
            "num_phases": schedule.num_phases,
            "total_works": n_total,
        },
        extra_metrics={
            "r_round": summary.r_round,
            "r_end": summary.r_end,
            "test_valid_recall": summary.test_valid_recall,
            "exposure": summary.exposure,
            "detectably_wrong": float(summary.detectably_wrong),
            "served_share": summary.served_share,
            "queries_per_item": queries_per_item,
        },
    )

    return {
        "status": "certified",
        "bundle_dir": str(Path(bundle_dir)),
        "manifest_path": str(manifest_path),
        "dataset_version": dataset_version,
        "latest_publication_date": latest_day_str,
        "encoder_version": cfg.encoder_version,
        "learner_type": learner_type,
        "num_phases": schedule.num_phases,
        "total_works": n_total,
        "active_topics": len(registry.active_topic_ids()),
        "served_certificates": len(registry.active_serving_pairs()),
        "removed_topics_count": len(schedule.removed_topics),
        "r_round": round(summary.r_round, 4),
        "r_end": round(summary.r_end, 4),
        "test_valid_recall": round(summary.test_valid_recall, 4),
        "exposure": round(summary.exposure, 4),
        "detectably_wrong": summary.detectably_wrong,
        "served_share": round(summary.served_share, 4),
        "queries_per_item": round(queries_per_item, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a VIGIL certification round on Gold + EmbeddingStore.")
    parser.add_argument("--gold-root", default="s3://gold")
    parser.add_argument("--features-root", default="s3://ml-features")
    parser.add_argument("--bundle-dir", default="/tmp/vigil_bundle")
    parser.add_argument("--learner", choices=["l3a", "ranpac_ml", "wps"], default="l3a")
    parser.add_argument("--encoder", choices=["specter2", "bge", "mock"], default=None)
    parser.add_argument("--base-topics", type=int, default=20)
    parser.add_argument("--step-topics", type=int, default=10)
    parser.add_argument("--min-topic-works", type=int, default=50)
    parser.add_argument("--round-size", type=int, default=1000)
    parser.add_argument("--mlflow-tracking-uri", default=None)
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON summary")
    args = parser.parse_args()

    result = run_vigil_round_pipeline(
        gold_root=args.gold_root,
        features_root=args.features_root,
        bundle_dir=args.bundle_dir,
        learner_type=args.learner,
        encoder_kind=args.encoder,
        base_topics=args.base_topics,
        step_topics=args.step_topics,
        min_topic_works=args.min_topic_works,
        round_size=args.round_size,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result), encoding="utf-8")
    else:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
