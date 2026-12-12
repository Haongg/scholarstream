"""End-to-end Kaggle / local runner for Gold -> Frozen Text Embeddings -> VIGIL Benchmark & Bundle."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from ml.certification.pace import PACEEngine
from ml.config import VIGILConfig
from ml.embeddings import (
    DeterministicMockEncoder,
    EmbeddingStore,
    HuggingFaceMeanPoolEncoder,
    Specter2Encoder,
    TextEncoderProtocol,
    load_gold_works_for_embedding,
)
from ml.embeddings.s3_io import read_parquet_uri
from ml.evaluation.benchmark import format_benchmark_markdown, run_ablation_benchmark
from ml.firewall.oracle import CappedLabelOracle
from ml.firewall.stream import DataFirewall, build_topic_schedule, iter_phase_rounds
from ml.learners import L3ALearner, RanPACMLLearner, WPSLearner
from ml.learners.base import FrozenFeatureLearner
from ml.lifecycle import CertificateRegistry, VIGILRunner


def _build_encoder(kind: str, cfg: VIGILConfig) -> TextEncoderProtocol:
    if kind == "specter2":
        return Specter2Encoder(
            model_id=cfg.encoder_id,
            adapter_name=cfg.adapter_name,
            adapter_task=cfg.adapter_task,
            encoder_version=cfg.encoder_version,
            max_length=cfg.max_length,
            l2_normalize=cfg.l2_normalize,
        )
    if kind == "bge":
        return HuggingFaceMeanPoolEncoder(
            model_id="BAAI/bge-base-en-v1.5",
            encoder_version="bge-base-en-v1.5+mean@v1",
            max_length=cfg.max_length,
            l2_normalize=cfg.l2_normalize,
        )
    if kind == "mock":
        return DeterministicMockEncoder(dim=cfg.embedding_dim, encoder_version="mock+hash@v1")
    raise ValueError(f"Unsupported encoder kind: {kind!r}")


def _learner_factory(name: str, dim: int) -> Callable[[], FrozenFeatureLearner]:
    if name == "l3a":
        return lambda: L3ALearner(embedding_dim=dim)
    if name == "ranpac_ml":
        return lambda: RanPACMLLearner(embedding_dim=dim, projection_dim=2048)
    if name == "wps":
        return lambda: WPSLearner(embedding_dim=dim, projection_dim=1024)
    raise ValueError(f"Unsupported learner: {name!r}")


def _load_aligned_embeddings(
    store: EmbeddingStore,
    works_df: pl.DataFrame,
    encoder_version: str,
) -> tuple[list[str], np.ndarray]:
    """Load cached embeddings aligned with works_df sorted by (publication_date, work_id)."""
    ordered = works_df.sort(["publication_date", "work_id"])
    dates = ordered["publication_date"].unique(maintain_order=True).to_list()
    parts = [store.read_partition(encoder_version, d) for d in dates]
    valid_parts = [p for p in parts if p is not None and not p.is_empty()]
    if not valid_parts:
        raise RuntimeError("No embeddings found in EmbeddingStore after upsert")

    emb_df = pl.concat(valid_parts, how="vertical").select(["work_id", "embedding"])
    joined = ordered.select(["work_id"]).join(emb_df, on="work_id", how="inner", maintain_order="left")
    work_ids = joined["work_id"].to_list()
    embeddings = np.asarray(joined["embedding"].to_list(), dtype=np.float32)
    return work_ids, embeddings


def run_kaggle_pipeline(
    gold_dir: str | Path,
    output_dir: str | Path,
    encoder_kind: str = "specter2",
    learner_names: tuple[str, ...] = ("l3a", "ranpac_ml"),
    base_topics: int = 20,
    step_topics: int = 10,
    min_topic_works: int = 50,
    round_size: int = 1000,
    batch_size: int = 64,
    embedding_dim: int = 768,
) -> dict[str, str]:
    """Run Gold loading, embedding extraction, ablation benchmark, and bundle export."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gold_root = str(gold_dir).rstrip("/")

    cfg = VIGILConfig(embedding_dim=embedding_dim)
    encoder = _build_encoder(encoder_kind, cfg)
    cfg = VIGILConfig(embedding_dim=encoder.dim, encoder_version=encoder.encoder_version)

    print(f"[1/4] Loading Gold works from {gold_root} ...")
    works_df, removed_topics = load_gold_works_for_embedding(gold_root, cfg)
    print(f"      Works in CS scope: {works_df.height:,} | Removed topics: {len(removed_topics)}")

    print(f"[2/4] Encoding with {encoder.encoder_version} ...")
    store = EmbeddingStore(out_path / "ml-features")
    stats = store.upsert_works(works_df, encoder, batch_size=batch_size)
    print(f"      Embedding stats: {stats}")

    work_ids, embeddings = _load_aligned_embeddings(store, works_df, encoder.encoder_version)

    fact_topics = read_parquet_uri(f"{gold_root}/fact_work_topics.parquet")
    dim_topics = read_parquet_uri(f"{gold_root}/dim_topics.parquet")
    assert fact_topics is not None and dim_topics is not None
    schedule = build_topic_schedule(
        fact_work_topics=fact_topics,
        dim_topics=dim_topics,
        removed_topics=removed_topics,
        base_count=base_topics,
        step_count=step_topics,
        min_topic_works=min_topic_works,
        scope_field_id=cfg.scope_field_id,
    )
    print(f"[3/4] Schedule: {schedule.num_phases} phases, total topics={len(schedule.seen_topics(schedule.num_phases))}")

    scheduled_set = set(schedule.seen_topics(schedule.num_phases))
    gt_rows = fact_topics.filter(pl.col("topic_id").is_in(list(scheduled_set))).select(
        ["work_id", "topic_id"]
    )
    ground_truth: dict[tuple[str, str], int] = {
        (row["work_id"], row["topic_id"]): 1 for row in gt_rows.to_dicts()
    }

    # Split chronologically into `schedule.num_phases` equal slices
    n_total = len(work_ids)
    chunk = max(1, n_total // schedule.num_phases)
    wids_by_p: dict[int, list[str]] = {}
    embs_by_p: dict[int, np.ndarray] = {}
    for p in range(1, schedule.num_phases + 1):
        start = (p - 1) * chunk
        end = n_total if p == schedule.num_phases else p * chunk
        wids_by_p[p] = work_ids[start:end]
        embs_by_p[p] = embeddings[start:end]

    print("[4/4] Running VIGIL ablation benchmark & exporting bundle ...")
    tables: dict[str, str] = {}
    for name in learner_names:
        factory = _learner_factory(name, cfg.embedding_dim)
        rows = run_ablation_benchmark(
            schedule=schedule,
            work_ids_by_phase=wids_by_p,
            embeddings_by_phase=embs_by_p,
            ground_truth=ground_truth,
            learner_factory=factory,
            config=cfg,
            round_size=round_size,
        )
        md = format_benchmark_markdown(rows)
        tables[name] = md
        print(f"\n### Learner: {name}\n{md}\n")

    # Export final Serving bundle for the first learner
    primary_name = learner_names[0]
    registry = CertificateRegistry()
    runner = VIGILRunner(
        config=cfg,
        learner=_learner_factory(primary_name, cfg.embedding_dim)(),
        pace=PACEEngine(alpha=cfg.alpha, alpha_0=cfg.alpha_0, delta=cfg.delta, beta=cfg.beta),
        firewall=DataFirewall(exam_fraction=0.25),
        oracle=CappedLabelOracle(beta=cfg.beta, ground_truth=ground_truth),
        registry=registry,
        learner_type=primary_name,
    )
    for p in range(1, schedule.num_phases + 1):
        rounds = iter_phase_rounds(p, wids_by_p[p], embs_by_p[p], ground_truth, schedule, round_size)
        runner.run_phase(
            phase_id=p,
            new_topics=schedule.current_topics(p),
            rounds=rounds,
            ground_truth=ground_truth,
            removed_topics=schedule.removed_topics,
            dataset_version=schedule.dataset_version,
        )

    bundle_path = out_path / "vigil_bundle"
    registry.save_bundle(bundle_path, cfg.encoder_version, primary_name, schedule.dataset_version)
    print(f"Saved Serving bundle to {bundle_path}")
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScholarStream VIGIL pipeline on Gold Parquet.")
    parser.add_argument("--gold-dir", required=True, help="Directory with Gold Parquet tables")
    parser.add_argument("--output-dir", default="/kaggle/working/vigil_out", help="Output directory")
    parser.add_argument("--encoder", choices=["specter2", "bge", "mock"], default="specter2")
    parser.add_argument("--learners", nargs="+", default=["l3a", "ranpac_ml"])
    parser.add_argument("--base-topics", type=int, default=20)
    parser.add_argument("--step-topics", type=int, default=10)
    parser.add_argument("--min-topic-works", type=int, default=50)
    parser.add_argument("--round-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=768)
    args = parser.parse_args()

    run_kaggle_pipeline(
        gold_dir=args.gold_dir,
        output_dir=args.output_dir,
        encoder_kind=args.encoder,
        learner_names=tuple(args.learners),
        base_topics=args.base_topics,
        step_topics=args.step_topics,
        min_topic_works=args.min_topic_works,
        round_size=args.round_size,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
    )


if __name__ == "__main__":
    main()
