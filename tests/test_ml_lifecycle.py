"""Unit tests for Step 5: VIGILRunner 3-phase lifecycle, registry bundle, stress test, and benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from ml.certification.pace import PACEEngine
from ml.config import VIGILConfig
from ml.evaluation import (
    ALL_BENCHMARK_METHODS,
    compute_metrics,
    format_benchmark_csv,
    format_benchmark_markdown,
    run_ablation_benchmark,
    run_finite_sample_stress_test,
    run_multi_seed_benchmark,
)
from ml.firewall.oracle import CappedLabelOracle
from ml.firewall.stream import DataFirewall, TopicSchedule, iter_phase_rounds
from ml.learners import L3ALearner
from ml.lifecycle import CertificateRegistry, VIGILRunner


def _make_3phase_synthetic(
    n_per_phase: int = 1600,
    dim: int = 16,
    seed: int = 21,
) -> tuple[TopicSchedule, dict[int, list[str]], dict[int, np.ndarray], dict[tuple[str, str], int]]:
    rng = np.random.default_rng(seed)
    schedule = TopicSchedule(
        phases=(("T1", "T2"), ("T3",), ("T4",)),
        removed_topics=("T_REM",),
        dataset_version="synth_v1",
    )
    w_map = {tid: rng.standard_normal(dim).astype(np.float32) for tid in ("T1", "T2", "T3", "T4")}
    wids_by_phase: dict[int, list[str]] = {}
    embs_by_phase: dict[int, np.ndarray] = {}
    gt: dict[tuple[str, str], int] = {}

    for p in range(1, 4):
        x = rng.standard_normal((n_per_phase, dim)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        wids = [f"P{p}_W{i}" for i in range(n_per_phase)]
        wids_by_phase[p] = wids
        embs_by_phase[p] = x
        for tid, w in w_map.items():
            lbls = (x @ w > 0.35).astype(np.int8)
            for wid, lbl in zip(wids, lbls, strict=True):
                gt[(wid, tid)] = int(lbl)

    return schedule, wids_by_phase, embs_by_phase, gt


def test_vigil_runner_3_phases_and_bundle_roundtrip(tmp_path: Path) -> None:
    schedule, wids_by_p, embs_by_p, gt = _make_3phase_synthetic(n_per_phase=1600, dim=16)
    cfg = VIGILConfig(embedding_dim=16, encoder_version="mock16@v1", beta=0.10)
    learner = L3ALearner(embedding_dim=16)
    pace = PACEEngine(alpha=cfg.alpha, alpha_0=cfg.alpha_0, delta=cfg.delta, beta=cfg.beta)
    firewall = DataFirewall(exam_fraction=0.25)
    oracle = CappedLabelOracle(beta=cfg.beta, ground_truth=gt)
    registry = CertificateRegistry()

    runner = VIGILRunner(
        config=cfg,
        learner=learner,
        pace=pace,
        firewall=firewall,
        oracle=oracle,
        registry=registry,
        learner_type="l3a",
    )

    all_records = []
    for p in range(1, 4):
        rounds = iter_phase_rounds(
            phase_id=p,
            work_ids=wids_by_p[p],
            embeddings=embs_by_p[p],
            ground_truth_labels=gt,
            schedule=schedule,
            round_size=800,
        )
        recs = runner.run_phase(
            phase_id=p,
            new_topics=schedule.current_topics(p),
            rounds=rounds,
            ground_truth=gt,
            removed_topics=schedule.removed_topics,
            dataset_version=schedule.dataset_version,
        )
        all_records.extend(recs)
        assert firewall.learning_ids.isdisjoint(firewall.open_exam_ids)
        for tid in schedule.seen_topics(p):
            assert oracle.queries_used(p, tid) <= oracle.hard_cap(p)

    summary = compute_metrics(all_records, removed_topics_count=len(schedule.removed_topics))
    assert summary.total_class_rounds > 0
    assert summary.exposure <= cfg.alpha + 0.05
    assert summary.removed_topics_count == 1

    # Save and reload serving bundle
    bundle_dir = tmp_path / "bundle"
    registry.save_bundle(bundle_dir, cfg.encoder_version, "l3a", schedule.dataset_version)
    manifest, pairs = CertificateRegistry.load_bundle(bundle_dir)
    assert manifest["phase_id"] == 3
    assert manifest["removed_topics"] == ["T_REM"]
    assert len(pairs) >= 1
    for cert, scorer in pairs.values():
        assert cert.phase_id == 3
        scores = scorer.score(embs_by_p[3][:10], cert.topic_id)
        assert scores.shape == (10,)


def test_finite_sample_stress_test_zero_flagged() -> None:
    results = run_finite_sample_stress_test(
        n_exams=(600,),
        pos_rates=(0.05, 0.20),
        etas=(0.05, 0.01),
        inversions=(False, True),
        n_trials=120,
        seed=9,
    )
    assert len(results) == 8
    assert sum(1 for r in results if r.flagged) == 0


def test_ablation_benchmark_all_six_methods_markdown_and_csv() -> None:
    schedule, wids_by_p, embs_by_p, gt = _make_3phase_synthetic(n_per_phase=1200, dim=16, seed=3)
    cfg = VIGILConfig(embedding_dim=16, encoder_version="mock16@v1", beta=0.10)
    rows = run_ablation_benchmark(
        schedule=schedule,
        work_ids_by_phase=wids_by_p,
        embeddings_by_phase=embs_by_p,
        ground_truth=gt,
        learner_factory=lambda: L3ALearner(embedding_dim=16),
        config=cfg,
        round_size=600,
    )
    assert tuple(r.method for r in rows) == ALL_BENCHMARK_METHODS
    by_method = {r.method: r for r in rows}

    # Baseline and +PACE make zero old-class oracle queries
    assert by_method["Baseline"].queries_per_item == 0.0
    assert by_method["+PACE"].queries_per_item == 0.0
    # Full-label NP is the reference denominator for Kept
    assert by_method["Full-label NP"].summary.kept == pytest.approx(1.0)
    assert by_method["VIGIL"].summary.kept is not None
    assert by_method["VIGIL"].queries_per_item < by_method["Full-label NP"].queries_per_item

    md = format_benchmark_markdown(rows)
    for method in ALL_BENCHMARK_METHODS:
        assert f"| {method} |" in md

    csv_out = format_benchmark_csv(rows)
    header = csv_out.splitlines()[0].split(",")
    assert header == [
        "learner",
        "beta",
        "n_seeds",
        "method",
        "r_round",
        "r_end",
        "test_valid_recall",
        "kept",
        "exposure",
        "detectably_wrong",
        "served_share",
        "queries_per_item",
        "removed_topics_count",
    ]
    assert len(csv_out.splitlines()) == 1 + len(ALL_BENCHMARK_METHODS)


def test_vigil_reduces_exposure_vs_baseline_under_phase_shift_and_multi_seed() -> None:
    # Construct a 3-phase stream where later phases shift upward along old topic directions,
    # causing reused Phase-1 thresholds (Baseline) to violate FPR > alpha while VIGIL recalibrates.
    rng = np.random.default_rng(42)
    dim = 16
    n_per_phase = 1400
    schedule = TopicSchedule(
        phases=(("T1", "T2"), ("T3",), ("T4",)),
        removed_topics=("T_REM",),
        dataset_version="shift_v1",
    )
    w_map = {}
    for tid in ("T1", "T2", "T3", "T4"):
        v = rng.standard_normal(dim).astype(np.float32)
        w_map[tid] = v / np.linalg.norm(v)

    drift_dir = (w_map["T1"] + w_map["T2"]).astype(np.float32)
    drift_dir /= np.linalg.norm(drift_dir)

    wids_by_p: dict[int, list[str]] = {}
    embs_by_p: dict[int, np.ndarray] = {}
    gt: dict[tuple[str, str], int] = {}

    for p in range(1, 4):
        x = rng.standard_normal((n_per_phase, dim)).astype(np.float32)
        if p >= 2:
            # Covariate shift in later phases pushes old-class negative scores upward
            x = x + 1.1 * drift_dir[None, :]
        x /= np.linalg.norm(x, axis=1, keepdims=True)

        wids = [f"S{p}_W{i}" for i in range(n_per_phase)]
        wids_by_p[p] = wids
        embs_by_p[p] = x
        for tid, w in w_map.items():
            # True boundary shifts with phase law so true prevalence stays controlled
            cutoff = 0.35 if (p == 1 or tid not in ("T1", "T2")) else 0.65
            lbls = (x @ w > cutoff).astype(np.int8)
            for wid, lbl in zip(wids, lbls, strict=True):
                gt[(wid, tid)] = int(lbl)

    cfg = VIGILConfig(embedding_dim=dim, encoder_version="mock16@v1", alpha=0.10, beta=0.10)
    rows = run_multi_seed_benchmark(
        schedule=schedule,
        work_ids_by_phase=wids_by_p,
        embeddings_by_phase=embs_by_p,
        ground_truth=gt,
        config=cfg,
        learner_names=("l3a", "ranpac_ml", "wps"),
        betas=(0.05, 0.10),
        seeds=(0, 1),
        round_size=700,
    )
    # 3 learners * 2 betas * 6 methods = 36 rows
    assert len(rows) == 36
    md = format_benchmark_markdown(rows)
    assert "| Learner | Beta | Method |" in md

    for learner_name in ("l3a", "ranpac_ml", "wps"):
        base_row = next(
            r for r in rows if r.learner == learner_name and r.beta == 0.10 and r.method == "Baseline"
        )
        vigil_row = next(
            r for r in rows if r.learner == learner_name and r.beta == 0.10 and r.method == "VIGIL"
        )
        assert base_row.summary.exposure > 0.25
        assert vigil_row.summary.exposure < base_row.summary.exposure - 0.20
        assert vigil_row.summary.exposure <= cfg.alpha + 0.05


def test_run_kaggle_pipeline_mock_smoke(tmp_path: Path) -> None:
    from datetime import date

    import polars as pl

    from ml.evaluation.run_kaggle import run_kaggle_pipeline

    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    n = 120
    d1 = date(2026, 10, 5)
    wids = [f"W{i:04d}" for i in range(n)]

    pl.DataFrame(
        {
            "work_id": wids,
            "title": [f"Paper {i}" for i in range(n)],
            "abstract": [f"Abstract {i}" for i in range(n)],
            "has_abstract": [True] * n,
            "publication_date": [d1] * n,
            "work_type": ["article"] * n,
            "language": ["en"] * n,
            "is_retracted": [False] * n,
        }
    ).write_parquet(gold_dir / "dim_works.parquet")

    topic_col = ["T1" if i % 2 == 0 else "T2" for i in range(n)]
    pl.DataFrame(
        {
            "work_id": wids,
            "topic_id": topic_col,
            "publication_date": [d1] * n,
            "rank": [1] * n,
            "score": [0.9] * n,
            "is_primary": [True] * n,
        }
    ).write_parquet(gold_dir / "fact_work_topics.parquet")

    pl.DataFrame({"topic_id": ["T1", "T2"], "field_id": ["17", "17"]}).write_parquet(
        gold_dir / "dim_topics.parquet"
    )

    out_dir = tmp_path / "kaggle_out"
    tables = run_kaggle_pipeline(
        gold_dir=gold_dir,
        output_dir=out_dir,
        encoder_kind="mock",
        learner_names=("l3a",),
        base_topics=1,
        step_topics=1,
        min_topic_works=10,
        round_size=30,
        embedding_dim=16,
    )
    assert "l3a" in tables
    assert (out_dir / "vigil_bundle" / "manifest.json").exists()


def test_daily_embeddings_and_vigil_round_runners_end_to_end(tmp_path: Path) -> None:
    from datetime import date

    import polars as pl

    from api.predictor import VIGILPredictor
    from ml.embeddings import DeterministicMockEncoder
    from ml.embeddings.run import run_daily_embeddings
    from ml.lifecycle.run_round import run_vigil_round_pipeline

    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    features_dir = tmp_path / "ml-features"
    bundle_dir = tmp_path / "vigil_bundle"

    d1, d2 = date(2026, 10, 5), date(2026, 10, 6)
    n = 1600
    wids = [f"W{i:04d}" for i in range(n)]
    days = [d1 if i < n // 2 else d2 for i in range(n)]

    pl.DataFrame(
        {
            "work_id": wids,
            "title": [f"Paper {i}" for i in range(n)],
            "abstract": [f"Abstract {i} about systems" for i in range(n)],
            "has_abstract": [True] * n,
            "publication_date": days,
            "work_type": ["article"] * n,
            "language": ["en"] * n,
            "is_retracted": [False] * n,
        }
    ).write_parquet(gold_dir / "dim_works.parquet")

    topic_col = ["T1" if i % 4 == 0 else "T2" for i in range(n)]
    pl.DataFrame(
        {
            "work_id": wids,
            "topic_id": topic_col,
            "publication_date": days,
            "rank": [1] * n,
            "score": [0.9] * n,
            "is_primary": [True] * n,
        }
    ).write_parquet(gold_dir / "fact_work_topics.parquet")

    pl.DataFrame({"topic_id": ["T1", "T2"], "field_id": ["17", "17"]}).write_parquet(
        gold_dir / "dim_topics.parquet"
    )

    cfg = VIGILConfig(embedding_dim=16, encoder_version="mock+hash@v1")
    embed_res = run_daily_embeddings(
        gold_root=gold_dir,
        features_root=features_dir,
        encoder_kind="mock",
        config=cfg,
    )
    assert embed_res["encoded"] == n
    assert len(embed_res["days"]) == 2

    # Second run reuses all cached vectors
    embed_res_2 = run_daily_embeddings(
        gold_root=gold_dir,
        features_root=features_dir,
        encoder_kind="mock",
        config=cfg,
    )
    assert embed_res_2["encoded"] == 0
    assert embed_res_2["reused"] == n

    round_res = run_vigil_round_pipeline(
        gold_root=gold_dir,
        features_root=features_dir,
        bundle_dir=bundle_dir,
        learner_type="l3a",
        base_topics=1,
        step_topics=1,
        min_topic_works=20,
        round_size=400,
        config=cfg,
    )
    assert round_res["status"] == "certified"
    assert round_res["total_works"] == n
    assert round_res["num_phases"] == 2
    assert (bundle_dir / "manifest.json").exists()

    predictor = VIGILPredictor.from_bundle(
        bundle_dir,
        encoder=DeterministicMockEncoder(dim=16, encoder_version="mock+hash@v1"),
    )
    resp = predictor.predict("Paper 0", "Abstract 0 about systems")
    assert resp.phase_id == 2
