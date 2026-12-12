"""Unit tests for Step 3: L3A, RanPAC-ML, and WPS frozen-feature continual learners."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")
from sklearn.metrics import roc_auc_score

from ml.learners import (
    L3ALearner,
    LinearFrozenScorer,
    RanPACMLLearner,
    WPSFrozenScorer,
    WPSLearner,
)


def _make_linear_dataset(
    n_samples: int = 400,
    dim: int = 64,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_samples, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    w1 = rng.standard_normal(dim).astype(np.float32)
    w2 = rng.standard_normal(dim).astype(np.float32)
    y = {
        "T1": (x @ w1 > 0.1).astype(np.int8),
        "T2": (x @ w2 > 0.1).astype(np.int8),
    }
    return x, y


def test_l3a_batch_invariance_and_cpu_speed() -> None:
    x, y = _make_linear_dataset(n_samples=300, dim=32, seed=1)

    m_single = L3ALearner(embedding_dim=32)
    m_single.register_phase_topics(["T1", "T2"])
    m_single.update(x, y)

    m_split = L3ALearner(embedding_dim=32)
    m_split.register_phase_topics(["T1", "T2"])
    m_split.update(x[:120], {k: v[:120] for k, v in y.items()})
    m_split.update(x[120:], {k: v[120:] for k, v in y.items()})

    s1 = m_single.snapshot().score_all(x)
    s2 = m_split.snapshot().score_all(x)
    for tid in ("T1", "T2"):
        np.testing.assert_allclose(s1[tid], s2[tid], atol=1e-5)

    # Speed check: 10,000 x 768 on CPU < 1 second
    rng = np.random.default_rng(7)
    big_x = rng.standard_normal((10_000, 768)).astype(np.float32)
    big_y = {"T1": (rng.random(10_000) > 0.5).astype(np.int8)}
    fast = L3ALearner(embedding_dim=768)
    fast.register_phase_topics(["T1"])
    t0 = time.perf_counter()
    fast.update(big_x, big_y)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0


def test_ranpac_outperforms_linear_on_xor() -> None:
    rng = np.random.default_rng(12)
    n = 600
    x = rng.standard_normal((n, 4)).astype(np.float32)
    y_xor = ((x[:, 0] * x[:, 1]) > 0).astype(np.int8)

    l3a = L3ALearner(embedding_dim=4)
    l3a.register_phase_topics(["XOR"])
    l3a.update(x[:400], {"XOR": y_xor[:400]})
    auc_l3a = roc_auc_score(y_xor[400:], l3a.snapshot().score(x[400:], "XOR"))

    ranpac = RanPACMLLearner(embedding_dim=4, projection_dim=512, projection_seed=42)
    ranpac.register_phase_topics(["XOR"])
    ranpac.update(x[:400], {"XOR": y_xor[:400]})
    auc_ranpac = roc_auc_score(y_xor[400:], ranpac.snapshot().score(x[400:], "XOR"))

    assert auc_ranpac > 0.85
    assert auc_ranpac > auc_l3a + 0.15


@pytest.mark.parametrize(
    "factory",
    [
        lambda: L3ALearner(embedding_dim=64),
        lambda: RanPACMLLearner(embedding_dim=64, projection_dim=256, projection_seed=99),
        lambda: WPSLearner(embedding_dim=64, projection_dim=256, projection_seed=99),
    ],
)
def test_learners_immutability_auc_save_load_and_removed_topics(factory, tmp_path: Path) -> None:
    x_train, y_train = _make_linear_dataset(n_samples=400, dim=64, seed=3)
    x_test, y_test = _make_linear_dataset(n_samples=200, dim=64, seed=4)
    # Use same hyperplane by generating together
    x_all, y_all = _make_linear_dataset(n_samples=600, dim=64, seed=5)
    x_train, x_test = x_all[:400], x_all[400:]
    y_train = {k: v[:400] for k, v in y_all.items()}
    y_test = {k: v[400:] for k, v in y_all.items()}

    learner = factory()
    learner.register_phase_topics(["T1", "T2"])
    learner.update(x_train, y_train)

    snap = learner.snapshot()
    scores_before = snap.score_all(x_test)

    for tid in ("T1", "T2"):
        auc = roc_auc_score(y_test[tid], scores_before[tid])
        assert auc > 0.85

    # Mutate learner in Phase 2 (remove T2, add T3); snapshot must remain immutable
    learner.register_phase_topics(["T3"], removed_topic_ids=["T2"])
    learner.update(x_train, {"T3": y_train["T1"]})
    scores_after = snap.score_all(x_test)
    for tid in ("T1", "T2"):
        np.testing.assert_array_equal(scores_before[tid], scores_after[tid])

    snap2 = learner.snapshot()
    assert "T2" not in snap2.score_all(x_test)
    assert set(snap2.topic_ids) == {"T1", "T3"}

    # Save and load round-trip
    out_path = tmp_path / "scorer.npz"
    snap2.save(out_path)
    loader_cls = WPSFrozenScorer if isinstance(snap2, WPSFrozenScorer) else LinearFrozenScorer
    reloaded = loader_cls.load(out_path)
    assert reloaded.topic_ids == snap2.topic_ids
    for tid in snap2.topic_ids:
        np.testing.assert_allclose(reloaded.score(x_test, tid), snap2.score(x_test, tid), atol=1e-6)


def test_wps_small_sample_numerical_stability() -> None:
    rng = np.random.default_rng(11)
    # n=10 < d=768
    x = rng.standard_normal((10, 768)).astype(np.float32)
    y = {"T1": np.array([1, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.int8)}

    wps = WPSLearner(embedding_dim=768, projection_dim=256)
    wps.register_phase_topics(["T1"])
    wps.update(x, y)

    scores = wps.snapshot().score(x, "T1")
    assert scores.shape == (10,)
    assert not np.isnan(scores).any()
    assert not np.isinf(scores).any()
