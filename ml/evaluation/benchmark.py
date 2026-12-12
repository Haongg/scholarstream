"""Ablation benchmark comparing VIGIL against Baseline, +PACE, +TAIL_H, Uniform NP, and Full-label NP."""

from __future__ import annotations

import argparse
import csv
import io
import math
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ml.certification.bounds import np_threshold
from ml.certification.fpr_zone import select_zone_threshold
from ml.certification.pace import Certificate, PACEEngine
from ml.config import VIGILConfig
from ml.evaluation.metrics import EvaluationSummary, compute_metrics
from ml.firewall.hashing import SALT_TAILH_ANCHOR, select_by_hash
from ml.firewall.oracle import CappedLabelOracle
from ml.firewall.stream import (
    DataFirewall,
    RoundBatch,
    TopicSchedule,
    build_topic_schedule,
    iter_phase_rounds,
)
from ml.learners import L3ALearner, RanPACMLLearner, WPSLearner
from ml.learners.base import FrozenFeatureLearner, FrozenScorer
from ml.lifecycle.registry import CertificateRegistry
from ml.lifecycle.runner import RoundEvalRecord, VIGILRunner

ALL_BENCHMARK_METHODS: tuple[str, ...] = (
    "Baseline",
    "+PACE",
    "+TAIL_H",
    "Uniform NP",
    "Full-label NP",
    "VIGIL",
)


@dataclass(frozen=True)
class BenchmarkRow:
    """Single method row in the Table 1 / Table 3 ablation comparison table."""

    method: str
    summary: EvaluationSummary
    queries_per_item: float
    learner: str = ""
    beta: float | None = None
    n_seeds: int = 1


class _AblationRunner(VIGILRunner):
    """VIGILRunner variant supporting controlled Table 3 / Figure 3 ablation arms.

    Arms:
    - Baseline: reuses prior thresholds on evolved scorers without old-class audit (0 queries).
    - +PACE: suspends old Serving to Held at phase entry and omits old-class audit (0 queries).
    - +TAIL_H: retains uncertified inherited Serving pairs at phase entry until TAIL_H certifies.
    - Uniform NP: PACE lifecycle + uniform anchor-only NP auditor (no adaptive scan) under beta cap.
    - Full-label NP: PACE lifecycle + exact stratified NP using 100% old-class labels (beta = 1.0).
    - VIGIL: full PACE + Held re-certification + TAIL_H adaptive scan + FPR Zone.
    """

    def __init__(self, arm: str, **kwargs) -> None:
        if arm not in ALL_BENCHMARK_METHODS:
            raise ValueError(f"Unknown benchmark arm {arm!r}; expected one of {ALL_BENCHMARK_METHODS}")
        super().__init__(**kwargs)
        self.arm = arm

    def run_phase(
        self,
        phase_id: int,
        new_topics: Sequence[str],
        rounds: Iterable[RoundBatch],
        ground_truth: Mapping[tuple[str, str], int],
        removed_topics: Sequence[str] = (),
        dataset_version: str = "v1",
    ) -> list[RoundEvalRecord]:
        if self.arm == "VIGIL":
            return super().run_phase(
                phase_id=phase_id,
                new_topics=new_topics,
                rounds=rounds,
                ground_truth=ground_truth,
                removed_topics=removed_topics,
                dataset_version=dataset_version,
            )

        self.registry.register_phase_start(phase_id, new_topics, removed_topics)
        self.learner.register_phase_topics(new_topics, removed_topics)

        old_topics = self.registry.old_active_topic_ids(phase_id)
        old_candidate_scorer: FrozenScorer | None = (
            self.learner.snapshot() if old_topics else None
        )

        # Baseline & +TAIL_H do not abstain at phase entry: carry over uncertified thresholds
        if self.arm in ("Baseline", "+TAIL_H") and old_topics:
            self._carry_over_uncertified_serving(
                phase_id=phase_id,
                old_topics=old_topics,
                old_candidate_scorer=old_candidate_scorer,
                use_evolved_scorer=(self.arm == "Baseline"),
                dataset_version=dataset_version,
            )

        wids_P: list[str] = []
        wids_N: list[str] = []
        emb_P_chunks: list[np.ndarray] = []
        emb_N_chunks: list[np.ndarray] = []
        records: list[RoundEvalRecord] = []

        from ml.firewall.stream import stratify_by_current_labels

        for batch in rounds:
            records.extend(self._evaluate_round(batch, ground_truth))

            self.oracle.observe_items(phase_id, len(batch.work_ids))
            learn_split = self.firewall.route_round(batch)
            if learn_split.work_ids:
                self.learner.update(learn_split.embeddings, learn_split.y_current)

            u_p_mask, u_n_mask = stratify_by_current_labels(batch.y_current, len(batch.work_ids))
            for idx, is_p in enumerate(u_p_mask):
                if is_p:
                    wids_P.append(batch.work_ids[idx])
                else:
                    wids_N.append(batch.work_ids[idx])
            if np.any(u_p_mask):
                emb_P_chunks.append(batch.embeddings[u_p_mask])
            if np.any(u_n_mask):
                emb_N_chunks.append(batch.embeddings[u_n_mask])

            self._try_current_exams(phase_id, new_topics, dataset_version)

            if (
                self.arm not in ("Baseline", "+PACE")
                and old_topics
                and old_candidate_scorer is not None
                and wids_P
                and wids_N
            ):
                emb_P = np.vstack(emb_P_chunks)
                emb_N = np.vstack(emb_N_chunks)
                self._try_old_audits_for_arm(
                    phase_id=phase_id,
                    old_topics=old_topics,
                    old_candidate_scorer=old_candidate_scorer,
                    wids_P=wids_P,
                    emb_P=emb_P,
                    wids_N=wids_N,
                    emb_N=emb_N,
                    is_closing=False,
                    dataset_version=dataset_version,
                )

        self._try_current_exams(phase_id, new_topics, dataset_version)
        released = self.firewall.release_closed_exam_items(phase_id, new_topics)
        if released.work_ids:
            self.learner.update(released.embeddings, released.y_current)

        if (
            self.arm not in ("Baseline", "+PACE")
            and old_topics
            and old_candidate_scorer is not None
            and (wids_P or wids_N)
        ):
            dim = emb_P_chunks[0].shape[1] if emb_P_chunks else emb_N_chunks[0].shape[1]
            emb_P = np.vstack(emb_P_chunks) if emb_P_chunks else np.empty((0, dim), dtype=np.float32)
            emb_N = np.vstack(emb_N_chunks) if emb_N_chunks else np.empty((0, dim), dtype=np.float32)
            self._try_old_audits_for_arm(
                phase_id=phase_id,
                old_topics=old_topics,
                old_candidate_scorer=old_candidate_scorer,
                wids_P=wids_P,
                emb_P=emb_P,
                wids_N=wids_N,
                emb_N=emb_N,
                is_closing=True,
                dataset_version=dataset_version,
            )

        return records

    def _carry_over_uncertified_serving(
        self,
        phase_id: int,
        old_topics: Sequence[str],
        old_candidate_scorer: FrozenScorer | None,
        use_evolved_scorer: bool,
        dataset_version: str,
    ) -> None:
        """Re-activate prior threshold without recertification (Baseline or +TAIL_H)."""
        for tid in old_topics:
            entry = self.registry.get_entry(tid)
            if entry.held_cert is None or entry.held_scorer is None:
                continue
            scorer = (
                old_candidate_scorer
                if (use_evolved_scorer and old_candidate_scorer is not None and tid in old_candidate_scorer.topic_ids)
                else entry.held_scorer
            )
            reused_cert = replace(
                entry.held_cert,
                certificate_id=f"reused_{uuid.uuid4().hex[:12]}",
                phase_id=phase_id,
                slot_id="reused",
                role="REUSED",
                queries_used=0,
            )
            self.registry.promote_to_serving(
                topic_id=tid,
                cert=reused_cert,
                scorer=scorer,
                encoder_version=self.config.encoder_version,
                learner_type=self.learner_type,
                dataset_version=dataset_version,
            )

    def _try_old_audits_for_arm(
        self,
        phase_id: int,
        old_topics: Sequence[str],
        old_candidate_scorer: FrozenScorer,
        wids_P: list[str],
        emb_P: np.ndarray,
        wids_N: list[str],
        emb_N: np.ndarray,
        is_closing: bool,
        dataset_version: str,
    ) -> None:
        cand_scores_P = old_candidate_scorer.score_all(emb_P)
        cand_scores_N = old_candidate_scorer.score_all(emb_N)

        for tid in old_topics:
            entry = self.registry.get_entry(tid)
            if not is_closing and not self.pace.milestone_reached(
                len(wids_P), len(wids_N), entry.old_slot_index
            ):
                continue

            age_q = phase_id - entry.intro_phase
            k_attempts = max(entry.current_attempts, 1)
            slot_idx = None if is_closing else entry.old_slot_index

            if self.arm == "+TAIL_H":
                # Omit Held recertification; run TAIL_H only on Candidate
                cert = self.pace.certify_old_class(
                    topic_id=tid,
                    phase_id=phase_id,
                    age_q=age_q,
                    k_current_attempts=k_attempts,
                    slot_index=slot_idx,
                    is_closing=is_closing,
                    work_ids_P=wids_P,
                    work_ids_N=wids_N,
                    candidate_scores_P=cand_scores_P[tid],
                    candidate_scores_N=cand_scores_N[tid],
                    oracle=self.oracle,
                    held_threshold=None,
                    held_scores_P=None,
                    held_scores_N=None,
                )
            elif self.arm == "Uniform NP":
                cert = self._certify_uniform_np(
                    topic_id=tid,
                    phase_id=phase_id,
                    age_q=age_q,
                    k_current_attempts=k_attempts,
                    slot_index=slot_idx,
                    is_closing=is_closing,
                    wids_P=wids_P,
                    wids_N=wids_N,
                    scores_P=cand_scores_P[tid],
                    scores_N=cand_scores_N[tid],
                )
            elif self.arm == "Full-label NP":
                cert = self._certify_full_label_np(
                    topic_id=tid,
                    phase_id=phase_id,
                    age_q=age_q,
                    k_current_attempts=k_attempts,
                    slot_index=slot_idx,
                    is_closing=is_closing,
                    wids_P=wids_P,
                    wids_N=wids_N,
                    scores_P=cand_scores_P[tid],
                    scores_N=cand_scores_N[tid],
                )
            else:
                raise AssertionError(f"Unhandled arm {self.arm!r}")

            if not is_closing:
                entry.old_slot_index += 1

            if cert is not None:
                self.registry.promote_to_serving(
                    topic_id=tid,
                    cert=cert,
                    scorer=old_candidate_scorer,
                    encoder_version=self.config.encoder_version,
                    learner_type=self.learner_type,
                    dataset_version=dataset_version,
                )

    def _certify_uniform_np(
        self,
        topic_id: str,
        phase_id: int,
        age_q: int,
        k_current_attempts: int,
        slot_index: int | None,
        is_closing: bool,
        wids_P: list[str],
        wids_N: list[str],
        scores_P: np.ndarray,
        scores_N: np.ndarray,
    ) -> Certificate | None:
        """Anchor-only Uniform NP auditor (no adaptive scan) under the same hard label cap."""
        eta_slot = self.pace.spending.old_slot_budget(
            k_current_attempts=k_current_attempts,
            age_q=age_q,
            slot_index=slot_index,
            is_closing=is_closing,
        )
        total_spent = self.pace.spending.record_spend(topic_id, eta_slot)
        eps = eta_slot / 2.0  # 1 NP failure event per stratum across 2 strata
        b = min(0.10, self.config.beta / 2.0)

        anchor_idx_P = [
            i
            for i, wid in enumerate(wids_P)
            if select_by_hash(SALT_TAILH_ANCHOR, b, wid, str(phase_id), topic_id, "P")
        ]
        anchor_idx_N = [
            i
            for i, wid in enumerate(wids_N)
            if select_by_hash(SALT_TAILH_ANCHOR, b, wid, str(phase_id), topic_id, "N")
        ]
        combined = [wids_P[i] for i in anchor_idx_P] + [wids_N[i] for i in anchor_idx_N]
        if not combined or not self.oracle.can_afford_batch(phase_id, topic_id, combined):
            return None

        q_before = self.oracle.queries_used(phase_id, topic_id)
        labels_map = self.oracle.query_batch(phase_id, topic_id, combined)
        if labels_map is None:
            return None
        q_used = self.oracle.queries_used(phase_id, topic_id) - q_before

        neg_P = scores_P[[i for i in anchor_idx_P if labels_map[wids_P[i]] == 0]]
        neg_N = scores_N[[i for i in anchor_idx_N if labels_map[wids_N[i]] == 0]]
        tau = max(
            np_threshold(neg_P, self.config.alpha, eps),
            np_threshold(neg_N, self.config.alpha, eps),
        )
        if not math.isfinite(tau):
            return None

        all_scores = np.concatenate([scores_P, scores_N])
        est_fire = float(np.mean(all_scores > tau)) if len(all_scores) else 0.0
        slot_id = "close" if is_closing else f"m{slot_index}"
        return Certificate(
            certificate_id=f"cert_{uuid.uuid4().hex[:12]}",
            topic_id=topic_id,
            phase_id=phase_id,
            slot_id=slot_id,
            role="CANDIDATE",
            threshold_tau=float(tau),
            alpha=self.config.alpha,
            alpha_0=self.config.alpha_0,
            delta_spent=total_spent,
            recall_lower_bound=0.0,
            queries_used=q_used,
            estimated_recall=None,
            estimated_fire_rate=est_fire,
        )

    def _certify_full_label_np(
        self,
        topic_id: str,
        phase_id: int,
        age_q: int,
        k_current_attempts: int,
        slot_index: int | None,
        is_closing: bool,
        wids_P: list[str],
        wids_N: list[str],
        scores_P: np.ndarray,
        scores_N: np.ndarray,
    ) -> Certificate | None:
        """Exact stratified NP reference oracle with 100% old-class labels (beta = 1.0)."""
        eta_slot = self.pace.spending.old_slot_budget(
            k_current_attempts=k_current_attempts,
            age_q=age_q,
            slot_index=slot_index,
            is_closing=is_closing,
        )
        total_spent = self.pace.spending.record_spend(topic_id, eta_slot)
        eps = eta_slot / 2.0

        all_wids = wids_P + wids_N
        if not all_wids:
            return None
        q_before = self.oracle.queries_used(phase_id, topic_id)
        labels_map = self.oracle.query_batch(phase_id, topic_id, all_wids)
        if labels_map is None:
            return None
        q_used = self.oracle.queries_used(phase_id, topic_id) - q_before

        y_P = np.array([labels_map[w] for w in wids_P], dtype=np.int8)
        y_N = np.array([labels_map[w] for w in wids_N], dtype=np.int8)
        neg_P = scores_P[y_P == 0]
        neg_N = scores_N[y_N == 0]

        tau_alpha = max(
            np_threshold(neg_P, self.config.alpha, eps),
            np_threshold(neg_N, self.config.alpha, eps),
        )
        if not math.isfinite(tau_alpha):
            return None

        tau_0 = max(
            np_threshold(neg_P, self.config.alpha_0, eps),
            np_threshold(neg_N, self.config.alpha_0, eps),
        )
        pos_all = np.concatenate([scores_P[y_P == 1], scores_N[y_N == 1]])
        neg_all = np.concatenate([neg_P, neg_N])
        if math.isfinite(tau_0) and len(pos_all) > 0 and len(neg_all) > 0:
            r_alpha = float(np.mean(pos_all > tau_alpha))
            r_0 = float(np.mean(pos_all > tau_0))
            f_alpha = float(np.mean(neg_all > tau_alpha))
            f_0 = float(np.mean(neg_all > tau_0))
            tau = select_zone_threshold(tau_0, tau_alpha, r_alpha - r_0, f_alpha - f_0)
        else:
            tau = tau_alpha

        all_scores = np.concatenate([scores_P, scores_N])
        est_fire = float(np.mean(all_scores > tau)) if len(all_scores) else 0.0
        est_recall = float(np.mean(pos_all > tau)) if len(pos_all) else None
        slot_id = "close" if is_closing else f"m{slot_index}"
        return Certificate(
            certificate_id=f"cert_{uuid.uuid4().hex[:12]}",
            topic_id=topic_id,
            phase_id=phase_id,
            slot_id=slot_id,
            role="CANDIDATE",
            threshold_tau=float(tau),
            alpha=self.config.alpha,
            alpha_0=self.config.alpha_0,
            delta_spent=total_spent,
            recall_lower_bound=0.0,
            queries_used=q_used,
            estimated_recall=est_recall,
            estimated_fire_rate=est_fire,
        )


def _run_single_arm(
    arm: str,
    schedule: TopicSchedule,
    work_ids_by_phase: Mapping[int, Sequence[str]],
    embeddings_by_phase: Mapping[int, np.ndarray],
    ground_truth: Mapping[tuple[str, str], int],
    learner_factory: Callable[[], FrozenFeatureLearner],
    config: VIGILConfig,
    round_size: int,
) -> tuple[list[RoundEvalRecord], float]:
    beta_val = 1.0 if arm == "Full-label NP" else config.beta
    arm_cfg = replace(config, beta=beta_val)
    learner = learner_factory()
    pace = PACEEngine(
        alpha=arm_cfg.alpha,
        alpha_0=arm_cfg.alpha_0,
        delta=arm_cfg.delta,
        beta=beta_val,
        spending_rule=arm_cfg.spending_rule,
    )
    firewall = DataFirewall(exam_fraction=0.25)
    oracle = CappedLabelOracle(beta=beta_val, ground_truth=ground_truth)
    registry = CertificateRegistry()
    runner = _AblationRunner(
        arm=arm,
        config=arm_cfg,
        learner=learner,
        pace=pace,
        firewall=firewall,
        oracle=oracle,
        registry=registry,
    )

    all_records: list[RoundEvalRecord] = []
    gt_dict = dict(ground_truth)
    for phase_id in range(1, schedule.num_phases + 1):
        rounds = iter_phase_rounds(
            phase_id=phase_id,
            work_ids=work_ids_by_phase[phase_id],
            embeddings=embeddings_by_phase[phase_id],
            ground_truth_labels=gt_dict,
            schedule=schedule,
            round_size=round_size,
        )
        recs = runner.run_phase(
            phase_id=phase_id,
            new_topics=schedule.current_topics(phase_id),
            rounds=rounds,
            ground_truth=ground_truth,
            removed_topics=schedule.removed_topics,
            dataset_version=schedule.dataset_version,
        )
        all_records.extend(recs)

    total_items = sum(len(w) for w in work_ids_by_phase.values())
    total_queries = sum(
        oracle.queries_used(p, tid)
        for p in range(1, schedule.num_phases + 1)
        for tid in schedule.old_topics(p)
    )
    return all_records, total_queries / max(total_items, 1)


def run_ablation_benchmark(
    schedule: TopicSchedule,
    work_ids_by_phase: Mapping[int, Sequence[str]],
    embeddings_by_phase: Mapping[int, np.ndarray],
    ground_truth: Mapping[tuple[str, str], int],
    learner_factory: Callable[[], FrozenFeatureLearner],
    config: VIGILConfig,
    round_size: int = 500,
    methods: Sequence[str] = ALL_BENCHMARK_METHODS,
    learner_name: str = "",
) -> list[BenchmarkRow]:
    """Run all selected ablation methods and normalize `Kept` against Full-label NP."""
    raw_runs: dict[str, tuple[list[RoundEvalRecord], float]] = {}
    for method in methods:
        raw_runs[method] = _run_single_arm(
            arm=method,
            schedule=schedule,
            work_ids_by_phase=work_ids_by_phase,
            embeddings_by_phase=embeddings_by_phase,
            ground_truth=ground_truth,
            learner_factory=learner_factory,
            config=config,
            round_size=round_size,
        )

    full_r_round: float | None = None
    if "Full-label NP" in raw_runs:
        full_summary = compute_metrics(
            raw_runs["Full-label NP"][0],
            removed_topics_count=len(schedule.removed_topics),
        )
        full_r_round = full_summary.r_round

    rows: list[BenchmarkRow] = []
    for method in methods:
        records, q_per_item = raw_runs[method]
        summary = compute_metrics(
            records,
            full_label_r_round=full_r_round,
            removed_topics_count=len(schedule.removed_topics),
        )
        rows.append(
            BenchmarkRow(
                method=method,
                summary=summary,
                queries_per_item=q_per_item,
                learner=learner_name,
                beta=1.0 if method == "Full-label NP" else config.beta,
                n_seeds=1,
            )
        )
    return rows


def _make_seeded_learner_factory(name: str, dim: int, seed: int) -> Callable[[], FrozenFeatureLearner]:
    if name == "l3a":
        return lambda: L3ALearner(embedding_dim=dim)
    if name == "ranpac_ml":
        return lambda: RanPACMLLearner(embedding_dim=dim, projection_dim=2048, projection_seed=seed + 42)
    if name == "wps":
        return lambda: WPSLearner(embedding_dim=dim, projection_dim=1024, projection_seed=seed + 42)
    raise ValueError(f"Unsupported learner name: {name!r}")


def _average_rows(
    seed_rows: Sequence[BenchmarkRow],
    method: str,
    learner_name: str,
    beta_val: float,
) -> BenchmarkRow:
    n = len(seed_rows)
    mean_r_round = sum(r.summary.r_round for r in seed_rows) / n
    mean_r_end = sum(r.summary.r_end for r in seed_rows) / n
    mean_valid = sum(r.summary.test_valid_recall for r in seed_rows) / n
    kept_vals = [r.summary.kept for r in seed_rows if r.summary.kept is not None]
    mean_kept = (sum(kept_vals) / len(kept_vals)) if kept_vals else None
    mean_exposure = sum(r.summary.exposure for r in seed_rows) / n
    total_detectably_wrong = sum(r.summary.detectably_wrong for r in seed_rows)
    mean_served = sum(r.summary.served_share for r in seed_rows) / n
    mean_queries = sum(r.queries_per_item for r in seed_rows) / n

    avg_summary = EvaluationSummary(
        r_round=mean_r_round,
        r_end=mean_r_end,
        test_valid_recall=mean_valid,
        kept=mean_kept,
        exposure=mean_exposure,
        detectably_wrong=total_detectably_wrong,
        served_share=mean_served,
        total_class_rounds=seed_rows[0].summary.total_class_rounds,
        removed_topics_count=seed_rows[0].summary.removed_topics_count,
    )
    return BenchmarkRow(
        method=method,
        summary=avg_summary,
        queries_per_item=mean_queries,
        learner=learner_name,
        beta=1.0 if method == "Full-label NP" else beta_val,
        n_seeds=n,
    )


def run_multi_seed_benchmark(
    schedule: TopicSchedule,
    work_ids_by_phase: Mapping[int, Sequence[str]],
    embeddings_by_phase: Mapping[int, np.ndarray],
    ground_truth: Mapping[tuple[str, str], int],
    config: VIGILConfig,
    learner_names: Sequence[str] = ("l3a", "ranpac_ml", "wps"),
    betas: Sequence[float] = (0.05, 0.10),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    round_size: int = 500,
    methods: Sequence[str] = ALL_BENCHMARK_METHODS,
) -> list[BenchmarkRow]:
    """Run multi-seed ablation benchmark across learners (L3A, RanPAC-ML, WPS) and beta caps."""
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    aggregated: list[BenchmarkRow] = []
    for learner_name in learner_names:
        for beta_val in betas:
            cfg_beta = replace(config, beta=beta_val)
            by_method: dict[str, list[BenchmarkRow]] = {m: [] for m in methods}

            for seed in seeds:
                rng = np.random.default_rng(seed)
                shuffled_wids: dict[int, list[str]] = {}
                shuffled_embs: dict[int, np.ndarray] = {}
                for p, wids in work_ids_by_phase.items():
                    perm = rng.permutation(len(wids))
                    shuffled_wids[p] = [wids[int(i)] for i in perm]
                    shuffled_embs[p] = embeddings_by_phase[p][perm]

                factory = _make_seeded_learner_factory(learner_name, cfg_beta.embedding_dim, seed)
                rows = run_ablation_benchmark(
                    schedule=schedule,
                    work_ids_by_phase=shuffled_wids,
                    embeddings_by_phase=shuffled_embs,
                    ground_truth=ground_truth,
                    learner_factory=factory,
                    config=cfg_beta,
                    round_size=round_size,
                    methods=methods,
                    learner_name=learner_name,
                )
                for row in rows:
                    by_method[row.method].append(row)

            for method in methods:
                aggregated.append(
                    _average_rows(by_method[method], method=method, learner_name=learner_name, beta_val=beta_val)
                )
    return aggregated


def format_benchmark_markdown(rows: Sequence[BenchmarkRow]) -> str:
    """Format benchmark rows into a Table 1 / Table 3 Markdown comparison table."""
    include_meta = any(r.learner for r in rows)
    if include_meta:
        lines = [
            "| Learner | Beta | Method | R/round | R/end | Test-valid recall | Kept | Exposure | Detectably wrong | Served share | Queries/item |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    else:
        lines = [
            "| Method | R/round | R/end | Test-valid recall | Kept | Exposure | Detectably wrong | Served share | Queries/item |",
            "|---|---|---|---|---|---|---|---|---|",
        ]

    for row in rows:
        s = row.summary
        kept_str = f"{s.kept:.3f}" if s.kept is not None else "-"
        prefix = (
            f"| {row.learner} | {row.beta:.2f} | {row.method} | "
            if include_meta and row.beta is not None
            else (f"| {row.learner} | - | {row.method} | " if include_meta else f"| {row.method} | ")
        )
        lines.append(
            f"{prefix}{s.r_round:.3f} | {s.r_end:.3f} | {s.test_valid_recall:.3f} | "
            f"{kept_str} | {s.exposure:.4f} | {s.detectably_wrong} | {s.served_share:.3f} | "
            f"{row.queries_per_item:.3f} |"
        )
    return "\n".join(lines)


def format_benchmark_csv(rows: Sequence[BenchmarkRow]) -> str:
    """Format benchmark rows as CSV with all Table 1 evaluation columns."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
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
    )
    for row in rows:
        s = row.summary
        writer.writerow(
            [
                row.learner,
                f"{row.beta:.4f}" if row.beta is not None else "",
                row.n_seeds,
                row.method,
                f"{s.r_round:.6f}",
                f"{s.r_end:.6f}",
                f"{s.test_valid_recall:.6f}",
                f"{s.kept:.6f}" if s.kept is not None else "",
                f"{s.exposure:.6f}",
                s.detectably_wrong,
                f"{s.served_share:.6f}",
                f"{row.queries_per_item:.6f}",
                s.removed_topics_count,
            ]
        )
    return buf.getvalue()


def main() -> None:
    """CLI entrypoint to run the 6-method VIGIL ablation benchmark on ScholarStream Gold Parquet."""
    import polars as pl

    from ml.embeddings import (
        DeterministicMockEncoder,
        EmbeddingStore,
        HuggingFaceMeanPoolEncoder,
        Specter2Encoder,
        load_gold_works_for_embedding,
    )
    from ml.embeddings.s3_io import read_parquet_uri
    from ml.evaluation.run_kaggle import _load_aligned_embeddings

    parser = argparse.ArgumentParser(description="Run 6-method VIGIL ablation benchmark on Gold.")
    parser.add_argument("--gold-dir", required=True, help="Local directory or s3:// URI for Gold Parquet")
    parser.add_argument("--features-dir", default="", help="EmbeddingStore root (defaults to <output-dir>/ml-features)")
    parser.add_argument("--output-dir", default="benchmark_out", help="Directory for Markdown & CSV outputs")
    parser.add_argument("--encoder", choices=["specter2", "bge", "mock"], default="specter2")
    parser.add_argument("--learners", nargs="+", default=["l3a", "ranpac_ml", "wps"])
    parser.add_argument("--betas", nargs="+", type=float, default=[0.05, 0.10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--base-topics", type=int, default=20)
    parser.add_argument("--step-topics", type=int, default=10)
    parser.add_argument("--min-topic-works", type=int, default=50)
    parser.add_argument("--round-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=768)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_root = str(args.gold_dir).rstrip("/")
    features_root = args.features_dir or str(out_dir / "ml-features")

    cfg = VIGILConfig(embedding_dim=args.embedding_dim)
    if args.encoder == "specter2":
        encoder = Specter2Encoder(
            model_id=cfg.encoder_id,
            adapter_name=cfg.adapter_name,
            adapter_task=cfg.adapter_task,
            encoder_version=cfg.encoder_version,
            max_length=cfg.max_length,
            l2_normalize=cfg.l2_normalize,
        )
    elif args.encoder == "bge":
        encoder = HuggingFaceMeanPoolEncoder(
            model_id="BAAI/bge-base-en-v1.5",
            encoder_version="bge-base-en-v1.5+mean@v1",
            max_length=cfg.max_length,
            l2_normalize=cfg.l2_normalize,
        )
    else:
        encoder = DeterministicMockEncoder(dim=cfg.embedding_dim, encoder_version="mock+hash@v1")

    cfg = VIGILConfig(embedding_dim=encoder.dim, encoder_version=encoder.encoder_version)
    works_df, removed_topics = load_gold_works_for_embedding(gold_root, cfg)
    store = EmbeddingStore(features_root)
    store.upsert_works(works_df, encoder, batch_size=args.batch_size)
    work_ids, embeddings = _load_aligned_embeddings(store, works_df, encoder.encoder_version)

    fact_topics = read_parquet_uri(f"{gold_root}/fact_work_topics.parquet")
    dim_topics = read_parquet_uri(f"{gold_root}/dim_topics.parquet")
    assert fact_topics is not None and dim_topics is not None

    schedule = build_topic_schedule(
        fact_work_topics=fact_topics,
        dim_topics=dim_topics,
        removed_topics=removed_topics,
        base_count=args.base_topics,
        step_count=args.step_topics,
        min_topic_works=args.min_topic_works,
        scope_field_id=cfg.scope_field_id,
    )
    scheduled_set = set(schedule.seen_topics(schedule.num_phases))
    gt_rows = fact_topics.filter(pl.col("topic_id").is_in(list(scheduled_set))).select(
        ["work_id", "topic_id"]
    )
    ground_truth = {(r["work_id"], r["topic_id"]): 1 for r in gt_rows.to_dicts()}

    n_total = len(work_ids)
    chunk = max(1, n_total // schedule.num_phases)
    wids_by_p: dict[int, list[str]] = {}
    embs_by_p: dict[int, np.ndarray] = {}
    for p in range(1, schedule.num_phases + 1):
        start = (p - 1) * chunk
        end = n_total if p == schedule.num_phases else p * chunk
        wids_by_p[p] = work_ids[start:end]
        embs_by_p[p] = embeddings[start:end]

    rows = run_multi_seed_benchmark(
        schedule=schedule,
        work_ids_by_phase=wids_by_p,
        embeddings_by_phase=embs_by_p,
        ground_truth=ground_truth,
        config=cfg,
        learner_names=tuple(args.learners),
        betas=tuple(args.betas),
        seeds=tuple(args.seeds),
        round_size=args.round_size,
    )
    md_text = format_benchmark_markdown(rows)
    csv_text = format_benchmark_csv(rows)
    (out_dir / "benchmark_results.md").write_text(md_text + "\n", encoding="utf-8")
    (out_dir / "benchmark_results.csv").write_text(csv_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
