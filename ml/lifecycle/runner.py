"""End-to-end phase/round VIGIL lifecycle runner (Predict-then-Learn)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ml.certification.pace import PACEEngine
from ml.config import VIGILConfig
from ml.firewall.oracle import CappedLabelOracle
from ml.firewall.stream import DataFirewall, RoundBatch, stratify_by_current_labels
from ml.learners.base import FrozenFeatureLearner, FrozenScorer
from ml.lifecycle.registry import CertificateRegistry


@dataclass(frozen=True)
class RoundEvalRecord:
    """Per-(phase, round, topic) evaluation outcome under Predict-then-Learn."""

    phase_id: int
    round_id: int
    topic_id: str
    served: bool
    tp: int
    fp: int
    fn: int
    tn: int
    n_pos: int
    n_neg: int
    alpha: float
    threshold: float | None = None
    role: str = "ABSTAIN"


class VIGILRunner:
    """Orchestrates WorkingLearner, DataFirewall, PACE/TAIL_H/Held, and CertificateRegistry."""

    def __init__(
        self,
        config: VIGILConfig,
        learner: FrozenFeatureLearner,
        pace: PACEEngine,
        firewall: DataFirewall,
        oracle: CappedLabelOracle,
        registry: CertificateRegistry | None = None,
        learner_type: str = "l3a",
    ) -> None:
        self.config = config
        self.learner = learner
        self.pace = pace
        self.firewall = firewall
        self.oracle = oracle
        self.registry = registry or CertificateRegistry()
        self.learner_type = learner_type

    def run_phase(
        self,
        phase_id: int,
        new_topics: Sequence[str],
        rounds: Iterable[RoundBatch],
        ground_truth: Mapping[tuple[str, str], int],
        removed_topics: Sequence[str] = (),
        dataset_version: str = "v1",
    ) -> list[RoundEvalRecord]:
        """Execute one full phase: suspend Serving->Held, run Predict-then-Learn rounds, close."""
        self.registry.register_phase_start(phase_id, new_topics, removed_topics)
        self.learner.register_phase_topics(new_topics, removed_topics)

        # Freeze old-class Candidate before seeing any data of `phase_id`
        old_topics = self.registry.old_active_topic_ids(phase_id)
        old_candidate_scorer: FrozenScorer | None = (
            self.learner.snapshot() if old_topics else None
        )

        wids_P: list[str] = []
        wids_N: list[str] = []
        emb_P_chunks: list[np.ndarray] = []
        emb_N_chunks: list[np.ndarray] = []
        records: list[RoundEvalRecord] = []

        for batch in rounds:
            # 1. Predict-then-Learn using ONLY certificates valid for current phase
            records.extend(self._evaluate_round(batch, ground_truth))

            # 2. Observe items in oracle and route through Data Firewall
            self.oracle.observe_items(phase_id, len(batch.work_ids))
            learn_split = self.firewall.route_round(batch)
            if learn_split.work_ids:
                self.learner.update(learn_split.embeddings, learn_split.y_current)

            # 3. Buffer strata U_P / U_N for old-class auditing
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

            # 4. Try opening current-class exams (label-count-only check)
            self._try_current_exams(phase_id, new_topics, dataset_version)

            # 5. Try old-class milestone audits
            if old_topics and old_candidate_scorer is not None and wids_P and wids_N:
                emb_P = np.vstack(emb_P_chunks)
                emb_N = np.vstack(emb_N_chunks)
                self._try_old_audits(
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

        # 6. End-of-phase closing slots & release of closed exam items to Working
        self._try_current_exams(phase_id, new_topics, dataset_version)
        released = self.firewall.release_closed_exam_items(phase_id, new_topics)
        if released.work_ids:
            self.learner.update(released.embeddings, released.y_current)

        if old_topics and old_candidate_scorer is not None and (wids_P or wids_N):
            dim = emb_P_chunks[0].shape[1] if emb_P_chunks else emb_N_chunks[0].shape[1]
            emb_P = np.vstack(emb_P_chunks) if emb_P_chunks else np.empty((0, dim), dtype=np.float32)
            emb_N = np.vstack(emb_N_chunks) if emb_N_chunks else np.empty((0, dim), dtype=np.float32)
            self._try_old_audits(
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

    def _evaluate_round(
        self,
        batch: RoundBatch,
        ground_truth: Mapping[tuple[str, str], int],
    ) -> list[RoundEvalRecord]:
        serving = self.registry.active_serving_pairs()
        records: list[RoundEvalRecord] = []

        for tid in self.registry.active_topic_ids():
            y_true = np.array([ground_truth.get((wid, tid), 0) for wid in batch.work_ids], dtype=np.int8)
            n_pos = int(np.sum(y_true == 1))
            n_neg = int(np.sum(y_true == 0))

            if tid not in serving:
                records.append(
                    RoundEvalRecord(
                        phase_id=batch.phase_id,
                        round_id=batch.round_id,
                        topic_id=tid,
                        served=False,
                        tp=0,
                        fp=0,
                        fn=n_pos,
                        tn=n_neg,
                        n_pos=n_pos,
                        n_neg=n_neg,
                        alpha=self.config.alpha,
                    )
                )
                continue

            cert, scorer = serving[tid]
            scores = scorer.score(batch.embeddings, tid)
            preds = scores > cert.threshold_tau
            pos_mask = y_true == 1
            neg_mask = ~pos_mask
            tp = int(np.sum(preds & pos_mask))
            fp = int(np.sum(preds & neg_mask))
            fn = n_pos - tp
            tn = n_neg - fp

            records.append(
                RoundEvalRecord(
                    phase_id=batch.phase_id,
                    round_id=batch.round_id,
                    topic_id=tid,
                    served=True,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=tn,
                    n_pos=n_pos,
                    n_neg=n_neg,
                    alpha=cert.alpha,
                    threshold=cert.threshold_tau,
                    role=cert.role,
                )
            )
        return records

    def _try_current_exams(
        self,
        phase_id: int,
        new_topics: Sequence[str],
        dataset_version: str,
    ) -> None:
        for tid in new_topics:
            if tid in self.registry.removed_topics:
                continue
            entry = self.registry.get_entry(tid)
            if entry.state == "SERVING":
                continue

            attempt_k = entry.current_attempts + 1
            n_neg, n_pos = self.firewall.available_exam_counts(phase_id, tid)
            # Pooled-count check before consuming exam items
            if not self.pace.can_open_current_exam(
                n_neg_P=n_neg,
                n_neg_N=0,
                n_pos_total=n_pos,
                attempt_k=attempt_k,
                stratified=False,
            ):
                continue

            cand_scorer = self.learner.snapshot()
            _, exam_embs, exam_labels = self.firewall.consume_exam_items(phase_id, tid)
            entry.current_attempts = attempt_k

            scores = cand_scorer.score(exam_embs, tid)
            cert = self.pace.certify_current_class(
                topic_id=tid,
                phase_id=phase_id,
                attempt_k=attempt_k,
                scores_P=scores,
                labels_P=exam_labels,
                scores_N=np.empty(0, dtype=np.float32),
                labels_N=np.empty(0, dtype=np.int8),
                stratified=False,
            )
            if cert is not None:
                self.registry.promote_to_serving(
                    topic_id=tid,
                    cert=cert,
                    scorer=cand_scorer,
                    encoder_version=self.config.encoder_version,
                    learner_type=self.learner_type,
                    dataset_version=dataset_version,
                )

    def _try_old_audits(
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

            held_t = entry.held_cert.threshold_tau if entry.held_cert is not None else None
            held_sP = entry.held_scorer.score(emb_P, tid) if entry.held_scorer is not None else None
            held_sN = entry.held_scorer.score(emb_N, tid) if entry.held_scorer is not None else None

            slot_idx = None if is_closing else entry.old_slot_index
            cert = self.pace.certify_old_class(
                topic_id=tid,
                phase_id=phase_id,
                age_q=phase_id - entry.intro_phase,
                k_current_attempts=max(entry.current_attempts, 1),
                slot_index=slot_idx,
                is_closing=is_closing,
                work_ids_P=wids_P,
                work_ids_N=wids_N,
                candidate_scores_P=cand_scores_P[tid],
                candidate_scores_N=cand_scores_N[tid],
                oracle=self.oracle,
                held_threshold=held_t,
                held_scores_P=held_sP,
                held_scores_N=held_sN,
            )
            if not is_closing:
                entry.old_slot_index += 1

            if cert is not None:
                chosen_scorer = (
                    entry.held_scorer
                    if cert.role == "HELD" and entry.held_scorer is not None
                    else old_candidate_scorer
                )
                self.registry.promote_to_serving(
                    topic_id=tid,
                    cert=cert,
                    scorer=chosen_scorer,
                    encoder_version=self.config.encoder_version,
                    learner_type=self.learner_type,
                    dataset_version=dataset_version,
                )
