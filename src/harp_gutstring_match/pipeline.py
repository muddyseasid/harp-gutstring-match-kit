"""End-to-end orchestration pipeline wiring intake, normalization, ranking, risk, and ledger."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import threading
from typing import Any, Sequence

from .harp_ckpt_ledger import (
    EpochConflictError,
    HarpCheckpointLedger,
    PayloadConflictError,
)
from .octave_shard_sum import OctaveShardReducer
from .snap_risk_gate import SnapRiskGate, SnapRiskPolicy
from .string_parity_audit import StringParityAuditor
from .string_pool_slice import (
    AcousticQuery,
    GutStringRecord,
    IntakePolicy,
    StringPoolSlicer,
)
from .tension_pitch_norm import NormConfig, TensionPitchNormalizer
from .timbre_rank_step import OptimizerPolicy, RankingWeights, TimbreRankOptimizer


def load_default_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load default JSON configuration from config/defaults.json when present."""
    candidate = config_path or (
        Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


class HarpMatchPipeline:
    """Thread-safe coordinator across all seven harp gut-string ranking subpackages."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = config if config is not None else load_default_config()
        intake_cfg = cfg.get("intake", {})
        norm_cfg = cfg.get("normalization", {})
        rank_cfg = cfg.get("ranking", {})
        opt_cfg = cfg.get("optimizer", {})
        risk_cfg = cfg.get("snap_risk", {})
        ledger_cfg = cfg.get("ledger", {})

        self._lock = threading.RLock()
        self._top_k = int(rank_cfg.get("top_k", 5))
        self._slicer = StringPoolSlicer(
            IntakePolicy(
                num_shards=int(intake_cfg.get("num_shards", 4)),
                min_gauge_mm=float(intake_cfg.get("min_gauge_mm", 0.45)),
                max_gauge_mm=float(intake_cfg.get("max_gauge_mm", 3.5)),
                min_humidity_pct=float(intake_cfg.get("min_humidity_pct", 10.0)),
                max_humidity_pct=float(intake_cfg.get("max_humidity_pct", 98.0)),
            )
        )
        self._normalizer = TensionPitchNormalizer(
            NormConfig(
                decimal_precision=int(norm_cfg.get("decimal_precision", 34)),
                zero_variance_eps=Decimal(str(norm_cfg.get("zero_variance_eps", "1e-9"))),
                default_scale=Decimal(str(norm_cfg.get("default_scale", "1.0"))),
            )
        )
        self._reducer = OctaveShardReducer(top_k=self._top_k)

        init_w_raw = rank_cfg.get("initial_weights")
        init_weights = (
            RankingWeights.from_dict(init_w_raw) if init_w_raw else RankingWeights()
        )
        self._optimizer = TimbreRankOptimizer(
            initial_weights=init_weights,
            policy=OptimizerPolicy(
                initial_lr=Decimal(str(opt_cfg.get("initial_lr", "0.05"))),
                decay_rate=Decimal(str(opt_cfg.get("decay_rate", "0.9"))),
                decay_every=int(opt_cfg.get("decay_every", 4)),
                max_grad_norm=Decimal(str(opt_cfg.get("max_grad_norm", "0.50"))),
            ),
        )
        self._risk_gate = SnapRiskGate(
            SnapRiskPolicy(
                high_humidity_threshold=float(risk_cfg.get("high_humidity_threshold", 68.0)),
                max_stress_index=float(risk_cfg.get("max_stress_index", 42.0)),
                quarantine_z_threshold=float(risk_cfg.get("quarantine_z_threshold", 2.75)),
                drift_alert_threshold=float(risk_cfg.get("drift_alert_threshold", 0.35)),
            )
        )
        self._ledger = HarpCheckpointLedger(
            db_path=db_path,
            initial_weights_json=json.dumps(init_weights.to_dict(), sort_keys=True),
            busy_timeout_ms=int(ledger_cfg.get("busy_timeout_ms", 5000)),
        )
        self._auditor = StringParityAuditor(top_k=self._top_k)

    def _board_status(self, active_count: int) -> str:
        """Classify the published board as complete, truncated, or suspended.

        The board is suspended only when no qualified strings remain at all;
        a partial board is published as truncated rather than halted.
        """
        if active_count <= 0:
            return "suspended"
        if active_count < self._top_k:
            return "truncated"
        return "complete"

    def recommend_batch(
        self,
        batch_key: str,
        records: Sequence[GutStringRecord],
        query: AcousticQuery,
        expected_epoch: int | None = None,
        apply_weight_step: bool = True,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Slice, risk-screen, normalize, score, accumulate gradients, and commit."""
        with self._lock:
            sliced = self._slicer.slice_pool(batch_key, records, query)
            active_epoch = self._ledger.get_active_epoch()
            target_expected = (
                active_epoch.epoch_id if expected_epoch is None else int(expected_epoch)
            )

            existing = self._ledger.get_receipt(batch_key)
            if existing is not None and existing.status == "COMMITTED":
                if existing.payload_hash != sliced.payload_hash:
                    raise PayloadConflictError(
                        f"Batch key {batch_key!r} conflicts with committed payload"
                    )
                snap = self._reducer.snapshot(k=top_k or self._top_k)
                return {
                    "batch_key": batch_key,
                    "replayed": True,
                    "epoch_id": active_epoch.epoch_id,
                    "payload_hash": sliced.payload_hash,
                    "board_status": self._board_status(snap.active_count),
                    "ranking": snap.to_dict(),
                    "weights": self._optimizer.weights.to_dict(),
                    "quarantined_lots": list(self._risk_gate.quarantined_lots),
                }

            if active_epoch.epoch_id != target_expected:
                raise EpochConflictError(
                    f"Expected epoch {target_expected}, active epoch is {active_epoch.epoch_id}"
                )

            next_epoch = active_epoch.epoch_id + 1
            safe_records, risk_decision = self._risk_gate.evaluate_batch(
                next_epoch, sliced.valid_records
            )
            evicted_count = 0
            evicted_micro = 0
            if risk_decision.newly_quarantined_lots:
                evicted_count, evicted_micro = self._reducer.evict_lots(
                    risk_decision.newly_quarantined_lots, next_epoch
                )
            features = self._normalizer.normalize_batch(safe_records, query)
            _, batch_delta = self._reducer.ingest_scored_batch(
                batch_key=batch_key,
                epoch_id=next_epoch,
                features=features,
                weights=self._optimizer.weights.as_tuple(),
            )

            self._optimizer.accumulate_micro_batch(active_epoch.epoch_id, features)
            step_payload: dict[str, Any] | None = None
            if apply_weight_step:
                step_res = self._optimizer.step(active_epoch.epoch_id, next_epoch_id=next_epoch)
                step_payload = step_res.to_dict()
            else:
                self._optimizer.advance_epoch(next_epoch)

            commit_out = self._ledger.commit_batch(
                batch_key=batch_key,
                expected_epoch=target_expected,
                payload_hash=sliced.payload_hash,
                item_count=len(features),
                micro_score_delta=batch_delta,
                new_weights_json=json.dumps(self._optimizer.weights.to_dict(), sort_keys=True),
                new_step_index=self._optimizer.step_index,
                new_total_micro_score=self._reducer.total_score_micro,
                new_active_count=self._reducer.active_count,
            )
            snap = self._reducer.snapshot(k=top_k or self._top_k)
            return {
                "batch_key": batch_key,
                "replayed": commit_out.replayed,
                "epoch_id": commit_out.epoch.epoch_id,
                "payload_hash": sliced.payload_hash,
                "board_status": self._board_status(snap.active_count),
                "intake": {
                    "valid_count": len(sliced.valid_records),
                    "masked_padding": sliced.masked_padding_count,
                    "masked_inactive": sliced.masked_inactive_count,
                    "future_cutoff": sliced.future_cutoff_count,
                    "rejected_non_finite": list(sliced.rejected_non_finite),
                },
                "risk_decision": risk_decision.to_dict(),
                "quarantine_eviction": {
                    "lots": list(risk_decision.newly_quarantined_lots),
                    "evicted_count": evicted_count,
                    "evicted_micro_score": evicted_micro,
                },
                "ranking": snap.to_dict(),
                "weights": self._optimizer.weights.to_dict(),
                "weight_step": step_payload,
            }

    def withdraw_batch(self, batch_key: str, reason: str = "late_retraction") -> dict[str, Any]:
        """Retract a previously committed batch from reducer and WAL ledger."""
        with self._lock:
            retracted_micro = self._reducer.retract_batch(batch_key)
            record = self._ledger.withdraw_batch(
                batch_key=batch_key,
                reason=reason,
                updated_total_micro_score=self._reducer.total_score_micro,
                updated_active_count=self._reducer.active_count,
            )
            return {
                "batch_key": record.batch_key,
                "withdrawn_at_epoch": record.withdrawn_at_epoch,
                "reason": record.reason,
                "retracted_micro_score": retracted_micro,
                "total_score_micro": self._reducer.total_score_micro,
                "active_count": self._reducer.active_count,
            }

    def rollback_version(self, target_epoch: int) -> dict[str, Any]:
        """Atomically roll back ledger and fence normalizer, reducer, optimizer, and risk gate."""
        with self._lock:
            outcome = self._ledger.rollback_to_epoch(target_epoch)
            restored_weights = RankingWeights.from_dict(
                json.loads(outcome.restored_epoch.weights_json)
            )
            self._normalizer.reset_to_epoch(target_epoch)
            removed_batches = self._reducer.reset_to_epoch(target_epoch)
            purged_samples = self._optimizer.rollback_to_epoch(
                target_epoch=target_epoch,
                restored_weights=restored_weights,
                restored_step_index=outcome.restored_epoch.step_index,
            )
            released_lots = self._risk_gate.reset_to_epoch(target_epoch)
            self._ledger.update_active_epoch_totals(
                total_micro_score=self._reducer.total_score_micro,
                active_count=self._reducer.active_count,
            )
            return {
                "previous_epoch_id": outcome.previous_epoch_id,
                "restored_epoch_id": outcome.restored_epoch.epoch_id,
                "rolled_back_batches": list(outcome.rolled_back_batches),
                "removed_reducer_batches": removed_batches,
                "purged_staged_samples": purged_samples,
                "released_quarantined_lots": released_lots,
                "weights": self._optimizer.weights.to_dict(),
                "total_score_micro": self._reducer.total_score_micro,
                "board_status": self._board_status(self._reducer.active_count),
            }

    def snapshot_state(self, top_k: int | None = None) -> dict[str, Any]:
        """Return full observable pipeline state across ledger, reducer, optimizer, and risk."""
        with self._lock:
            active_epoch = self._ledger.get_active_epoch()
            receipts = self._ledger.list_receipts()
            withdrawn = self._ledger.list_withdrawn()
            snap = self._reducer.snapshot(k=top_k or self._top_k)
            return {
                "active_epoch": active_epoch.to_dict(),
                "journal_mode": self._ledger.journal_mode,
                "weights": self._optimizer.weights.to_dict(),
                "staged_gradient_samples": self._optimizer.staged_summary().staged_count,
                "quarantined_lots": list(self._risk_gate.quarantined_lots),
                "board_status": self._board_status(snap.active_count),
                "ranking": snap.to_dict(),
                "receipt_count": len(receipts),
                "withdrawn_count": len(withdrawn),
            }

    def run_parity_audit(
        self,
        records: Sequence[GutStringRecord] | None = None,
        query: AcousticQuery | None = None,
        micro_batch_size: int = 3,
    ) -> dict[str, Any]:
        """Run six-mode determinism audit and return JSON-serializable report."""
        return self._auditor.run_six_mode_parity(
            records=records, query=query, micro_batch_size=micro_batch_size
        ).to_dict()

    def close(self) -> None:
        """Close SQLite ledger resources."""
        with self._lock:
            self._ledger.close()
