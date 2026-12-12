"""High-humidity break-risk drift monitor, safe shard weighting, and lot quarantine."""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping, Sequence

from harp_gutstring_match.string_pool_slice.contracts import GutStringRecord

from .contracts import (
    LotRiskReport,
    RiskGateDecision,
    ShardWeightReport,
    SnapRiskPolicy,
)


class SnapRiskGate:
    """Monitor humidity-driven gut-string snap risk and quarantine brittle lots."""

    def __init__(self, policy: SnapRiskPolicy | None = None) -> None:
        self._policy = policy or SnapRiskPolicy()
        self._active_epoch: int = 0
        self._quarantine_epoch_by_lot: dict[str, int] = {}
        self._baseline_by_epoch: dict[int, float] = {}
        self._stress_history: dict[int, float] = {}

    @property
    def policy(self) -> SnapRiskPolicy:
        """Return active snap-risk policy."""
        return self._policy

    @property
    def active_epoch(self) -> int:
        """Return current active fencing epoch."""
        return self._active_epoch

    @property
    def quarantined_lots(self) -> tuple[str, ...]:
        """Return sorted tuple of currently quarantined gut manufacturing lots."""
        return tuple(sorted(self._quarantine_epoch_by_lot.keys()))

    def compute_stress_index(self, record: GutStringRecord) -> float:
        """Compute humidity-adjusted tension stress index for one gut string."""
        gauge_sq = max(1e-6, record.gauge_mm * record.gauge_mm)
        base_stress = abs(record.working_tension_kg) / gauge_sq
        excess_hum = max(0.0, record.hall_humidity_pct - self._policy.high_humidity_threshold)
        hum_multiplier = 1.0 + excess_hum * self._policy.humidity_penalty_slope
        return base_stress * hum_multiplier

    def compute_normalized_shard_weights(
        self,
        shard_logits: Mapping[int, float],
    ) -> ShardWeightReport:
        """Compute overflow/underflow-safe normalized shard weights from raw logits."""
        if not shard_logits:
            return ShardWeightReport(shard_weights=(), max_logit=0.0)

        ordered_ids = sorted(shard_logits.keys())
        finite_logits = [float(shard_logits[sid]) for sid in ordered_ids]
        max_logit = max(finite_logits)
        scaled = [math.exp(max(-700.0, val - max_logit)) for val in finite_logits]
        denom = sum(scaled)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(ordered_ids)
            pairs = tuple((sid, uniform) for sid in ordered_ids)
        else:
            pairs = tuple((sid, val / denom) for sid, val in zip(ordered_ids, scaled))
        return ShardWeightReport(shard_weights=pairs, max_logit=max_logit)

    def _current_baseline(self) -> float | None:
        if not self._baseline_by_epoch:
            return None
        earliest = min(self._baseline_by_epoch.keys())
        return self._baseline_by_epoch[earliest]

    def evaluate_batch(
        self,
        epoch_id: int,
        records: Sequence[GutStringRecord],
    ) -> tuple[list[GutStringRecord], RiskGateDecision]:
        """Screen candidate lots for snap risk, quarantine outliers, and measure drift."""
        if epoch_id < self._active_epoch:
            raise ValueError(
                f"Stale risk-gate epoch {epoch_id}; active epoch is {self._active_epoch}"
            )
        self._active_epoch = epoch_id

        if not records:
            baseline = self._current_baseline() or 0.0
            decision = RiskGateDecision(
                epoch_id=epoch_id,
                accepted_records_count=0,
                quarantined_records_count=0,
                newly_quarantined_lots=(),
                active_quarantined_lots=self.quarantined_lots,
                batch_mean_stress=0.0,
                baseline_stress=baseline,
                drift_ratio=0.0,
                drift_alert=False,
                lot_reports=(),
            )
            return [], decision

        by_lot: dict[str, list[GutStringRecord]] = {}
        for rec in records:
            by_lot.setdefault(rec.lot_id, []).append(rec)

        lot_stresses: dict[str, float] = {}
        lot_max_hum: dict[str, float] = {}
        for lot_id in sorted(by_lot.keys()):
            items = by_lot[lot_id]
            stresses = [self.compute_stress_index(r) for r in items]
            lot_stresses[lot_id] = sum(stresses) / len(stresses)
            lot_max_hum[lot_id] = max(r.hall_humidity_pct for r in items)

        stress_vals = [lot_stresses[lid] for lid in sorted(lot_stresses.keys())]
        med_stress = float(median(stress_vals))
        deviations = [abs(v - med_stress) for v in stress_vals]
        mad = float(median(deviations))
        robust_scale = max(1e-6, 1.4826 * mad)

        lot_reports: list[LotRiskReport] = []
        newly_quarantined: list[str] = []

        for lot_id in sorted(by_lot.keys()):
            mean_stress = lot_stresses[lot_id]
            max_hum = lot_max_hum[lot_id]
            if len(stress_vals) >= 3 and mad > 1e-9:
                z_score = (mean_stress - med_stress) / robust_scale
            else:
                z_score = 0.0

            reason = ""
            quarantined = lot_id in self._quarantine_epoch_by_lot
            if quarantined:
                reason = "previously_quarantined"
            elif mean_stress > self._policy.max_stress_index:
                quarantined = True
                reason = "stress_index_exceeded"
            elif (
                z_score > self._policy.quarantine_z_threshold
                and max_hum >= self._policy.high_humidity_threshold
            ):
                quarantined = True
                reason = "high_humidity_outlier_lot"

            if quarantined and lot_id not in self._quarantine_epoch_by_lot:
                self._quarantine_epoch_by_lot[lot_id] = epoch_id
                newly_quarantined.append(lot_id)

            lot_reports.append(
                LotRiskReport(
                    lot_id=lot_id,
                    sample_count=len(by_lot[lot_id]),
                    mean_stress_index=mean_stress,
                    max_humidity_pct=max_hum,
                    outlier_z_score=z_score,
                    quarantined=quarantined,
                    reason=reason,
                )
            )

        accepted = [
            rec for rec in records if rec.lot_id not in self._quarantine_epoch_by_lot
        ]
        quarantined_count = len(records) - len(accepted)

        if accepted:
            accepted_stresses = [self.compute_stress_index(r) for r in accepted]
            batch_mean_stress = sum(accepted_stresses) / len(accepted_stresses)
        else:
            batch_mean_stress = sum(stress_vals) / len(stress_vals)

        if epoch_id not in self._baseline_by_epoch and not self._baseline_by_epoch:
            self._baseline_by_epoch[epoch_id] = batch_mean_stress
        baseline = self._current_baseline() or batch_mean_stress
        self._stress_history[epoch_id] = batch_mean_stress

        denom = max(1e-6, baseline)
        drift_ratio = abs(batch_mean_stress - baseline) / denom
        drift_alert = drift_ratio > self._policy.drift_alert_threshold

        decision = RiskGateDecision(
            epoch_id=epoch_id,
            accepted_records_count=len(accepted),
            quarantined_records_count=quarantined_count,
            newly_quarantined_lots=tuple(sorted(newly_quarantined)),
            active_quarantined_lots=self.quarantined_lots,
            batch_mean_stress=batch_mean_stress,
            baseline_stress=baseline,
            drift_ratio=drift_ratio,
            drift_alert=drift_alert,
            lot_reports=tuple(lot_reports),
        )
        return accepted, decision

    def reset_to_epoch(self, target_epoch: int) -> list[str]:
        """Atomically revert lot quarantines and drift baselines recorded after target_epoch."""
        if target_epoch < 0:
            raise ValueError("target_epoch must be >= 0")
        released: list[str] = []
        for lot_id in list(self._quarantine_epoch_by_lot.keys()):
            if self._quarantine_epoch_by_lot[lot_id] > target_epoch:
                del self._quarantine_epoch_by_lot[lot_id]
                released.append(lot_id)
        for ep in [e for e in self._baseline_by_epoch if e > target_epoch]:
            del self._baseline_by_epoch[ep]
        for ep in [e for e in self._stress_history if e > target_epoch]:
            del self._stress_history[ep]
        self._active_epoch = target_epoch
        return sorted(released)
