"""Contracts for high-humidity snap-risk monitoring and brittle-lot quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SnapRiskPolicy:
    """Thresholds governing humidity break-risk drift and lot quarantine."""

    high_humidity_threshold: float = 68.0
    humidity_penalty_slope: float = 0.035
    max_stress_index: float = 42.0
    quarantine_z_threshold: float = 2.75
    drift_alert_threshold: float = 0.35


@dataclass(frozen=True)
class LotRiskReport:
    """Aggregated snap-risk diagnostic for one gut-string manufacturing lot."""

    lot_id: str
    sample_count: int
    mean_stress_index: float
    max_humidity_pct: float
    outlier_z_score: float
    quarantined: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize lot risk report into JSON-safe dictionary."""
        return {
            "lot_id": self.lot_id,
            "sample_count": self.sample_count,
            "mean_stress_index": round(self.mean_stress_index, 6),
            "max_humidity_pct": round(self.max_humidity_pct, 4),
            "outlier_z_score": round(self.outlier_z_score, 6),
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ShardWeightReport:
    """Normalized risk-adjusted weights across active shards."""

    shard_weights: tuple[tuple[int, float], ...]
    max_logit: float

    def as_dict(self) -> dict[int, float]:
        """Return shard weights as a plain int->float mapping."""
        return {sid: weight for sid, weight in self.shard_weights}


@dataclass(frozen=True)
class RiskGateDecision:
    """Outcome of evaluating a batch against humidity drift and quarantine policy."""

    epoch_id: int
    accepted_records_count: int
    quarantined_records_count: int
    newly_quarantined_lots: tuple[str, ...]
    active_quarantined_lots: tuple[str, ...]
    batch_mean_stress: float
    baseline_stress: float
    drift_ratio: float
    drift_alert: bool
    lot_reports: tuple[LotRiskReport, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate decision for API and audit reports."""
        return {
            "epoch_id": self.epoch_id,
            "accepted_records_count": self.accepted_records_count,
            "quarantined_records_count": self.quarantined_records_count,
            "newly_quarantined_lots": list(self.newly_quarantined_lots),
            "active_quarantined_lots": list(self.active_quarantined_lots),
            "batch_mean_stress": round(self.batch_mean_stress, 6),
            "baseline_stress": round(self.baseline_stress, 6),
            "drift_ratio": round(self.drift_ratio, 6),
            "drift_alert": self.drift_alert,
            "lot_reports": [rep.to_dict() for rep in self.lot_reports],
        }
