"""Contracts for ranking-weight gradient accumulation, clipping, and epoch fencing."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class StaleEpochError(RuntimeError):
    """Raised when a micro-batch gradient or step targets a fenced/stale epoch."""


@dataclass(frozen=True)
class RankingWeights:
    """Simplex-normalized acoustic ranking weights for gut-string matching."""

    tension: Decimal = Decimal("0.420000000000")
    decay: Decimal = Decimal("0.280000000000")
    humidity: Decimal = Decimal("0.180000000000")
    varnish: Decimal = Decimal("0.120000000000")

    def as_tuple(self) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        """Return ordered four-weight tuple."""
        return (self.tension, self.decay, self.humidity, self.varnish)

    def to_dict(self) -> dict[str, str]:
        """Serialize weights with exact decimal precision."""
        return {
            "tension": str(self.tension),
            "decay": str(self.decay),
            "humidity": str(self.humidity),
            "varnish": str(self.varnish),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RankingWeights:
        """Deserialize weights from string or numeric dict."""
        return cls(
            tension=Decimal(str(raw["tension"])),
            decay=Decimal(str(raw["decay"])),
            humidity=Decimal(str(raw["humidity"])),
            varnish=Decimal(str(raw["varnish"])),
        )


@dataclass(frozen=True)
class OptimizerPolicy:
    """Hyperparameters for gradient clipping and step-decay scheduling."""

    initial_lr: Decimal = Decimal("0.05")
    decay_rate: Decimal = Decimal("0.9")
    decay_every: int = 4
    max_grad_norm: Decimal = Decimal("0.50")
    min_weight_floor: Decimal = Decimal("0.02")


@dataclass(frozen=True)
class StagedGradientSummary:
    """Snapshot of currently accumulated micro-batch gradients."""

    epoch_id: int
    staged_count: int
    staged_grad_micro: tuple[int, int, int, int]


@dataclass(frozen=True)
class WeightStepResult:
    """Audit record emitted after applying an optimizer weight update."""

    epoch_id: int
    step_index: int
    learning_rate: Decimal
    raw_grad_norm: Decimal
    clipped: bool
    sample_count: int
    previous_weights: RankingWeights
    updated_weights: RankingWeights

    def to_dict(self) -> dict[str, Any]:
        """Serialize step outcome into JSON-safe dict."""
        return {
            "epoch_id": self.epoch_id,
            "step_index": self.step_index,
            "learning_rate": str(self.learning_rate),
            "raw_grad_norm": str(self.raw_grad_norm),
            "clipped": self.clipped,
            "sample_count": self.sample_count,
            "previous_weights": self.previous_weights.to_dict(),
            "updated_weights": self.updated_weights.to_dict(),
        }
