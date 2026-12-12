"""Contracts for octave tension/decay standardization and epoch-pinned baselines."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class NormConfig:
    """Numerical precision and safe-guard settings for standardization."""

    decimal_precision: int = 34
    zero_variance_eps: Decimal = Decimal("1e-9")
    default_scale: Decimal = Decimal("1.0")
    fallback_tension_span: Decimal = Decimal("10.0")
    fallback_decay_span: Decimal = Decimal("250.0")


@dataclass(frozen=True)
class OctaveFeatureProfile:
    """Median-centered dispersion profile for a single harp octave register."""

    octave_band: int
    sample_count: int
    tension_median: Decimal
    tension_scale: Decimal
    decay_median: Decimal
    decay_scale: Decimal
    is_empty: bool = False
    is_zero_variance: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to JSON-safe strings."""
        return {
            "octave_band": self.octave_band,
            "sample_count": self.sample_count,
            "tension_median": str(self.tension_median),
            "tension_scale": str(self.tension_scale),
            "decay_median": str(self.decay_median),
            "decay_scale": str(self.decay_scale),
            "is_empty": self.is_empty,
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True)
class NormalizedStringFeature:
    """Standardized acoustic match features for one candidate gut string."""

    req_seq: int
    string_sku: str
    octave_band: int
    lot_id: str
    tension_z: Decimal
    decay_z: Decimal
    tension_compliance: Decimal
    decay_compliance: Decimal
    humidity_compliance: Decimal
    varnish_compliance: Decimal
    relevance_label: Decimal

    def canonical_key(self) -> tuple[int, str, int]:
        """Return canonical candidate key matching string_pool_slice."""
        return (self.octave_band, self.string_sku, self.req_seq)

    def feature_vector(self) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        """Return ordered four-component compliance feature tuple."""
        return (
            self.tension_compliance,
            self.decay_compliance,
            self.humidity_compliance,
            self.varnish_compliance,
        )
