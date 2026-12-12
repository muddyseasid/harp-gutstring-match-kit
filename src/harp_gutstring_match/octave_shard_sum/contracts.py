"""Contracts for fixed-point micro-score accumulation and Top-K ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MICRO_SCALE: int = 10**12


@dataclass(frozen=True)
class MicroScoreEntry:
    """Exact fixed-point micro-score entry for one candidate string."""

    batch_key: str
    epoch_id: int
    req_seq: int
    string_sku: str
    octave_band: int
    lot_id: str
    score_micro: int
    tension_micro: int
    decay_micro: int
    humidity_micro: int
    varnish_micro: int

    def canonical_key(self) -> tuple[int, str, int]:
        """Return canonical tie-breaking identity."""
        return (self.octave_band, self.string_sku, self.req_seq)

    def ranking_sort_key(self) -> tuple[int, int, str, int]:
        """Sort descending by exact micro-score, ascending by canonical identity."""
        return (-self.score_micro, self.octave_band, self.string_sku, self.req_seq)


@dataclass(frozen=True)
class OctaveScoreBucket:
    """Exact integer tally for a single harp octave band."""

    octave_band: int
    item_count: int
    total_score_micro: int
    mean_score_micro: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize octave bucket into JSON-friendly dict."""
        return {
            "octave_band": self.octave_band,
            "item_count": self.item_count,
            "total_score_micro": self.total_score_micro,
            "mean_score_micro": self.mean_score_micro,
            "mean_score": round(self.mean_score_micro / MICRO_SCALE, 9),
        }


@dataclass(frozen=True)
class RankedStringItem:
    """Top-K ranked recommendation item with exact micro-score and display float."""

    rank: int
    string_sku: str
    octave_band: int
    req_seq: int
    lot_id: str
    score_micro: int
    score_float: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranked item for API/CLI output."""
        return {
            "rank": self.rank,
            "string_sku": self.string_sku,
            "octave_band": self.octave_band,
            "req_seq": self.req_seq,
            "lot_id": self.lot_id,
            "score_micro": self.score_micro,
            "score_float": self.score_float,
        }


@dataclass(frozen=True)
class RankingSnapshot:
    """Deterministic reduction summary across all active candidates."""

    epoch_id: int
    active_count: int
    total_score_micro: int
    top_k: tuple[RankedStringItem, ...]
    octave_buckets: tuple[OctaveScoreBucket, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot to JSON-compatible dictionary."""
        return {
            "epoch_id": self.epoch_id,
            "active_count": self.active_count,
            "total_score_micro": self.total_score_micro,
            "top_k": [item.to_dict() for item in self.top_k],
            "octave_buckets": [bucket.to_dict() for bucket in self.octave_buckets],
        }
