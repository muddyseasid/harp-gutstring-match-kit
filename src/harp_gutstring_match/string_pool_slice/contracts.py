"""Data contracts for concert-harp gut-string intake and shard slicing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VARNISH_CODES: tuple[str, ...] = ("raw", "light_oil", "double_lacquer")


@dataclass(frozen=True)
class GutStringRecord:
    """Single candidate concert-harp gut-string catalog entry."""

    req_seq: int
    string_sku: str
    octave_band: int
    gauge_mm: float
    working_tension_kg: float
    harmonic_decay_ms: float
    hall_humidity_pct: float
    varnish_code: str
    lot_id: str
    recorded_ts: float
    relevance_label: float = 0.5
    active_flag: bool = True
    is_padding: bool = False

    def canonical_key(self) -> tuple[int, str, int]:
        """Return canonical ordering key independent of arrival order."""
        return (self.octave_band, self.string_sku, self.req_seq)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into JSON-friendly dictionary."""
        return {
            "req_seq": self.req_seq,
            "string_sku": self.string_sku,
            "octave_band": self.octave_band,
            "gauge_mm": self.gauge_mm,
            "working_tension_kg": self.working_tension_kg,
            "harmonic_decay_ms": self.harmonic_decay_ms,
            "hall_humidity_pct": self.hall_humidity_pct,
            "varnish_code": self.varnish_code,
            "lot_id": self.lot_id,
            "recorded_ts": self.recorded_ts,
            "relevance_label": self.relevance_label,
            "active_flag": self.active_flag,
            "is_padding": self.is_padding,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GutStringRecord:
        """Deserialize a candidate record from a plain mapping."""
        return cls(
            req_seq=int(raw["req_seq"]),
            string_sku=str(raw["string_sku"]),
            octave_band=int(raw["octave_band"]),
            gauge_mm=float(raw["gauge_mm"]),
            working_tension_kg=float(raw["working_tension_kg"]),
            harmonic_decay_ms=float(raw["harmonic_decay_ms"]),
            hall_humidity_pct=float(raw["hall_humidity_pct"]),
            varnish_code=str(raw.get("varnish_code", "raw")),
            lot_id=str(raw.get("lot_id", "LOT-DEFAULT")),
            recorded_ts=float(raw["recorded_ts"]),
            relevance_label=float(raw.get("relevance_label", 0.5)),
            active_flag=bool(raw.get("active_flag", True)),
            is_padding=bool(raw.get("is_padding", False)),
        )


@dataclass(frozen=True)
class AcousticQuery:
    """Acoustic matching request describing target concert-harp conditions."""

    query_id: str
    target_tension_kg: float
    target_decay_ms: float
    hall_humidity_pct: float
    preferred_varnish: str
    cutoff_ts: float
    octave_filter: int | None = None
    harp_model: str = "concert_grand_47"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AcousticQuery:
        """Construct an AcousticQuery from dictionary input."""
        oct_filter = raw.get("octave_filter")
        return cls(
            query_id=str(raw.get("query_id", "Q-DEFAULT")),
            target_tension_kg=float(raw["target_tension_kg"]),
            target_decay_ms=float(raw["target_decay_ms"]),
            hall_humidity_pct=float(raw["hall_humidity_pct"]),
            preferred_varnish=str(raw.get("preferred_varnish", "light_oil")),
            cutoff_ts=float(raw["cutoff_ts"]),
            octave_filter=int(oct_filter) if oct_filter is not None else None,
            harp_model=str(raw.get("harp_model", "concert_grand_47")),
        )


@dataclass(frozen=True)
class IntakePolicy:
    """Bounds and sharding parameters governing candidate ingestion."""

    num_shards: int = 4
    min_gauge_mm: float = 0.45
    max_gauge_mm: float = 3.5
    min_humidity_pct: float = 10.0
    max_humidity_pct: float = 98.0
    min_octave: int = 1
    max_octave: int = 7


@dataclass(frozen=True)
class ShardSlice:
    """Deterministic shard bucket holding canonically ordered candidates."""

    shard_id: int
    records: tuple[GutStringRecord, ...]


@dataclass(frozen=True)
class SlicedPoolBatch:
    """Validated, masked, and canonically routed candidate pool batch."""

    batch_key: str
    query: AcousticQuery
    valid_records: tuple[GutStringRecord, ...]
    shards: tuple[ShardSlice, ...]
    masked_padding_count: int = 0
    masked_inactive_count: int = 0
    future_cutoff_count: int = 0
    rejected_non_finite: tuple[str, ...] = field(default_factory=tuple)
    rejected_invalid: tuple[str, ...] = field(default_factory=tuple)
    payload_hash: str = ""
