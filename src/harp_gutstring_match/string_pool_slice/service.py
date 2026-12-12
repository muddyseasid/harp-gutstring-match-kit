"""Intake validation, causal cutoff filtering, masking, and canonical shard routing."""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Iterable, Sequence

from .contracts import (
    AcousticQuery,
    GutStringRecord,
    IntakePolicy,
    ShardSlice,
    SlicedPoolBatch,
    VARNISH_CODES,
)


class StringPoolSlicer:
    """Sanitize, causally filter, and deterministically shard gut-string candidates."""

    def __init__(self, policy: IntakePolicy | None = None) -> None:
        self._policy = policy or IntakePolicy()
        if self._policy.num_shards < 1:
            raise ValueError("num_shards must be >= 1")

    @property
    def policy(self) -> IntakePolicy:
        """Return active intake policy."""
        return self._policy

    def compute_shard_id(self, record: GutStringRecord) -> int:
        """Map canonical record key deterministically into [0, num_shards)."""
        raw = f"{record.octave_band}:{record.string_sku}:{record.req_seq}".encode("utf-8")
        digest = hashlib.blake2b(raw, digest_size=8).digest()
        return int.from_bytes(digest, "big") % self._policy.num_shards

    def _has_non_finite_numeric(self, rec: GutStringRecord) -> bool:
        return any(
            not math.isfinite(val)
            for val in (
                rec.gauge_mm,
                rec.working_tension_kg,
                rec.harmonic_decay_ms,
                rec.hall_humidity_pct,
                rec.recorded_ts,
                rec.relevance_label,
            )
        )

    def _is_domain_valid(self, rec: GutStringRecord) -> bool:
        pol = self._policy
        return (
            bool(rec.string_sku.strip())
            and bool(rec.lot_id.strip())
            and rec.req_seq >= 0
            and pol.min_octave <= rec.octave_band <= pol.max_octave
            and pol.min_gauge_mm <= rec.gauge_mm <= pol.max_gauge_mm
            and pol.min_humidity_pct <= rec.hall_humidity_pct <= pol.max_humidity_pct
            and rec.varnish_code in VARNISH_CODES
            and 0.0 <= rec.relevance_label <= 1.0
        )

    def compute_canonical_hash(
        self, query: AcousticQuery, valid_records: Sequence[GutStringRecord]
    ) -> str:
        """Compute order-invariant SHA-256 digest for idempotency verification."""
        ordered = sorted(valid_records, key=lambda r: r.canonical_key())
        payload = {
            "q": [
                query.query_id,
                repr(query.target_tension_kg),
                repr(query.target_decay_ms),
                repr(query.hall_humidity_pct),
                query.preferred_varnish,
                repr(query.cutoff_ts),
                query.octave_filter,
            ],
            "r": [
                [
                    list(rec.canonical_key()),
                    repr(rec.gauge_mm),
                    repr(rec.working_tension_kg),
                    repr(rec.harmonic_decay_ms),
                    repr(rec.hall_humidity_pct),
                    rec.varnish_code,
                    rec.lot_id,
                    repr(rec.recorded_ts),
                    repr(rec.relevance_label),
                ]
                for rec in ordered
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def slice_pool(
        self, batch_key: str, records: Iterable[GutStringRecord], query: AcousticQuery
    ) -> SlicedPoolBatch:
        """Filter masks, non-finite sentinels, and future records, then route to shards."""
        if not math.isfinite(query.cutoff_ts):
            raise ValueError("AcousticQuery.cutoff_ts must be finite")
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        masked_padding = masked_inactive = future_cutoff = 0
        rejected_non_finite: list[str] = []
        rejected_invalid: list[str] = []
        accepted: list[GutStringRecord] = []

        for rec in records:
            if rec.is_padding:
                masked_padding += 1
            elif not rec.active_flag:
                masked_inactive += 1
            elif self._has_non_finite_numeric(rec):
                rejected_non_finite.append(rec.string_sku)
            elif rec.recorded_ts > query.cutoff_ts:
                future_cutoff += 1
            elif query.octave_filter is not None and rec.octave_band != query.octave_filter:
                continue
            elif not self._is_domain_valid(rec):
                rejected_invalid.append(rec.string_sku)
            else:
                accepted.append(rec)

        accepted.sort(key=lambda r: r.canonical_key())
        buckets: dict[int, list[GutStringRecord]] = {
            sid: [] for sid in range(self._policy.num_shards)
        }
        for rec in accepted:
            buckets[self.compute_shard_id(rec)].append(rec)
        shards = tuple(
            ShardSlice(shard_id=sid, records=tuple(buckets[sid]))
            for sid in range(self._policy.num_shards)
            if buckets[sid]
        )
        return SlicedPoolBatch(
            batch_key=batch_key,
            query=query,
            valid_records=tuple(accepted),
            shards=shards,
            masked_padding_count=masked_padding,
            masked_inactive_count=masked_inactive,
            future_cutoff_count=future_cutoff,
            rejected_non_finite=tuple(sorted(rejected_non_finite)),
            rejected_invalid=tuple(sorted(rejected_invalid)),
            payload_hash=self.compute_canonical_hash(query, accepted),
        )

    def build_execution_views(
        self, records: Sequence[GutStringRecord], micro_batch_size: int = 3, seed: int = 1519
    ) -> dict[str, list[list[GutStringRecord]]]:
        """Construct six execution partitions for determinism and parity audits."""
        base = list(records)
        step = max(1, micro_batch_size)
        shuffled_items = list(base)
        random.Random(seed).shuffle(shuffled_items)

        shard_map: dict[int, list[GutStringRecord]] = {}
        for item in base:
            shard_map.setdefault(self.compute_shard_id(item), []).append(item)

        padded_items: list[GutStringRecord] = []
        for idx, item in enumerate(base):
            padded_items.append(item)
            padded_items.append(
                GutStringRecord(
                    900_000 + idx, f"PAD-{idx:04d}", item.octave_band, 1.0,
                    1e12, -1e12, 50.0, "raw", "LOT-PAD", item.recorded_ts, 0.0, True, True,
                )
            )
            if idx % 2 == 0:
                padded_items.append(
                    GutStringRecord(
                        950_000 + idx, f"DISC-{idx:04d}", item.octave_band, 1.2,
                        99999.0, 99999.0, 50.0, "raw", "LOT-DISC", item.recorded_ts, 1.0, False, False,
                    )
                )

        return {
            "single": [[item] for item in base],
            "micro": [base[i : i + step] for i in range(0, len(base), step)],
            "full": [list(base)],
            "shuffled": [shuffled_items[i : i + step] for i in range(0, len(shuffled_items), step)],
            "sharded": [shard_map[sid] for sid in sorted(shard_map.keys(), reverse=True)],
            "padded": [padded_items[i : i + step + 2] for i in range(0, len(padded_items), step + 2)],
        }
