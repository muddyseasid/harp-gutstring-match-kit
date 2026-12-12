"""Unit tests for string_pool_slice intake, causal cutoff, masking, and sharding."""

from __future__ import annotations

import math
import unittest

from harp_gutstring_match.string_pool_slice import (
    AcousticQuery,
    GutStringRecord,
    IntakePolicy,
    StringPoolSlicer,
)


def _make_record(
    req_seq: int = 1,
    sku: str = "GUT-O3-A4-001",
    octave: int = 3,
    gauge: float = 1.42,
    tension: float = 24.5,
    decay: float = 1420.0,
    humidity: float = 48.0,
    varnish: str = "light_oil",
    lot_id: str = "LOT-2026-01A",
    recorded_ts: float = 1000.0,
    relevance: float = 0.8,
    active_flag: bool = True,
    is_padding: bool = False,
) -> GutStringRecord:
    return GutStringRecord(
        req_seq=req_seq,
        string_sku=sku,
        octave_band=octave,
        gauge_mm=gauge,
        working_tension_kg=tension,
        harmonic_decay_ms=decay,
        hall_humidity_pct=humidity,
        varnish_code=varnish,
        lot_id=lot_id,
        recorded_ts=recorded_ts,
        relevance_label=relevance,
        active_flag=active_flag,
        is_padding=is_padding,
    )


def _make_query(cutoff_ts: float = 1050.0, octave_filter: int | None = None) -> AcousticQuery:
    return AcousticQuery(
        query_id="Q-TEST-1",
        target_tension_kg=24.5,
        target_decay_ms=1420.0,
        hall_humidity_pct=48.0,
        preferred_varnish="light_oil",
        cutoff_ts=cutoff_ts,
        octave_filter=octave_filter,
    )


class TestStringPoolSlice(unittest.TestCase):
    """Verify causal filtering, mask stripping, sentinel rejection, and canonical sharding."""

    def test_causal_inventory_cutoff_blocks_future_records(self) -> None:
        slicer = StringPoolSlicer()
        past = _make_record(req_seq=1, sku="GUT-O3-PAST", recorded_ts=1000.0)
        boundary = _make_record(req_seq=2, sku="GUT-O3-EDGE", recorded_ts=1050.0)
        future = _make_record(req_seq=3, sku="GUT-O3-FUTURE", recorded_ts=1050.01)

        sliced = slicer.slice_pool("b-cutoff", [future, boundary, past], _make_query(1050.0))
        self.assertEqual(sliced.future_cutoff_count, 1)
        self.assertEqual([r.string_sku for r in sliced.valid_records], ["GUT-O3-EDGE", "GUT-O3-PAST"])

    def test_padding_and_discontinued_masks_isolated(self) -> None:
        slicer = StringPoolSlicer()
        good = _make_record(req_seq=1, sku="GUT-O3-GOOD")
        pad = _make_record(req_seq=2, sku="GUT-O3-PAD", tension=1e12, is_padding=True)
        disc = _make_record(req_seq=3, sku="GUT-O3-DISC", active_flag=False)

        sliced = slicer.slice_pool("b-mask", [pad, disc, good], _make_query())
        self.assertEqual(sliced.masked_padding_count, 1)
        self.assertEqual(sliced.masked_inactive_count, 1)
        self.assertEqual(len(sliced.valid_records), 1)
        self.assertEqual(sliced.valid_records[0].string_sku, "GUT-O3-GOOD")

    def test_non_finite_sentinels_rejected(self) -> None:
        slicer = StringPoolSlicer()
        records = [
            _make_record(req_seq=1, sku="GUT-OK"),
            _make_record(req_seq=2, sku="GUT-NAN", tension=math.nan),
            _make_record(req_seq=3, sku="GUT-INF", decay=math.inf),
            _make_record(req_seq=4, sku="GUT-NINF", humidity=-math.inf),
        ]
        sliced = slicer.slice_pool("b-finite", records, _make_query())
        self.assertEqual(len(sliced.valid_records), 1)
        self.assertEqual(sliced.rejected_non_finite, ("GUT-INF", "GUT-NAN", "GUT-NINF"))

    def test_canonical_shard_routing_deterministic_across_permutations(self) -> None:
        slicer = StringPoolSlicer(IntakePolicy(num_shards=4))
        recs = [
            _make_record(req_seq=i, sku=f"GUT-O{(i % 5) + 1}-{i:03d}", octave=(i % 5) + 1)
            for i in range(1, 13)
        ]
        q = _make_query()
        forward = slicer.slice_pool("b-fwd", recs, q)
        reverse = slicer.slice_pool("b-rev", list(reversed(recs)), q)
        self.assertEqual(forward.valid_records, reverse.valid_records)
        self.assertEqual(forward.shards, reverse.shards)
        self.assertEqual(forward.payload_hash, reverse.payload_hash)

    def test_domain_bounds_and_octave_filter(self) -> None:
        slicer = StringPoolSlicer()
        recs = [
            _make_record(req_seq=1, sku="GUT-O2-OK", octave=2),
            _make_record(req_seq=2, sku="GUT-O3-OK", octave=3),
            _make_record(req_seq=3, sku="GUT-O3-BAD-GAUGE", octave=3, gauge=0.1),
            _make_record(req_seq=4, sku="GUT-O3-BAD-VARNISH", octave=3, varnish="plastic"),
        ]
        sliced = slicer.slice_pool("b-filter", recs, _make_query(octave_filter=3))
        self.assertEqual([r.string_sku for r in sliced.valid_records], ["GUT-O3-OK"])
        self.assertEqual(sliced.rejected_invalid, ("GUT-O3-BAD-GAUGE", "GUT-O3-BAD-VARNISH"))

    def test_execution_views_cover_all_six_modes(self) -> None:
        slicer = StringPoolSlicer()
        recs = [_make_record(req_seq=i, sku=f"GUT-O3-{i:03d}") for i in range(1, 8)]
        views = slicer.build_execution_views(recs, micro_batch_size=3, seed=42)
        self.assertEqual(
            set(views.keys()),
            {"single", "micro", "full", "shuffled", "sharded", "padded"},
        )
        self.assertEqual(len(views["single"]), 7)
        self.assertEqual(len(views["full"]), 1)
        padded_flat = [item for chunk in views["padded"] for item in chunk]
        self.assertGreater(len(padded_flat), len(recs))


if __name__ == "__main__":
    unittest.main()
