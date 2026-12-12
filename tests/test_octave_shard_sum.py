"""Unit tests for octave_shard_sum fixed-point 10^12 reduction, Top-K, and retraction."""

from __future__ import annotations

from decimal import Decimal
import unittest

from harp_gutstring_match.octave_shard_sum import MICRO_SCALE, OctaveShardReducer
from harp_gutstring_match.tension_pitch_norm import NormalizedStringFeature


def _feat(
    req_seq: int,
    sku: str,
    octave: int = 3,
    t: str = "0.900000000000",
    d: str = "0.800000000000",
    h: str = "0.950000000000",
    v: str = "1.000000000000",
) -> NormalizedStringFeature:
    return NormalizedStringFeature(
        req_seq=req_seq,
        string_sku=sku,
        octave_band=octave,
        lot_id="LOT-SUM-A",
        tension_z=Decimal("0"),
        decay_z=Decimal("0"),
        tension_compliance=Decimal(t),
        decay_compliance=Decimal(d),
        humidity_compliance=Decimal(h),
        varnish_compliance=Decimal(v),
        relevance_label=Decimal("0.8"),
    )


_WEIGHTS = (
    Decimal("0.420000000000"),
    Decimal("0.280000000000"),
    Decimal("0.180000000000"),
    Decimal("0.120000000000"),
)


class TestOctaveShardSum(unittest.TestCase):
    """Verify exact integer associativity, canonical tie-breaking, retraction, and rollback."""

    def test_fixed_point_micro_scale_exact_score(self) -> None:
        reducer = OctaveShardReducer(top_k=3)
        entry = reducer.score_feature("b1", 1, _feat(1, "GUT-O3-001", t="1", d="1", h="1", v="1"), _WEIGHTS)
        self.assertEqual(entry.score_micro, MICRO_SCALE)

    def test_single_micro_full_and_reversed_order_exact_parity(self) -> None:
        feats = [
            _feat(i, f"GUT-O{(i % 4) + 1}-{i:03d}", octave=(i % 4) + 1, t=f"0.{80 + i}")
            for i in range(1, 10)
        ]
        r_full = OctaveShardReducer(top_k=5)
        r_full.ingest_scored_batch("full", 0, feats, _WEIGHTS)

        r_single = OctaveShardReducer(top_k=5)
        for idx, item in enumerate(reversed(feats)):
            r_single.ingest_scored_batch(f"s-{idx}", 0, [item], _WEIGHTS)

        self.assertEqual(r_full.total_score_micro, r_single.total_score_micro)
        self.assertEqual(r_full.rank_top_k(5), r_single.rank_top_k(5))

    def test_canonical_tie_breaking_independent_of_arrival_order(self) -> None:
        tied = [
            _feat(30, "GUT-O2-B", octave=2),
            _feat(10, "GUT-O2-A", octave=2),
            _feat(20, "GUT-O1-Z", octave=1),
            _feat(5, "GUT-O2-A", octave=2),
        ]
        r1 = OctaveShardReducer(top_k=4)
        r1.ingest_scored_batch("t1", 0, tied, _WEIGHTS)

        r2 = OctaveShardReducer(top_k=4)
        r2.ingest_scored_batch("t2", 0, list(reversed(tied)), _WEIGHTS)

        keys_1 = [(x.octave_band, x.string_sku, x.req_seq) for x in r1.rank_top_k(4)]
        keys_2 = [(x.octave_band, x.string_sku, x.req_seq) for x in r2.rank_top_k(4)]
        self.assertEqual(keys_1, keys_2)
        self.assertEqual(
            keys_1,
            [(1, "GUT-O1-Z", 20), (2, "GUT-O2-A", 5), (2, "GUT-O2-A", 10), (2, "GUT-O2-B", 30)],
        )

    def test_late_batch_retraction_restores_exact_totals(self) -> None:
        reducer = OctaveShardReducer(top_k=5)
        b1 = [_feat(1, "GUT-O2-1", octave=2), _feat(2, "GUT-O3-2", octave=3)]
        b2 = [_feat(3, "GUT-O4-3", octave=4), _feat(4, "GUT-O2-4", octave=2)]

        reducer.ingest_scored_batch("batch-1", 1, b1, _WEIGHTS)
        total_after_b1 = reducer.total_score_micro
        _, delta_b2 = reducer.ingest_scored_batch("batch-2", 2, b2, _WEIGHTS)

        retracted = reducer.retract_batch("batch-2")
        self.assertEqual(retracted, delta_b2)
        self.assertEqual(reducer.total_score_micro, total_after_b1)
        self.assertEqual(reducer.active_count, 2)

    def test_reset_to_epoch_fences_future_batches(self) -> None:
        reducer = OctaveShardReducer(top_k=5)
        reducer.ingest_scored_batch("ep1", 1, [_feat(1, "GUT-O2-1", octave=2)], _WEIGHTS)
        ep1_total = reducer.total_score_micro
        reducer.ingest_scored_batch("ep2", 2, [_feat(2, "GUT-O3-2", octave=3)], _WEIGHTS)
        reducer.ingest_scored_batch("ep3", 3, [_feat(3, "GUT-O4-3", octave=4)], _WEIGHTS)

        removed = reducer.reset_to_epoch(1)
        self.assertEqual(removed, 2)
        self.assertEqual(reducer.active_epoch, 1)
        self.assertEqual(reducer.total_score_micro, ep1_total)
        self.assertEqual(reducer.active_count, 1)

    def test_shard_merge_associativity_and_octave_buckets(self) -> None:
        reducer = OctaveShardReducer(top_k=5)
        e1 = reducer.score_feature("m1", 0, _feat(1, "GUT-O1-1", octave=1), _WEIGHTS)
        e2 = reducer.score_feature("m1", 0, _feat(2, "GUT-O2-2", octave=2), _WEIGHTS)
        e3 = reducer.score_feature("m1", 0, _feat(3, "GUT-O2-3", octave=2), _WEIGHTS)

        sum_a = reducer.merge_shard_entries({0: [e1], 1: [e2, e3]})
        sum_b = reducer.merge_shard_entries({1: [e3, e2], 0: [e1]})
        self.assertEqual(sum_a, sum_b)

        reducer.ingest_scored_batch(
            "m1", 0, [_feat(1, "GUT-O1-1", octave=1), _feat(2, "GUT-O2-2", octave=2)], _WEIGHTS
        )
        snap = reducer.snapshot()
        self.assertEqual(len(snap.octave_buckets), 2)


if __name__ == "__main__":
    unittest.main()
