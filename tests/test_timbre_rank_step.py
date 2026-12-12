"""Unit tests for timbre_rank_step micro-batch gradient accumulation and fencing."""

from __future__ import annotations

from decimal import Decimal
import math
import unittest

from harp_gutstring_match.tension_pitch_norm import NormalizedStringFeature
from harp_gutstring_match.timbre_rank_step import (
    OptimizerPolicy,
    RankingWeights,
    StaleEpochError,
    TimbreRankOptimizer,
)


def _feat(seq: int, t: str, d: str, h: str, v: str, label: str) -> NormalizedStringFeature:
    return NormalizedStringFeature(
        req_seq=seq,
        string_sku=f"GUT-O3-{seq:03d}",
        octave_band=3,
        lot_id="LOT-OPT-A",
        tension_z=Decimal("0"),
        decay_z=Decimal("0"),
        tension_compliance=Decimal(t),
        decay_compliance=Decimal(d),
        humidity_compliance=Decimal(h),
        varnish_compliance=Decimal(v),
        relevance_label=Decimal(label),
    )


class TestTimbreRankStep(unittest.TestCase):
    """Verify batch-invariant gradients, clipping, decay, overflow safety, and rollback."""

    def test_micro_batch_accumulation_matches_full_batch_exactly(self) -> None:
        features = [
            _feat(1, "0.95", "0.70", "0.80", "1.00", "0.95"),
            _feat(2, "0.40", "0.85", "0.60", "0.55", "0.25"),
            _feat(3, "0.88", "0.92", "0.75", "0.20", "0.80"),
            _feat(4, "0.62", "0.55", "0.90", "1.00", "0.50"),
            _feat(5, "0.77", "0.68", "0.82", "0.55", "0.70"),
        ]
        opt_full = TimbreRankOptimizer()
        opt_full.accumulate_micro_batch(0, features)
        res_full = opt_full.step(0, next_epoch_id=1)

        opt_single = TimbreRankOptimizer()
        for item in reversed(features):
            opt_single.accumulate_micro_batch(0, [item])
        res_single = opt_single.step(0, next_epoch_id=1)

        self.assertEqual(res_full.updated_weights, res_single.updated_weights)
        self.assertEqual(res_full.raw_grad_norm, res_single.raw_grad_norm)

    def test_norm_clipping_and_simplex_normalization(self) -> None:
        policy = OptimizerPolicy(initial_lr=Decimal("0.20"), max_grad_norm=Decimal("0.05"))
        opt = TimbreRankOptimizer(policy=policy)
        opt.accumulate_micro_batch(0, [_feat(1, "1.0", "1.0", "1.0", "1.0", "0.0")])
        res = opt.step(0, next_epoch_id=1)
        self.assertTrue(res.clipped)
        total = sum(res.updated_weights.as_tuple(), Decimal("0"))
        self.assertEqual(total, Decimal("1.000000000000"))

    def test_step_decay_learning_rate_schedule(self) -> None:
        policy = OptimizerPolicy(
            initial_lr=Decimal("0.10"),
            decay_rate=Decimal("0.50"),
            decay_every=2,
        )
        opt = TimbreRankOptimizer(policy=policy)
        feat = [_feat(1, "0.8", "0.7", "0.9", "1.0", "0.9")]
        lrs: list[Decimal] = []
        for ep in range(4):
            opt.accumulate_micro_batch(ep, feat)
            res = opt.step(ep, next_epoch_id=ep + 1)
            lrs.append(res.learning_rate)
        self.assertEqual(lrs[0], Decimal("0.100000000000"))
        self.assertEqual(lrs[1], Decimal("0.100000000000"))
        self.assertEqual(lrs[2], Decimal("0.050000000000"))
        self.assertEqual(lrs[3], Decimal("0.050000000000"))

    def test_listwise_probabilities_safe_on_extreme_scores(self) -> None:
        opt = TimbreRankOptimizer()
        high_probs = opt.listwise_probabilities([1200.0, 1199.0, -1200.0])
        low_probs = opt.listwise_probabilities([-1200.0, -1201.0, -1205.0])
        for probs in (high_probs, low_probs):
            self.assertTrue(all(math.isfinite(p) for p in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=9)
            self.assertGreater(probs[0], probs[1])

    def test_stale_epoch_accumulation_raises_error(self) -> None:
        opt = TimbreRankOptimizer()
        opt.advance_epoch(2)
        with self.assertRaises(StaleEpochError):
            opt.accumulate_micro_batch(1, [_feat(1, "0.8", "0.8", "0.8", "0.8", "0.8")])

    def test_rollback_purges_uncommitted_staged_gradients(self) -> None:
        opt = TimbreRankOptimizer()
        init_w = opt.weights
        opt.accumulate_micro_batch(0, [_feat(1, "0.9", "0.8", "0.7", "0.6", "1.0")])
        opt.step(0, next_epoch_id=1)
        ep1_w = opt.weights

        opt.accumulate_micro_batch(1, [_feat(2, "0.1", "0.2", "0.3", "0.4", "0.0")])
        self.assertEqual(opt.staged_summary().staged_count, 1)

        purged = opt.rollback_to_epoch(0, init_w, restored_step_index=0)
        self.assertEqual(purged, 1)
        self.assertEqual(opt.staged_summary().staged_count, 0)
        self.assertEqual(opt.staged_summary().staged_grad_micro, (0, 0, 0, 0))
        self.assertEqual(opt.weights, init_w)
        self.assertNotEqual(ep1_w, init_w)


if __name__ == "__main__":
    unittest.main()
