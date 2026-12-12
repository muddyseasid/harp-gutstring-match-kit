"""Unit tests for snap_risk_gate humidity drift, shard weighting, and lot quarantine."""

from __future__ import annotations

import math
import unittest

from harp_gutstring_match.snap_risk_gate import SnapRiskGate, SnapRiskPolicy
from harp_gutstring_match.string_pool_slice import GutStringRecord


def _string(
    seq: int,
    lot_id: str,
    gauge: float = 1.35,
    tension: float = 22.0,
    humidity: float = 48.0,
) -> GutStringRecord:
    return GutStringRecord(
        req_seq=seq,
        string_sku=f"GUT-O3-{lot_id}-{seq:03d}",
        octave_band=3,
        gauge_mm=gauge,
        working_tension_kg=tension,
        harmonic_decay_ms=1380.0,
        hall_humidity_pct=humidity,
        varnish_code="light_oil",
        lot_id=lot_id,
        recorded_ts=1000.0,
        relevance_label=0.7,
    )


class TestSnapRiskGate(unittest.TestCase):
    """Verify brittle-lot quarantine, extreme-logit shard weighting, drift, and fencing."""

    def test_brittle_overstressed_lot_quarantined_healthy_kept(self) -> None:
        gate = SnapRiskGate()
        records = [
            _string(1, "LOT-GOOD-1", gauge=1.40, tension=22.0, humidity=48.0),
            _string(2, "LOT-GOOD-2", gauge=1.35, tension=21.0, humidity=50.0),
            _string(3, "LOT-BRITTLE", gauge=0.55, tension=34.0, humidity=85.0),
        ]
        accepted, decision = gate.evaluate_batch(1, records)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(decision.quarantined_records_count, 1)
        self.assertIn("LOT-BRITTLE", decision.newly_quarantined_lots)
        self.assertIn("LOT-BRITTLE", decision.active_quarantined_lots)

    def test_high_humidity_outlier_zscore_triggers_quarantine(self) -> None:
        policy = SnapRiskPolicy(max_stress_index=100.0, quarantine_z_threshold=2.0)
        gate = SnapRiskGate(policy=policy)
        records = [
            _string(1, "LOT-A", gauge=1.40, tension=20.0, humidity=46.0),
            _string(2, "LOT-B", gauge=1.40, tension=20.4, humidity=47.0),
            _string(3, "LOT-C", gauge=1.40, tension=20.8, humidity=48.0),
            _string(4, "LOT-D", gauge=1.40, tension=21.0, humidity=49.0),
            _string(5, "LOT-HUMID-OUTLIER", gauge=1.10, tension=30.0, humidity=88.0),
        ]
        accepted, decision = gate.evaluate_batch(1, records)
        self.assertEqual(len(accepted), 4)
        self.assertEqual(decision.newly_quarantined_lots, ("LOT-HUMID-OUTLIER",))

    def test_overflow_underflow_safe_shard_weighting(self) -> None:
        gate = SnapRiskGate()
        high = gate.compute_normalized_shard_weights({0: 1500.0, 1: 1499.0, 2: -1500.0})
        low = gate.compute_normalized_shard_weights({0: -1500.0, 1: -1501.0, 2: -1503.0})

        for report in (high, low):
            weights = report.as_dict()
            self.assertTrue(all(math.isfinite(val) for val in weights.values()))
            self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
            self.assertGreater(weights[0], weights[1])

    def test_cross_batch_stress_drift_alert_detected(self) -> None:
        gate = SnapRiskGate(SnapRiskPolicy(drift_alert_threshold=0.25))
        _, dec_1 = gate.evaluate_batch(1, [_string(1, "LOT-A", gauge=1.50, tension=18.0, humidity=45.0)])
        _, dec_2 = gate.evaluate_batch(2, [_string(2, "LOT-A", gauge=1.15, tension=26.0, humidity=74.0)])
        self.assertFalse(dec_1.drift_alert)
        self.assertTrue(dec_2.drift_alert)
        self.assertGreater(dec_2.drift_ratio, 0.25)

    def test_rollback_releases_future_quarantines_and_drift_state(self) -> None:
        gate = SnapRiskGate()
        gate.evaluate_batch(1, [_string(1, "LOT-CLEAN", gauge=1.40, tension=20.0, humidity=45.0)])
        gate.evaluate_batch(2, [_string(2, "LOT-TEMP-BAD", gauge=0.52, tension=33.0, humidity=84.0)])
        self.assertIn("LOT-TEMP-BAD", gate.quarantined_lots)

        released = gate.reset_to_epoch(1)
        self.assertEqual(released, ["LOT-TEMP-BAD"])
        self.assertEqual(gate.quarantined_lots, ())
        self.assertEqual(gate.active_epoch, 1)

    def test_empty_batch_and_stale_epoch_guard(self) -> None:
        gate = SnapRiskGate()
        accepted, dec = gate.evaluate_batch(1, [])
        self.assertEqual(accepted, [])
        self.assertEqual(dec.accepted_records_count, 0)
        with self.assertRaises(ValueError):
            gate.evaluate_batch(0, [])


if __name__ == "__main__":
    unittest.main()
