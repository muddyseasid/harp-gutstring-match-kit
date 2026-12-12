"""Unit tests for tension_pitch_norm offset invariance, zero-variance, and fencing."""

from __future__ import annotations

from decimal import Decimal
import unittest

from harp_gutstring_match.string_pool_slice import AcousticQuery, GutStringRecord
from harp_gutstring_match.tension_pitch_norm import NormConfig, TensionPitchNormalizer


def _rec(
    seq: int,
    octave: int,
    tension: float,
    decay: float,
    humidity: float = 48.0,
    varnish: str = "light_oil",
) -> GutStringRecord:
    return GutStringRecord(
        req_seq=seq,
        string_sku=f"GUT-O{octave}-{seq:03d}",
        octave_band=octave,
        gauge_mm=1.35,
        working_tension_kg=tension,
        harmonic_decay_ms=decay,
        hall_humidity_pct=humidity,
        varnish_code=varnish,
        lot_id="LOT-NORM-A",
        recorded_ts=1000.0,
        relevance_label=0.75,
    )


def _qry(tension: float = 24.0, decay: float = 1400.0) -> AcousticQuery:
    return AcousticQuery(
        query_id="Q-NORM",
        target_tension_kg=tension,
        target_decay_ms=decay,
        hall_humidity_pct=48.0,
        preferred_varnish="light_oil",
        cutoff_ts=2000.0,
    )


class TestTensionPitchNorm(unittest.TestCase):
    """Verify shift invariance, zero-variance/empty-octave safety, and epoch fencing."""

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        norm = TensionPitchNormalizer()
        offset = 1_000_000_000.0
        base_records = [
            _rec(1, 3, 22.1, 1380.2),
            _rec(2, 3, 24.4, 1415.6),
            _rec(3, 3, 25.9, 1442.8),
            _rec(4, 3, 27.3, 1470.4),
        ]
        shifted_records = [
            _rec(r.req_seq, r.octave_band, r.working_tension_kg + offset, r.harmonic_decay_ms + offset)
            for r in base_records
        ]
        base_prof = norm.fit_octave_profile(3, base_records)
        shift_prof = norm.fit_octave_profile(3, shifted_records)

        self.assertEqual(base_prof.tension_scale, shift_prof.tension_scale)
        self.assertEqual(base_prof.decay_scale, shift_prof.decay_scale)

        base_feats = norm.normalize_batch(base_records, _qry(24.5, 1420.0), {3: base_prof})
        shift_feats = norm.normalize_batch(
            shifted_records, _qry(24.5 + offset, 1420.0 + offset), {3: shift_prof}
        )
        for bf, sf in zip(base_feats, shift_feats):
            self.assertEqual(bf.tension_z, sf.tension_z)
            self.assertEqual(bf.decay_z, sf.decay_z)
            self.assertEqual(bf.tension_compliance, sf.tension_compliance)
            self.assertEqual(bf.decay_compliance, sf.decay_compliance)

    def test_zero_variance_octave_safe_guard(self) -> None:
        norm = TensionPitchNormalizer(NormConfig(default_scale=Decimal("1.0")))
        constant_records = [_rec(i, 2, 20.0, 1200.0) for i in range(1, 5)]
        profile = norm.fit_octave_profile(2, constant_records)
        self.assertTrue(profile.is_zero_variance)
        self.assertFalse(profile.is_empty)
        self.assertEqual(profile.tension_scale, Decimal("1.0"))

        feats = norm.normalize_batch(constant_records, _qry(20.0, 1200.0), {2: profile})
        for feat in feats:
            self.assertEqual(feat.tension_z, Decimal("0.000000000000"))
            self.assertEqual(feat.tension_compliance, Decimal("1.000000000000"))

    def test_empty_octave_safe_guard(self) -> None:
        norm = TensionPitchNormalizer()
        records = [_rec(1, 3, 24.0, 1400.0)]
        empty_prof = norm.fit_octave_profile(5, records)
        self.assertTrue(empty_prof.is_empty)
        self.assertEqual(empty_prof.sample_count, 0)
        self.assertEqual(empty_prof.tension_scale, Decimal("1.0"))

    def test_varnish_and_humidity_compliance_bounds(self) -> None:
        norm = TensionPitchNormalizer()
        exact = norm.normalize_record(_rec(1, 3, 24.0, 1400.0, 48.0, "light_oil"), _qry())
        neighbor = norm.normalize_record(_rec(2, 3, 24.0, 1400.0, 68.0, "raw"), _qry())
        far = norm.normalize_record(_rec(3, 3, 24.0, 1400.0, 98.0, "double_lacquer"), _qry())

        self.assertEqual(exact.varnish_compliance, Decimal("1.000000000000"))
        self.assertEqual(exact.humidity_compliance, Decimal("1.000000000000"))
        self.assertEqual(neighbor.varnish_compliance, Decimal("0.550000000000"))
        self.assertGreater(neighbor.humidity_compliance, far.humidity_compliance)
        self.assertGreaterEqual(far.humidity_compliance, Decimal("0"))

    def test_epoch_profile_pinning_and_rollback_fencing(self) -> None:
        norm = TensionPitchNormalizer()
        ep1_prof = norm.fit_all_octaves([_rec(1, 3, 24.0, 1400.0), _rec(2, 3, 26.0, 1450.0)])
        ep2_prof = norm.fit_all_octaves([_rec(3, 4, 30.0, 1600.0), _rec(4, 4, 32.0, 1650.0)])

        norm.pin_epoch_profiles(1, ep1_prof)
        norm.pin_epoch_profiles(2, ep2_prof)
        self.assertEqual(norm.active_epoch, 2)
        self.assertIsNotNone(norm.get_profile(4))

        norm.reset_to_epoch(1)
        self.assertEqual(norm.active_epoch, 1)
        self.assertIsNotNone(norm.get_profile(3))
        self.assertIsNone(norm.get_profile(4))

    def test_stale_epoch_pin_rejected(self) -> None:
        norm = TensionPitchNormalizer()
        norm.pin_epoch_profiles(2, {})
        with self.assertRaises(ValueError):
            norm.pin_epoch_profiles(1, {})


if __name__ == "__main__":
    unittest.main()
