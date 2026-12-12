"""Unit tests for string_parity_audit six-mode parity, fault replay, and benchmark."""

from __future__ import annotations

import unittest

from harp_gutstring_match.string_parity_audit import (
    StringParityAuditor,
    build_sample_catalog,
    build_sample_query,
)
from harp_gutstring_match.string_pool_slice import GutStringRecord


class TestStringParityAudit(unittest.TestCase):
    """Verify six-mode ranking parity, fault replay assertions, and O(N) benchmark."""

    def test_six_mode_parity_exact_zero_delta(self) -> None:
        auditor = StringParityAuditor(top_k=5)
        report = auditor.run_six_mode_parity()
        self.assertTrue(report.all_modes_equal)
        self.assertEqual(report.max_micro_delta, 0)
        self.assertEqual(report.mismatched_modes, ())
        self.assertEqual(len(report.mode_summaries), 6)

    def test_six_mode_parity_identical_top_k_and_weights(self) -> None:
        auditor = StringParityAuditor(top_k=6)
        catalog = build_sample_catalog(count=18, start_seq=10)
        report = auditor.run_six_mode_parity(records=catalog, micro_batch_size=4)
        ref = report.mode_summaries[0]
        for summary in report.mode_summaries[1:]:
            self.assertEqual(summary.total_score_micro, ref.total_score_micro)
            self.assertEqual(summary.top_k_pairs, ref.top_k_pairs)
            self.assertEqual(summary.updated_weights, ref.updated_weights)

    def test_six_mode_parity_handles_exact_score_ties(self) -> None:
        query = build_sample_query()
        tied_catalog = [
            GutStringRecord(
                req_seq=seq,
                string_sku=f"GUT-O3-TIE-{seq:02d}",
                octave_band=3,
                gauge_mm=1.40,
                working_tension_kg=24.5,
                harmonic_decay_ms=1420.0,
                hall_humidity_pct=48.0,
                varnish_code="light_oil",
                lot_id="LOT-TIE",
                recorded_ts=1_700_000_010.0,
                relevance_label=0.85,
            )
            for seq in (9, 2, 7, 1, 5, 3)
        ]
        auditor = StringParityAuditor(top_k=6)
        report = auditor.run_six_mode_parity(records=tied_catalog, query=query, micro_batch_size=2)
        self.assertTrue(report.all_modes_equal)
        expected_skus = [f"GUT-O3-TIE-{s:02d}" for s in (1, 2, 3, 5, 7, 9)]
        for summary in report.mode_summaries:
            self.assertEqual([sku for sku, _ in summary.top_k_pairs], expected_skus)

    def test_fault_replay_passes_all_invariants(self) -> None:
        auditor = StringParityAuditor(top_k=5)
        report = auditor.run_fault_replay()
        self.assertTrue(report.all_passed)
        self.assertTrue(report.six_mode_parity_ok)
        self.assertTrue(report.idempotent_replay_ok)
        self.assertTrue(report.payload_conflict_blocked)
        self.assertTrue(report.late_withdrawal_exact_ok)
        self.assertTrue(report.rollback_fencing_ok)
        self.assertTrue(report.quarantine_and_overflow_safe)

    def test_benchmark_reports_throughput_p95_and_bounded_memory(self) -> None:
        auditor = StringParityAuditor(top_k=5)
        metrics = auditor.run_benchmark(items=120, batches=6)
        self.assertEqual(metrics.items_processed, 120)
        self.assertEqual(metrics.batches_executed, 6)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_latency_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertLess(metrics.peak_memory_kib, 16384.0)

    def test_sample_catalog_and_query_builders_deterministic(self) -> None:
        c1 = build_sample_catalog(count=10, start_seq=5)
        c2 = build_sample_catalog(count=10, start_seq=5)
        self.assertEqual(c1, c2)
        self.assertEqual(len(c1), 10)


if __name__ == "__main__":
    unittest.main()
