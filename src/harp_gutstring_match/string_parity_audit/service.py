"""Six-mode parity verification, fault-replay runner, and tracemalloc benchmark."""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from typing import Sequence

from harp_gutstring_match.harp_ckpt_ledger import HarpCheckpointLedger, PayloadConflictError
from harp_gutstring_match.octave_shard_sum import OctaveShardReducer
from harp_gutstring_match.snap_risk_gate import SnapRiskGate
from harp_gutstring_match.string_pool_slice import (
    AcousticQuery,
    GutStringRecord,
    StringPoolSlicer,
    VARNISH_CODES,
)
from harp_gutstring_match.tension_pitch_norm import TensionPitchNormalizer
from harp_gutstring_match.timbre_rank_step import RankingWeights, TimbreRankOptimizer

from .contracts import BenchMetrics, FaultReplayReport, ModeRunSummary, ParityAuditReport


def build_sample_query(cutoff_ts: float = 1_700_000_500.0) -> AcousticQuery:
    """Build a representative concert-harp acoustic matching query."""
    return AcousticQuery(
        "Q-CONCERT-O3-A4", 24.5, 1420.0, 48.0, "light_oil", cutoff_ts, None
    )


def build_sample_catalog(
    count: int = 12, base_ts: float = 1_700_000_000.0, start_seq: int = 1
) -> list[GutStringRecord]:
    """Generate deterministic concert-harp gut-string candidate records."""
    records: list[GutStringRecord] = []
    for idx in range(count):
        octave = (idx % 5) + 1
        seq = start_seq + idx
        records.append(
            GutStringRecord(
                req_seq=seq,
                string_sku=f"GUT-O{octave}-S{seq:04d}",
                octave_band=octave,
                gauge_mm=round(0.76 + octave * 0.24 + (idx % 3) * 0.04, 3),
                working_tension_kg=round(16.0 + octave * 3.4 + ((idx * 7) % 5) * 0.45, 3),
                harmonic_decay_ms=round(1150.0 + octave * 95.0 + ((idx * 13) % 7) * 28.0, 2),
                hall_humidity_pct=round(42.0 + ((idx * 5) % 15), 2),
                varnish_code=VARNISH_CODES[idx % len(VARNISH_CODES)],
                lot_id=f"LOT-2026-{(idx % 3) + 1:02d}A",
                recorded_ts=base_ts + idx * 5.0,
                relevance_label=min(1.0, round(0.25 + ((idx * 3) % 8) * 0.1, 2)),
            )
        )
    return records


class StringParityAuditor:
    """Verify six-mode determinism, rollback/withdrawal safety, and O(N) memory."""

    def __init__(self, top_k: int = 5) -> None:
        self._top_k = top_k

    def _run_partitioned_mode(
        self,
        mode_name: str,
        chunks: Sequence[Sequence[GutStringRecord]],
        query: AcousticQuery,
        initial_weights: RankingWeights,
    ) -> ModeRunSummary:
        slicer, normalizer = StringPoolSlicer(), TensionPitchNormalizer()
        reducer = OctaveShardReducer(top_k=self._top_k)
        optimizer = TimbreRankOptimizer(initial_weights=initial_weights)
        w_tuple = optimizer.weights.as_tuple()
        for idx, chunk in enumerate(chunks):
            sliced = slicer.slice_pool(f"{mode_name}-c{idx}", chunk, query)
            if not sliced.valid_records:
                continue
            feats = normalizer.normalize_batch(sliced.valid_records, query)
            reducer.ingest_scored_batch(f"{mode_name}-c{idx}", 0, feats, w_tuple)
            optimizer.accumulate_micro_batch(0, feats)
        step_res = optimizer.step(0, next_epoch_id=1)
        snap = reducer.snapshot(k=self._top_k)
        return ModeRunSummary(
            mode_name=mode_name,
            micro_batches_executed=len(chunks),
            active_count=snap.active_count,
            total_score_micro=snap.total_score_micro,
            top_k_pairs=tuple((item.string_sku, item.score_micro) for item in snap.top_k),
            updated_weights=step_res.updated_weights.to_dict(),
        )

    def run_six_mode_parity(
        self,
        records: Sequence[GutStringRecord] | None = None,
        query: AcousticQuery | None = None,
        micro_batch_size: int = 3,
    ) -> ParityAuditReport:
        """Compare single, micro, full, shuffled, sharded, and padded execution modes."""
        catalog = list(records) if records is not None else build_sample_catalog(count=15)
        target_q = query or build_sample_query()
        views = StringPoolSlicer().build_execution_views(catalog, micro_batch_size=micro_batch_size)
        base_w = RankingWeights()
        summaries = [
            self._run_partitioned_mode(name, views[name], target_q, base_w)
            for name in ("single", "micro", "full", "shuffled", "sharded", "padded")
        ]
        ref = next(m for m in summaries if m.mode_name == "full")
        mismatched: list[str] = []
        max_delta = 0
        for item in summaries:
            delta = abs(item.total_score_micro - ref.total_score_micro)
            max_delta = max(max_delta, delta)
            if (
                delta != 0
                or item.top_k_pairs != ref.top_k_pairs
                or item.updated_weights != ref.updated_weights
                or item.active_count != ref.active_count
            ):
                mismatched.append(item.mode_name)
        return ParityAuditReport(
            all_modes_equal=not mismatched,
            reference_mode=ref.mode_name,
            reference_total_micro=ref.total_score_micro,
            max_micro_delta=max_delta,
            mismatched_modes=tuple(mismatched),
            mode_summaries=tuple(summaries),
        )

    def run_fault_replay(self) -> FaultReplayReport:
        """Execute parity, idempotency, withdrawal, rollback fencing, and risk checks."""
        parity = self.run_six_mode_parity()
        slicer, normalizer = StringPoolSlicer(), TensionPitchNormalizer()
        reducer, optimizer = OctaveShardReducer(top_k=self._top_k), TimbreRankOptimizer()
        risk_gate, ledger = SnapRiskGate(), HarpCheckpointLedger(db_path=":memory:")
        try:
            query = build_sample_query()
            batch_a, batch_b = build_sample_catalog(6, start_seq=1), build_sample_catalog(6, start_seq=101)
            slice_a = slicer.slice_pool("fault-a", batch_a, query)
            feats_a = normalizer.normalize_batch(slice_a.valid_records, query)
            _, delta_a = reducer.ingest_scored_batch("fault-a", 1, feats_a, optimizer.weights.as_tuple())
            optimizer.accumulate_micro_batch(0, feats_a)
            step_a = optimizer.step(0, next_epoch_id=1)
            w_json_a = json.dumps(step_a.updated_weights.to_dict(), sort_keys=True)
            out_a = ledger.commit_batch(
                "fault-a", 0, slice_a.payload_hash, len(feats_a), delta_a,
                w_json_a, step_a.step_index, reducer.total_score_micro, reducer.active_count,
            )
            rep_a = ledger.commit_batch(
                "fault-a", 0, slice_a.payload_hash, len(feats_a), delta_a,
                w_json_a, step_a.step_index, reducer.total_score_micro, reducer.active_count,
            )
            idempotent_ok = (not out_a.replayed) and rep_a.replayed

            conflict_blocked = False
            try:
                ledger.commit_batch(
                    "fault-a", 1, "tampered-hash", len(feats_a), delta_a,
                    w_json_a, step_a.step_index, reducer.total_score_micro, reducer.active_count,
                )
            except PayloadConflictError:
                conflict_blocked = True

            pre_b_total = reducer.total_score_micro
            slice_b = slicer.slice_pool("fault-b", batch_b, query)
            feats_b = normalizer.normalize_batch(slice_b.valid_records, query)
            _, delta_b = reducer.ingest_scored_batch("fault-b", 2, feats_b, optimizer.weights.as_tuple())
            ledger.commit_batch(
                "fault-b", 1, slice_b.payload_hash, len(feats_b), delta_b,
                json.dumps(optimizer.weights.to_dict(), sort_keys=True),
                optimizer.step_index, reducer.total_score_micro, reducer.active_count,
            )
            reducer.retract_batch("fault-b")
            ledger.withdraw_batch("fault-b", "late_retraction", reducer.total_score_micro, reducer.active_count)
            withdrawal_ok = reducer.total_score_micro == pre_b_total

            brittle = GutStringRecord(
                999, "GUT-O1-BRITTLE", 1, 0.52, 34.0, 980.0, 86.0, "raw", "LOT-BRITTLE-X", 1_700_000_050.0, 0.2
            )
            normalizer.pin_epoch_profiles(2, normalizer.fit_all_octaves(batch_b))
            _, gate_dec = risk_gate.evaluate_batch(2, [*batch_a[:3], brittle])
            s_weights = risk_gate.compute_normalized_shard_weights({0: 1400.0, 1: -1400.0, 2: 1399.0})
            quarantine_ok = (
                "LOT-BRITTLE-X" in gate_dec.active_quarantined_lots
                and all(math.isfinite(w) for _, w in s_weights.shard_weights)
                and abs(sum(w for _, w in s_weights.shard_weights) - 1.0) < 1e-9
            )

            optimizer.advance_epoch(2)
            optimizer.accumulate_micro_batch(2, feats_b[:2])
            rb = ledger.rollback_to_epoch(1)
            normalizer.reset_to_epoch(1)
            reducer.reset_to_epoch(1)
            purged = optimizer.rollback_to_epoch(
                1, RankingWeights.from_dict(json.loads(rb.restored_epoch.weights_json)), rb.restored_epoch.step_index
            )
            released = risk_gate.reset_to_epoch(1)
            rollback_ok = (
                ledger.get_active_epoch().epoch_id == 1
                and normalizer.active_epoch == 1
                and reducer.active_epoch == 1
                and optimizer.staged_summary().staged_count == 0
                and purged == 2
                and "LOT-BRITTLE-X" in released
            )
            all_ok = all((parity.all_modes_equal, idempotent_ok, conflict_blocked, withdrawal_ok, rollback_ok, quarantine_ok))
            return FaultReplayReport(
                all_passed=all_ok,
                six_mode_parity_ok=parity.all_modes_equal,
                idempotent_replay_ok=idempotent_ok,
                payload_conflict_blocked=conflict_blocked,
                late_withdrawal_exact_ok=withdrawal_ok,
                rollback_fencing_ok=rollback_ok,
                quarantine_and_overflow_safe=quarantine_ok,
                details={"reference_total_micro": parity.reference_total_micro, "purged_staged_samples": purged, "released_lots_on_rollback": released},
            )
        finally:
            ledger.close()

    def run_benchmark(self, items: int = 600, batches: int = 12) -> BenchMetrics:
        """Benchmark streaming micro-batch scoring with tracemalloc peak memory tracking."""
        total_items = max(1, items)
        num_batches = max(1, min(batches, total_items))
        per_batch = max(1, total_items // num_batches)
        query, slicer = build_sample_query(), StringPoolSlicer()
        normalizer, optimizer = TensionPitchNormalizer(), TimbreRankOptimizer()

        latencies_ms: list[float] = []
        processed = 0
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        start_wall = time.perf_counter()

        for b_idx in range(num_batches):
            b_size = total_items - processed if b_idx == num_batches - 1 else per_batch
            if b_size <= 0:
                break
            t0 = time.perf_counter()
            sliced = slicer.slice_pool(f"bench-{b_idx}", build_sample_catalog(b_size, start_seq=processed + 1), query)
            feats = normalizer.normalize_batch(sliced.valid_records, query)
            OctaveShardReducer(top_k=self._top_k).ingest_scored_batch(
                f"bench-{b_idx}", b_idx, feats, optimizer.weights.as_tuple()
            )
            optimizer.accumulate_micro_batch(b_idx, feats)
            optimizer.step(b_idx, next_epoch_id=b_idx + 1)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            processed += len(feats)

        elapsed = max(1e-6, time.perf_counter() - start_wall)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        return BenchMetrics(
            processed, len(latencies_ms), elapsed, processed / elapsed,
            latencies_ms[max(0, p95_idx)], peak_bytes / 1024.0,
        )
