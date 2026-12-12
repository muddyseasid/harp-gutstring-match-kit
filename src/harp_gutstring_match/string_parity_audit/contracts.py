"""Contracts for six-mode parity audits, fault-replay suites, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModeRunSummary:
    """Deterministic output digest captured from one execution partitioning mode."""

    mode_name: str
    micro_batches_executed: int
    active_count: int
    total_score_micro: int
    top_k_pairs: tuple[tuple[str, int], ...]
    updated_weights: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize mode summary into JSON-safe dict."""
        return {
            "mode_name": self.mode_name,
            "micro_batches_executed": self.micro_batches_executed,
            "active_count": self.active_count,
            "total_score_micro": self.total_score_micro,
            "top_k_pairs": [
                {"string_sku": sku, "score_micro": score}
                for sku, score in self.top_k_pairs
            ],
            "updated_weights": dict(self.updated_weights),
        }


@dataclass(frozen=True)
class ParityAuditReport:
    """Comparison report across single, micro, full, shuffled, sharded, and padded modes."""

    all_modes_equal: bool
    reference_mode: str
    reference_total_micro: int
    max_micro_delta: int
    mismatched_modes: tuple[str, ...]
    mode_summaries: tuple[ModeRunSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity report to JSON-compatible dictionary."""
        return {
            "all_modes_equal": self.all_modes_equal,
            "reference_mode": self.reference_mode,
            "reference_total_micro": self.reference_total_micro,
            "max_micro_delta": self.max_micro_delta,
            "mismatched_modes": list(self.mismatched_modes),
            "mode_summaries": [m.to_dict() for m in self.mode_summaries],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated pass/fail matrix for deterministic fault-injection replay."""

    all_passed: bool
    six_mode_parity_ok: bool
    idempotent_replay_ok: bool
    payload_conflict_blocked: bool
    late_withdrawal_exact_ok: bool
    rollback_fencing_ok: bool
    quarantine_and_overflow_safe: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault-replay outcome to JSON."""
        return {
            "all_passed": self.all_passed,
            "six_mode_parity_ok": self.six_mode_parity_ok,
            "idempotent_replay_ok": self.idempotent_replay_ok,
            "payload_conflict_blocked": self.payload_conflict_blocked,
            "late_withdrawal_exact_ok": self.late_withdrawal_exact_ok,
            "rollback_fencing_ok": self.rollback_fencing_ok,
            "quarantine_and_overflow_safe": self.quarantine_and_overflow_safe,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, latency, and tracemalloc peak-memory benchmark output."""

    items_processed: int
    batches_executed: int
    elapsed_seconds: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics to JSON."""
        return {
            "items_processed": self.items_processed,
            "batches_executed": self.batches_executed,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
        }
