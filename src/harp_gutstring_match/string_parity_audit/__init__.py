"""Six-mode ranking parity auditor, fault-replay verifier, and memory benchmark runner."""

from .contracts import (
    BenchMetrics,
    FaultReplayReport,
    ModeRunSummary,
    ParityAuditReport,
)
from .service import (
    StringParityAuditor,
    build_sample_catalog,
    build_sample_query,
)

__all__ = [
    "BenchMetrics",
    "FaultReplayReport",
    "ModeRunSummary",
    "ParityAuditReport",
    "StringParityAuditor",
    "build_sample_catalog",
    "build_sample_query",
]
