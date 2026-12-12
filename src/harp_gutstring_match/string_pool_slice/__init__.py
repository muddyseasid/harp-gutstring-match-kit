"""Candidate gut-string catalog intake, causal slicing, and shard routing."""

from .contracts import (
    AcousticQuery,
    GutStringRecord,
    IntakePolicy,
    ShardSlice,
    SlicedPoolBatch,
    VARNISH_CODES,
)
from .service import StringPoolSlicer

__all__ = [
    "AcousticQuery",
    "GutStringRecord",
    "IntakePolicy",
    "ShardSlice",
    "SlicedPoolBatch",
    "StringPoolSlicer",
    "VARNISH_CODES",
]
