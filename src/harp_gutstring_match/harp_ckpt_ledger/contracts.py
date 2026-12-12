"""Contracts and error hierarchy for the SQLite WAL checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class LedgerError(RuntimeError):
    """Base exception for checkpoint ledger failures."""


class EpochConflictError(LedgerError):
    """Raised when an optimistic expected_epoch does not match the active epoch."""


class PayloadConflictError(LedgerError):
    """Raised when a batch_key is reused with a mismatched payload digest."""


class BatchNotFoundError(LedgerError):
    """Raised when attempting to withdraw a non-existent or inactive batch."""


@dataclass(frozen=True)
class EpochRecord:
    """Committed epoch checkpoint stored in harp_epochs."""

    epoch_id: int
    version_tag: str
    weights_json: str
    step_index: int
    total_micro_score: int
    active_count: int
    created_ts: float
    is_active: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize epoch record into JSON-friendly mapping."""
        return {
            "epoch_id": self.epoch_id,
            "version_tag": self.version_tag,
            "weights_json": self.weights_json,
            "step_index": self.step_index,
            "total_micro_score": self.total_micro_score,
            "active_count": self.active_count,
            "created_ts": self.created_ts,
            "is_active": self.is_active,
        }


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotency and score-delta receipt stored in string_rank_receipts."""

    batch_key: str
    epoch_id: int
    payload_hash: str
    item_count: int
    micro_score_delta: int
    status: str
    committed_ts: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch receipt into JSON-friendly mapping."""
        return {
            "batch_key": self.batch_key,
            "epoch_id": self.epoch_id,
            "payload_hash": self.payload_hash,
            "item_count": self.item_count,
            "micro_score_delta": self.micro_score_delta,
            "status": self.status,
            "committed_ts": self.committed_ts,
        }


@dataclass(frozen=True)
class WithdrawnSetRecord:
    """Audit record for a late-retracted batch stored in withdrawn_sets."""

    batch_key: str
    withdrawn_at_epoch: int
    reason: str
    withdrawn_ts: float


@dataclass(frozen=True)
class CommitOutcome:
    """Result of committing or idempotently replaying a batch."""

    replayed: bool
    epoch: EpochRecord
    receipt: BatchReceipt


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of atomically rolling back ledger state to an earlier epoch."""

    previous_epoch_id: int
    restored_epoch: EpochRecord
    rolled_back_batches: tuple[str, ...]
