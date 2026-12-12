"""Unit tests for harp_ckpt_ledger SQLite WAL concurrency, idempotency, and rollback."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from harp_gutstring_match.harp_ckpt_ledger import (
    BatchNotFoundError,
    EpochConflictError,
    HarpCheckpointLedger,
    LedgerError,
    PayloadConflictError,
)


def _weights_json(tension: str = "0.42") -> str:
    return json.dumps(
        {"tension": tension, "decay": "0.28", "humidity": "0.18", "varnish": "0.12"},
        sort_keys=True,
    )


class TestHarpCkptLedger(unittest.TestCase):
    """Verify WAL mode, BEGIN IMMEDIATE epoch locks, idempotency, withdrawal, and rollback."""

    def test_disk_database_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "harp_ledger.sqlite3")
            ledger = HarpCheckpointLedger(db_path=db_file)
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                self.assertEqual(ledger.get_active_epoch().epoch_id, 0)
            finally:
                ledger.close()

    def test_idempotent_replay_and_payload_conflict_detection(self) -> None:
        ledger = HarpCheckpointLedger(db_path=":memory:")
        try:
            first = ledger.commit_batch(
                batch_key="k-001",
                expected_epoch=0,
                payload_hash="hash-aaa",
                item_count=5,
                micro_score_delta=123456,
                new_weights_json=_weights_json("0.43"),
                new_step_index=1,
                new_total_micro_score=123456,
                new_active_count=5,
            )
            self.assertFalse(first.replayed)
            self.assertEqual(first.epoch.epoch_id, 1)

            replay = ledger.commit_batch(
                batch_key="k-001",
                expected_epoch=0,
                payload_hash="hash-aaa",
                item_count=5,
                micro_score_delta=123456,
                new_weights_json=_weights_json("0.43"),
                new_step_index=1,
                new_total_micro_score=123456,
                new_active_count=5,
            )
            self.assertTrue(replay.replayed)
            self.assertEqual(ledger.get_active_epoch().epoch_id, 1)

            with self.assertRaises(PayloadConflictError):
                ledger.commit_batch(
                    batch_key="k-001",
                    expected_epoch=1,
                    payload_hash="hash-bbb-tampered",
                    item_count=5,
                    micro_score_delta=999999,
                    new_weights_json=_weights_json("0.44"),
                    new_step_index=2,
                    new_total_micro_score=999999,
                    new_active_count=5,
                )
        finally:
            ledger.close()

    def test_optimistic_epoch_conflict_rejected(self) -> None:
        ledger = HarpCheckpointLedger(db_path=":memory:")
        try:
            ledger.commit_batch(
                batch_key="k-ep1",
                expected_epoch=0,
                payload_hash="h1",
                item_count=2,
                micro_score_delta=500,
                new_weights_json=_weights_json(),
                new_step_index=1,
                new_total_micro_score=500,
                new_active_count=2,
            )
            with self.assertRaises(EpochConflictError):
                ledger.commit_batch(
                    batch_key="k-stale",
                    expected_epoch=0,
                    payload_hash="h2",
                    item_count=2,
                    micro_score_delta=600,
                    new_weights_json=_weights_json(),
                    new_step_index=2,
                    new_total_micro_score=1100,
                    new_active_count=4,
                )
        finally:
            ledger.close()

    def test_late_batch_withdrawal_records_audit_and_updates_totals(self) -> None:
        ledger = HarpCheckpointLedger(db_path=":memory:")
        try:
            ledger.commit_batch(
                batch_key="k-wd",
                expected_epoch=0,
                payload_hash="hw",
                item_count=4,
                micro_score_delta=4000,
                new_weights_json=_weights_json(),
                new_step_index=1,
                new_total_micro_score=4000,
                new_active_count=4,
            )
            wd = ledger.withdraw_batch("k-wd", "damaged_gut_spool", 0, 0)
            self.assertEqual(wd.batch_key, "k-wd")
            self.assertEqual(ledger.get_receipt("k-wd").status, "WITHDRAWN")
            self.assertEqual(ledger.get_active_epoch().total_micro_score, 0)
            self.assertEqual(len(ledger.list_withdrawn()), 1)

            with self.assertRaises(BatchNotFoundError):
                ledger.withdraw_batch("k-wd", "duplicate", 0, 0)
        finally:
            ledger.close()

    def test_version_rollback_reverts_epochs_and_receipts(self) -> None:
        ledger = HarpCheckpointLedger(db_path=":memory:")
        try:
            ledger.commit_batch(
                batch_key="b1",
                expected_epoch=0,
                payload_hash="h1",
                item_count=3,
                micro_score_delta=300,
                new_weights_json=_weights_json("0.41"),
                new_step_index=1,
                new_total_micro_score=300,
                new_active_count=3,
            )
            ledger.commit_batch(
                batch_key="b2",
                expected_epoch=1,
                payload_hash="h2",
                item_count=3,
                micro_score_delta=500,
                new_weights_json=_weights_json("0.40"),
                new_step_index=2,
                new_total_micro_score=800,
                new_active_count=6,
            )
            outcome = ledger.rollback_to_epoch(1)
            self.assertEqual(outcome.previous_epoch_id, 2)
            self.assertEqual(outcome.restored_epoch.epoch_id, 1)
            self.assertEqual(outcome.rolled_back_batches, ("b2",))
            self.assertEqual(ledger.get_active_epoch().epoch_id, 1)
            self.assertEqual(ledger.get_receipt("b2").status, "ROLLED_BACK")
        finally:
            ledger.close()

    def test_rollback_invalid_target_epoch_raises_ledger_error(self) -> None:
        ledger = HarpCheckpointLedger(db_path=":memory:")
        try:
            with self.assertRaises(LedgerError):
                ledger.rollback_to_epoch(5)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
