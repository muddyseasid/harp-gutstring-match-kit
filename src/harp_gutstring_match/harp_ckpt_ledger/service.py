"""SQLite WAL ledger with BEGIN IMMEDIATE locks, idempotency, withdrawal, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

from .contracts import (
    BatchNotFoundError,
    BatchReceipt,
    CommitOutcome,
    EpochConflictError,
    EpochRecord,
    LedgerError,
    PayloadConflictError,
    RollbackOutcome,
    WithdrawnSetRecord,
)

_DEFAULT_WEIGHTS_JSON = json.dumps(
    {"tension": "0.420000000000", "decay": "0.280000000000", "humidity": "0.180000000000", "varnish": "0.120000000000"},
    sort_keys=True,
)
_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS harp_epochs ("
    "epoch_id INTEGER PRIMARY KEY, version_tag TEXT NOT NULL, weights_json TEXT NOT NULL, "
    "step_index INTEGER NOT NULL, total_micro_score INTEGER NOT NULL, "
    "active_count INTEGER NOT NULL, created_ts REAL NOT NULL, is_active INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS string_rank_receipts ("
    "batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, payload_hash TEXT NOT NULL, "
    "item_count INTEGER NOT NULL, micro_score_delta INTEGER NOT NULL, "
    "status TEXT NOT NULL, committed_ts REAL NOT NULL);",
    "CREATE TABLE IF NOT EXISTS withdrawn_sets ("
    "batch_key TEXT PRIMARY KEY, withdrawn_at_epoch INTEGER NOT NULL, "
    "reason TEXT NOT NULL, withdrawn_ts REAL NOT NULL);",
)


class HarpCheckpointLedger:
    """Transactional SQLite WAL ledger for harp string ranking epochs and receipts."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_weights_json: str = _DEFAULT_WEIGHTS_JSON,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            db_path, timeout=busy_timeout_ms / 1000.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema(busy_timeout_ms, initial_weights_json)

    @property
    def journal_mode(self) -> str:
        """Return active SQLite journal mode reported by PRAGMA journal_mode."""
        return self._journal_mode

    @property
    def db_path(self) -> str:
        """Return configured SQLite database path."""
        return self._db_path

    def _init_schema(self, busy_timeout_ms: int, initial_weights_json: str) -> str:
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute("PRAGMA journal_mode=WAL;").fetchone()
            mode = str(row[0]).lower() if row else "unknown"
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute("BEGIN IMMEDIATE;")
            try:
                for stmt in _SCHEMA_SQL:
                    cur.execute(stmt)
                if cur.execute("SELECT COUNT(*) FROM harp_epochs;").fetchone()[0] == 0:
                    cur.execute(
                        "INSERT INTO harp_epochs VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                        (0, "genesis", initial_weights_json, 0, 0, 0, time.time(), 1),
                    )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
            return mode

    @staticmethod
    def _to_epoch(row: sqlite3.Row) -> EpochRecord:
        return EpochRecord(
            int(row["epoch_id"]), str(row["version_tag"]), str(row["weights_json"]),
            int(row["step_index"]), int(row["total_micro_score"]), int(row["active_count"]),
            float(row["created_ts"]), bool(row["is_active"]),
        )

    @staticmethod
    def _to_receipt(row: sqlite3.Row) -> BatchReceipt:
        return BatchReceipt(
            str(row["batch_key"]), int(row["epoch_id"]), str(row["payload_hash"]),
            int(row["item_count"]), int(row["micro_score_delta"]),
            str(row["status"]), float(row["committed_ts"]),
        )

    def get_active_epoch(self) -> EpochRecord:
        """Fetch currently active epoch checkpoint."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM harp_epochs WHERE is_active = 1 LIMIT 1;").fetchone()
            if row is None:
                raise LedgerError("No active epoch found in harp_epochs")
            return self._to_epoch(row)

    def get_receipt(self, batch_key: str) -> BatchReceipt | None:
        """Fetch receipt by batch_key if present."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM string_rank_receipts WHERE batch_key = ?;", (batch_key,)
            ).fetchone()
            return self._to_receipt(row) if row is not None else None

    def commit_batch(
        self,
        batch_key: str,
        expected_epoch: int,
        payload_hash: str,
        item_count: int,
        micro_score_delta: int,
        new_weights_json: str,
        new_step_index: int,
        new_total_micro_score: int,
        new_active_count: int,
        version_tag: str = "",
    ) -> CommitOutcome:
        """Atomically commit a batch with BEGIN IMMEDIATE, idempotency, and epoch check."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                existing_row = cur.execute(
                    "SELECT * FROM string_rank_receipts WHERE batch_key = ?;", (batch_key,)
                ).fetchone()
                active_row = cur.execute("SELECT * FROM harp_epochs WHERE is_active = 1 LIMIT 1;").fetchone()
                if active_row is None:
                    raise LedgerError("Ledger missing active epoch")
                active = self._to_epoch(active_row)

                if existing_row is not None:
                    existing = self._to_receipt(existing_row)
                    if existing.payload_hash != payload_hash:
                        raise PayloadConflictError(f"Payload mismatch for batch_key {batch_key!r}")
                    if existing.status == "COMMITTED":
                        cur.execute("COMMIT;")
                        return CommitOutcome(replayed=True, epoch=active, receipt=existing)

                if active.epoch_id != expected_epoch:
                    raise EpochConflictError(
                        f"Expected epoch {expected_epoch}, active epoch is {active.epoch_id}"
                    )

                next_ep = active.epoch_id + 1
                now_ts = time.time()
                tag = version_tag or f"epoch-{next_ep}"
                cur.execute("UPDATE harp_epochs SET is_active = 0 WHERE is_active = 1;")
                cur.execute(
                    "INSERT OR REPLACE INTO harp_epochs VALUES (?, ?, ?, ?, ?, ?, ?, 1);",
                    (next_ep, tag, new_weights_json, new_step_index, new_total_micro_score, new_active_count, now_ts),
                )
                cur.execute(
                    "INSERT OR REPLACE INTO string_rank_receipts VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?);",
                    (batch_key, next_ep, payload_hash, item_count, micro_score_delta, now_ts),
                )
                cur.execute("COMMIT;")
                return CommitOutcome(
                    replayed=False,
                    epoch=EpochRecord(next_ep, tag, new_weights_json, new_step_index, new_total_micro_score, new_active_count, now_ts, True),
                    receipt=BatchReceipt(batch_key, next_ep, payload_hash, item_count, micro_score_delta, "COMMITTED", now_ts),
                )
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def withdraw_batch(
        self, batch_key: str, reason: str, updated_total_micro_score: int, updated_active_count: int
    ) -> WithdrawnSetRecord:
        """Record a late batch withdrawal and adjust active epoch totals."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                rec = cur.execute(
                    "SELECT status FROM string_rank_receipts WHERE batch_key = ?;", (batch_key,)
                ).fetchone()
                if rec is None or str(rec["status"]) != "COMMITTED":
                    raise BatchNotFoundError(f"Committed batch {batch_key!r} not found")
                active_ep = int(
                    cur.execute("SELECT epoch_id FROM harp_epochs WHERE is_active = 1 LIMIT 1;").fetchone()["epoch_id"]
                )
                now_ts = time.time()
                cur.execute("UPDATE string_rank_receipts SET status = 'WITHDRAWN' WHERE batch_key = ?;", (batch_key,))
                cur.execute(
                    "INSERT OR REPLACE INTO withdrawn_sets VALUES (?, ?, ?, ?);",
                    (batch_key, active_ep, reason, now_ts),
                )
                cur.execute(
                    "UPDATE harp_epochs SET total_micro_score = ?, active_count = ? WHERE epoch_id = ?;",
                    (updated_total_micro_score, updated_active_count, active_ep),
                )
                cur.execute("COMMIT;")
                return WithdrawnSetRecord(batch_key, active_ep, reason, now_ts)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def update_active_epoch_totals(self, total_micro_score: int, active_count: int) -> None:
        """Reconcile the active epoch checkpoint totals with authoritative reducer state.

        Used after rollback (and may be used after late withdrawal) so the
        restored checkpoint matches the exact post-retraction ranking state.
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                cur.execute(
                    "UPDATE harp_epochs SET total_micro_score = ?, active_count = ? "
                    "WHERE is_active = 1;",
                    (int(total_micro_score), int(active_count)),
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def rollback_to_epoch(self, target_epoch_id: int) -> RollbackOutcome:
        """Atomically roll back ledger state and receipts to target_epoch_id."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                active_row = cur.execute("SELECT * FROM harp_epochs WHERE is_active = 1 LIMIT 1;").fetchone()
                target_row = cur.execute("SELECT * FROM harp_epochs WHERE epoch_id = ?;", (target_epoch_id,)).fetchone()
                if active_row is None or target_row is None:
                    raise LedgerError(f"Target epoch {target_epoch_id} does not exist")
                prev_ep = int(active_row["epoch_id"])
                if target_epoch_id > prev_ep:
                    raise LedgerError(f"Cannot roll forward from {prev_ep} to {target_epoch_id}")

                rolled = tuple(
                    str(r["batch_key"])
                    for r in cur.execute(
                        "SELECT batch_key FROM string_rank_receipts WHERE epoch_id > ? ORDER BY epoch_id ASC, batch_key ASC;",
                        (target_epoch_id,),
                    ).fetchall()
                )
                cur.execute("UPDATE string_rank_receipts SET status = 'ROLLED_BACK' WHERE epoch_id > ?;", (target_epoch_id,))
                cur.execute("DELETE FROM withdrawn_sets WHERE withdrawn_at_epoch > ?;", (target_epoch_id,))
                cur.execute("DELETE FROM harp_epochs WHERE epoch_id > ?;", (target_epoch_id,))
                cur.execute("UPDATE harp_epochs SET is_active = 0;")
                cur.execute("UPDATE harp_epochs SET is_active = 1 WHERE epoch_id = ?;", (target_epoch_id,))
                restored = cur.execute("SELECT * FROM harp_epochs WHERE epoch_id = ?;", (target_epoch_id,)).fetchone()
                cur.execute("COMMIT;")
                return RollbackOutcome(prev_ep, self._to_epoch(restored), rolled)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def list_receipts(self) -> list[BatchReceipt]:
        """Return all batch receipts ordered by epoch and batch_key."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM string_rank_receipts ORDER BY epoch_id ASC, batch_key ASC;"
            ).fetchall()
            return [self._to_receipt(r) for r in rows]

    def list_withdrawn(self) -> list[WithdrawnSetRecord]:
        """Return all withdrawn batch audit records."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM withdrawn_sets ORDER BY withdrawn_at_epoch ASC, batch_key ASC;"
            ).fetchall()
            return [
                WithdrawnSetRecord(
                    str(r["batch_key"]), int(r["withdrawn_at_epoch"]), str(r["reason"]), float(r["withdrawn_ts"])
                )
                for r in rows
            ]

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()
