# Functional and Verification Specification

## Input Data Contract

Each gut-string candidate record (`GutStringRecord`) provides:

- `req_seq`: Non-negative canonical request sequence integer.
- `string_sku`: Unique catalog identifier (e.g., `GUT-O3-A4-0101`).
- `octave_band`: Integer octave register (`1` through `7`).
- `gauge_mm`: String diameter in millimeters (finite positive number).
- `working_tension_kg`: Target or measured string tension in kilograms (finite number; may contain sensor offset).
- `harmonic_decay_ms`: Acoustic sustain decay measure in milliseconds (finite number).
- `hall_humidity_pct`: Concert hall relative humidity percentage (`10.0` to `98.0`).
- `varnish_code`: Surface finish (`raw`, `light_oil`, `double_lacquer`).
- `lot_id`: Gut manufacturing batch identifier.
- `recorded_ts`: Bench test or inventory timestamp used for causal cutoff filtering.
- `relevance_label`: Pairing feedback target in `[0.0, 1.0]`.
- `active_flag` and `is_padding`: Boolean mask fields excluding discontinued or padded slots from computation.

## Behavioral Guarantees

1. **Causal Inventory Cutoff**: Any candidate with `recorded_ts > query.cutoff_ts` is excluded prior to normalization and scoring.
2. **Mask and Sentinel Isolation**: Records with `is_padding=True`, `active_flag=False`, or non-finite numeric fields (`NaN`, `inf`, `-inf`) never enter denominators, sums, Top-K rankings, or gradient accumulators.
3. **Zero-Variance and Empty-Octave Safety**: Octaves with zero samples or identical measurements yield finite zero-deviation outputs without division-by-zero failures.
4. **Six-Mode Ranking Parity**: Running `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes on the same dataset produces identical integer micro-score totals, identical Top-K SKU ordering (with canonical tie-breaking on `(octave_band, string_sku, req_seq)`), and identical post-step ranking weights.
5. **Brittle-Lot Quarantine**: Manufacturing lots whose humidity-adjusted tension stress exceeds policy bounds or outlier z-thresholds are quarantined and excluded from active recommendations. Newly quarantined lots are also evicted from the accumulated Top-K board and excluded from ranking-weight updates in the same commit; evictions are journaled per epoch and undone exactly if the quarantine is rolled back.
6. **Board Status Tri-State**: Every recommend/state response classifies the published board as `complete` (qualified strings fill the configured Top-K), `truncated` (fewer qualified strings than a full board; the partial board is still published), or `suspended` (no qualified strings remain at all). The board is never suspended while at least one qualified string remains.
7. **Transactional Persistence**:
   - SQLite operates in WAL mode (`PRAGMA journal_mode=WAL`) with `BEGIN IMMEDIATE` write locks.
   - Replaying the same `(batch_key, payload_hash)` returns an idempotent receipt without re-accumulating scores or gradients.
   - Reusing an existing `batch_key` with a different `payload_hash` raises a payload conflict error.
   - Submitting a stale `expected_epoch` raises an epoch conflict error.
   - Late batch withdrawal cleanly removes the exact integer score contribution of that batch.
   - Version rollback restores weights, epoch counter, and clears downstream staged buffers and drift state.
   - Rollback reconciliation: after rollback, the restored epoch checkpoint totals are reconciled with the authoritative reducer state (post-retraction and post-eviction-undo), so weights, rankings, and receipts agree.

## HTTP API Specification

- `GET /healthz`: Liveness and active epoch summary.
- `GET /routes`: Machine-readable catalog of registered HTTP endpoints.
- `POST /api/v1/strings/recommend`: Ingest a candidate batch, score and rank Top-K gut strings, optionally step ranking weights, and commit a ledger receipt.
- `GET /api/v1/strings/state`: Inspect active epoch, ranking weights, current Top-K snapshot, quarantined lots, and committed receipt counts.
- `POST /api/v1/strings/rollback`: Roll back to a target epoch and fence all downstream modules.
- `POST /api/v1/strings/parity`: Execute the six-mode parity audit on supplied or default concert-harp candidates.

## CLI Specification

- `python3 -m harp_gutstring_match demo`: Run an end-to-end concert-harp pairing recommendation demonstration and emit JSON.
- `python3 -m harp_gutstring_match bench --items 600 --batches 12`: Run a `tracemalloc`-instrumented benchmark reporting throughput, P95 latency (ms), and peak memory (KiB).
- `python3 -m harp_gutstring_match fault-replay`: Run the six-mode parity, idempotency, withdrawal, rollback fencing, and quarantine verification suite.
- `python3 -m harp_gutstring_match serve --host 0.0.0.0 --port 8000`: Start the standard-library threaded HTTP server.

## Phase-2 Scope Boundaries

- Multi-tenant authentication and role-based workshop access control are deferred to Phase-2.
- Distributed multi-writer consensus across remote SQLite instances is out of scope for Phase-1; single-node WAL concurrency is enforced via `BEGIN IMMEDIATE`.
