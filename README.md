> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Harp Gut-String Tension & Octave Matching Engine

`harp_gutstring_match` is a pure Python 3.11 search and recommendation ranking system for matching concert-harp gut strings by working tension, octave register, harmonic decay, hall humidity, and varnish finish. It guarantees exact batch-invariant and permutation-invariant Top-K recommendations, fixed-point integer micro-score accumulation, listwise ranking weight updates, brittle-lot snap-risk gating, and transactional SQLite WAL checkpointing with zero third-party dependencies.

## Quick Start (Local Python 3.11)

Run the full unit test suite (standard library `unittest` or `pytest`):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

Run the built-in CLI workflows directly with Python 3.11:

```bash
PYTHONPATH=src python3 -m harp_gutstring_match demo
PYTHONPATH=src python3 -m harp_gutstring_match bench --items 600 --batches 12
PYTHONPATH=src python3 -m harp_gutstring_match fault-replay
PYTHONPATH=src python3 -m harp_gutstring_match serve --host 127.0.0.1 --port 8000
```

## Domain Architecture & Modules

The codebase is partitioned into seven isolated subpackages under `src/harp_gutstring_match/`:

- `string_pool_slice`: Candidate intake, causal timestamp cutoff, padding/discontinued mask stripping, non-finite sentinel rejection, and deterministic `(octave_band, string_sku, req_seq)` shard routing.
- `tension_pitch_norm`: Median-centered offset-invariant standardization for working tension and harmonic decay, with zero-variance and empty-octave safe guards.
- `octave_shard_sum`: Fixed-point integer (`10^12` micro-score units) associative score reduction, canonical tie-breaking Top-K recommendation ranking, exact late-set retraction, and rollback-safe brittle-lot eviction.
- `timbre_rank_step`: Listwise normalized ranking-weight micro-batch gradient accumulator with norm clipping, step-decay schedule, epoch fencing, and rollback staged-buffer purge.
- `snap_risk_gate`: High-humidity break-risk drift monitor, overflow/underflow-safe shard risk weighting, brittle-lot quarantine, and acoustic-policy epoch fencing. Newly quarantined lots are evicted from the active board in the same commit; every response reports the board as `complete`, `truncated`, or `suspended` (suspension only when no qualified strings remain).
- `harp_ckpt_ledger`: SQLite WAL persistence ledger (`harp_epochs`, `string_rank_receipts`, `withdrawn_sets`) with `BEGIN IMMEDIATE` optimistic epoch locks, idempotent replay/conflict detection, late withdrawal, and version rollback.
- `string_parity_audit`: Six-mode parity auditor (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), rollback/withdrawal fault-replay harness, and `tracemalloc` benchmark runner.

## HTTP API & Configuration

Default runtime parameters live in `config/defaults.json` and can be overridden via CLI flags or environment variables (`HARP_DB_PATH`).

Exposed HTTP endpoints:

- `GET /healthz`: Service health and active epoch status.
- `GET /routes`: List of available API routes.
- `POST /api/v1/strings/recommend`: Score and rank a batch of gut-string candidates, optionally applying a ranking-weight update step.
- `GET /api/v1/strings/state`: Inspect active epoch, ranking weights, Top-K snapshot, quarantined lots, and receipt totals.
- `POST /api/v1/strings/rollback`: Atomically roll back to a target epoch and fence downstream modules.
- `POST /api/v1/strings/parity`: Execute six-mode ranking parity verification.

See `docs/DESIGN.md` and `docs/SPEC.md` for architecture contracts and Phase-2 extension hooks (multi-instrument soundboard impedance curves, cross-workshop replica shipping, and seasonal humidity curves).

## Optional Container Deployment

To run the HTTP service in an isolated Python 3.11 container exposed on host port `18588`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18588/healthz
docker compose down
```
