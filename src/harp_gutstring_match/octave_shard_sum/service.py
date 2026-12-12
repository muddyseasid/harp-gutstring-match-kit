"""Fixed-point 10^12 micro-score associative reducer with Top-K ranking and retraction."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Iterable, Mapping, Sequence

from harp_gutstring_match.tension_pitch_norm.contracts import NormalizedStringFeature

from .contracts import (
    MICRO_SCALE,
    MicroScoreEntry,
    OctaveScoreBucket,
    RankedStringItem,
    RankingSnapshot,
)

_SCALE_DEC = Decimal(MICRO_SCALE)
_ONE_UNIT = Decimal("1")


def to_micro_int(value: Decimal) -> int:
    """Convert a Decimal quantity deterministically into exact 10^12 integer units."""
    with localcontext() as ctx:
        ctx.prec = 34
        scaled = (value * _SCALE_DEC).quantize(_ONE_UNIT, rounding=ROUND_HALF_EVEN)
        return int(scaled)


class OctaveShardReducer:
    """Associative fixed-point reducer supporting shard merges, retraction, and rollback."""

    def __init__(self, top_k: int = 5) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self._top_k = top_k
        self._active_epoch: int = 0
        self._entries_by_batch: dict[str, tuple[MicroScoreEntry, ...]] = {}
        self._batch_epoch: dict[str, int] = {}
        self._entries_by_key: dict[tuple[int, str, int], MicroScoreEntry] = {}
        self._octave_totals: dict[int, int] = {}
        self._octave_counts: dict[int, int] = {}
        self._total_score_micro: int = 0
        self._eviction_journal: dict[int, tuple[MicroScoreEntry, ...]] = {}

    @property
    def active_epoch(self) -> int:
        """Return current active fencing epoch."""
        return self._active_epoch

    @property
    def total_score_micro(self) -> int:
        """Return exact integer micro-score sum across active candidates."""
        return self._total_score_micro

    @property
    def active_count(self) -> int:
        """Return count of active scored candidates."""
        return len(self._entries_by_key)

    def score_feature(
        self,
        batch_key: str,
        epoch_id: int,
        feature: NormalizedStringFeature,
        weights: tuple[Decimal, Decimal, Decimal, Decimal],
    ) -> MicroScoreEntry:
        """Compute exact 10^12 micro-score for one candidate under given weights."""
        w_t, w_d, w_h, w_v = weights
        with localcontext() as ctx:
            ctx.prec = 34
            raw_score = (
                w_t * feature.tension_compliance
                + w_d * feature.decay_compliance
                + w_h * feature.humidity_compliance
                + w_v * feature.varnish_compliance
            )
            score_micro = to_micro_int(raw_score)
            return MicroScoreEntry(
                batch_key=batch_key,
                epoch_id=epoch_id,
                req_seq=feature.req_seq,
                string_sku=feature.string_sku,
                octave_band=feature.octave_band,
                lot_id=feature.lot_id,
                score_micro=score_micro,
                tension_micro=to_micro_int(feature.tension_compliance),
                decay_micro=to_micro_int(feature.decay_compliance),
                humidity_micro=to_micro_int(feature.humidity_compliance),
                varnish_micro=to_micro_int(feature.varnish_compliance),
            )

    def _add_entry(self, entry: MicroScoreEntry) -> None:
        key = entry.canonical_key()
        existing = self._entries_by_key.get(key)
        if existing is not None:
            self._remove_entry(existing)
        self._entries_by_key[key] = entry
        self._total_score_micro += entry.score_micro
        oct_band = entry.octave_band
        self._octave_totals[oct_band] = self._octave_totals.get(oct_band, 0) + entry.score_micro
        self._octave_counts[oct_band] = self._octave_counts.get(oct_band, 0) + 1

    def _remove_entry(self, entry: MicroScoreEntry) -> int:
        key = entry.canonical_key()
        current = self._entries_by_key.get(key)
        if current is None or current.batch_key != entry.batch_key:
            return 0
        del self._entries_by_key[key]
        self._total_score_micro -= current.score_micro
        oct_band = current.octave_band
        new_count = self._octave_counts.get(oct_band, 1) - 1
        if new_count <= 0:
            self._octave_counts.pop(oct_band, None)
            self._octave_totals.pop(oct_band, None)
        else:
            self._octave_counts[oct_band] = new_count
            self._octave_totals[oct_band] = (
                self._octave_totals.get(oct_band, 0) - current.score_micro
            )
        return current.score_micro

    def ingest_scored_batch(
        self,
        batch_key: str,
        epoch_id: int,
        features: Iterable[NormalizedStringFeature],
        weights: tuple[Decimal, Decimal, Decimal, Decimal],
    ) -> tuple[list[MicroScoreEntry], int]:
        """Score and accumulate a micro-batch using exact integer addition."""
        if epoch_id < self._active_epoch:
            raise ValueError(
                f"Stale reducer epoch {epoch_id}; active epoch is {self._active_epoch}"
            )
        self._active_epoch = epoch_id
        ordered = sorted(features, key=lambda f: f.canonical_key())
        entries: list[MicroScoreEntry] = []
        batch_delta = 0
        for feat in ordered:
            entry = self.score_feature(batch_key, epoch_id, feat, weights)
            self._add_entry(entry)
            entries.append(entry)
            batch_delta += entry.score_micro

        self._entries_by_batch[batch_key] = tuple(entries)
        self._batch_epoch[batch_key] = epoch_id
        return entries, batch_delta

    def merge_shard_entries(
        self,
        shard_batches: Mapping[int, Sequence[MicroScoreEntry]],
    ) -> int:
        """Associatively reduce micro-scores across shards in any merge order."""
        total = 0
        for shard_id in sorted(shard_batches.keys()):
            for entry in shard_batches[shard_id]:
                total += entry.score_micro
        return total

    def evict_lots(self, lot_ids: Iterable[str], epoch_id: int) -> tuple[int, int]:
        """Evict every active entry of quarantined lots, exactly and rollback-safe.

        Returns ``(evicted_count, evicted_micro_score)``. Evicted entries are
        journaled under ``epoch_id`` so ``reset_to_epoch`` can restore them
        exactly when the quarantine itself is rolled back.
        """
        if epoch_id < self._active_epoch:
            raise ValueError(
                f"Stale eviction epoch {epoch_id}; active epoch is {self._active_epoch}"
            )
        lots = frozenset(lot_ids)
        if not lots:
            return 0, 0
        targets = sorted(
            (entry for entry in self._entries_by_key.values() if entry.lot_id in lots),
            key=lambda e: e.canonical_key(),
        )
        if not targets:
            return 0, 0

        evicted_micro = 0
        for entry in targets:
            evicted_micro += self._remove_entry(entry)

        keys_by_batch: dict[str, set[tuple[int, str, int]]] = {}
        for entry in targets:
            keys_by_batch.setdefault(entry.batch_key, set()).add(entry.canonical_key())
        for b_key, keys in keys_by_batch.items():
            active_entries = self._entries_by_batch.get(b_key)
            if active_entries is not None:
                self._entries_by_batch[b_key] = tuple(
                    item for item in active_entries if item.canonical_key() not in keys
                )

        journaled = self._eviction_journal.get(epoch_id, ())
        self._eviction_journal[epoch_id] = journaled + tuple(targets)
        return len(targets), evicted_micro

    def _restore_entry(self, entry: MicroScoreEntry) -> None:
        """Re-add a previously evicted entry and re-link it to its origin batch."""
        key = entry.canonical_key()
        self._add_entry(entry)
        active_entries = self._entries_by_batch.get(entry.batch_key)
        if active_entries is not None and all(
            item.canonical_key() != key for item in active_entries
        ):
            self._entries_by_batch[entry.batch_key] = active_entries + (entry,)

    def _scrub_journal_for_batch(self, batch_key: str) -> None:
        """Drop journaled evictions of a retracted batch so they never resurrect."""
        for ep in list(self._eviction_journal.keys()):
            journaled = self._eviction_journal[ep]
            kept = tuple(item for item in journaled if item.batch_key != batch_key)
            if not kept:
                del self._eviction_journal[ep]
            elif len(kept) != len(journaled):
                self._eviction_journal[ep] = kept

    def retract_batch(self, batch_key: str) -> int:
        """Retract a previously committed batch and return exact subtracted micro-score."""
        entries = self._entries_by_batch.pop(batch_key, None)
        self._batch_epoch.pop(batch_key, None)
        self._scrub_journal_for_batch(batch_key)
        if not entries:
            return 0
        retracted_micro = 0
        for entry in entries:
            retracted_micro += self._remove_entry(entry)
        return retracted_micro

    def reset_to_epoch(self, target_epoch: int) -> int:
        """Atomically purge all batches committed after target_epoch.

        Lot evictions journaled after target_epoch are undone first (restoring
        the exact evicted micro-scores) so the reducer returns bit-identically
        to its target-epoch state; only then are newer batches retracted.
        """
        if target_epoch < 0:
            raise ValueError("target_epoch must be >= 0")
        for ep in sorted(e for e in self._eviction_journal if e > target_epoch):
            for entry in self._eviction_journal[ep]:
                self._restore_entry(entry)
            del self._eviction_journal[ep]
        to_remove = [
            b_key for b_key, ep in self._batch_epoch.items() if ep > target_epoch
        ]
        removed_batches = 0
        for b_key in to_remove:
            self.retract_batch(b_key)
            removed_batches += 1
        self._active_epoch = target_epoch
        return removed_batches

    def rank_top_k(self, k: int | None = None) -> tuple[RankedStringItem, ...]:
        """Return deterministic Top-K candidates with canonical tie-breaking."""
        limit = self._top_k if k is None else max(1, k)
        ranked = sorted(
            self._entries_by_key.values(),
            key=lambda e: e.ranking_sort_key(),
        )[:limit]
        return tuple(
            RankedStringItem(
                rank=idx + 1,
                string_sku=item.string_sku,
                octave_band=item.octave_band,
                req_seq=item.req_seq,
                lot_id=item.lot_id,
                score_micro=item.score_micro,
                score_float=round(item.score_micro / MICRO_SCALE, 9),
            )
            for idx, item in enumerate(ranked)
        )

    def snapshot(self, k: int | None = None) -> RankingSnapshot:
        """Build an immutable ranking and octave-bucket reduction snapshot."""
        buckets = tuple(
            OctaveScoreBucket(
                octave_band=oct_band,
                item_count=self._octave_counts[oct_band],
                total_score_micro=self._octave_totals[oct_band],
                mean_score_micro=(
                    self._octave_totals[oct_band] // self._octave_counts[oct_band]
                ),
            )
            for oct_band in sorted(self._octave_counts.keys())
        )
        return RankingSnapshot(
            epoch_id=self._active_epoch,
            active_count=self.active_count,
            total_score_micro=self._total_score_micro,
            top_k=self.rank_top_k(k=k),
            octave_buckets=buckets,
        )
