"""Pipeline-level tests for brittle-lot eviction, board status, and reconciliation."""

from __future__ import annotations

from decimal import Decimal
import unittest

from harp_gutstring_match.octave_shard_sum import OctaveShardReducer
from harp_gutstring_match.pipeline import HarpMatchPipeline
from harp_gutstring_match.string_pool_slice import AcousticQuery, GutStringRecord
from harp_gutstring_match.tension_pitch_norm import NormalizedStringFeature


def _rec(
    seq: int,
    lot: str,
    gauge: float = 1.35,
    tension: float = 22.0,
    humidity: float = 48.0,
    octave: int = 3,
) -> GutStringRecord:
    return GutStringRecord(
        req_seq=seq,
        string_sku=f"GUT-O{octave}-{lot}-{seq:03d}",
        octave_band=octave,
        gauge_mm=gauge,
        working_tension_kg=tension,
        harmonic_decay_ms=1380.0,
        hall_humidity_pct=humidity,
        varnish_code="light_oil",
        lot_id=lot,
        recorded_ts=1000.0,
        relevance_label=0.7,
    )


def _query() -> AcousticQuery:
    return AcousticQuery("Q-PIPE", 24.5, 1420.0, 48.0, "light_oil", 2000.0, None)


def _feat(req_seq: int, sku: str, lot: str, score: str = "0.9") -> NormalizedStringFeature:
    return NormalizedStringFeature(
        req_seq=req_seq,
        string_sku=sku,
        octave_band=3,
        lot_id=lot,
        tension_z=Decimal("0"),
        decay_z=Decimal("0"),
        tension_compliance=Decimal(score),
        decay_compliance=Decimal(score),
        humidity_compliance=Decimal(score),
        varnish_compliance=Decimal(score),
        relevance_label=Decimal("0.8"),
    )


_WEIGHTS = (
    Decimal("0.420000000000"),
    Decimal("0.280000000000"),
    Decimal("0.180000000000"),
    Decimal("0.120000000000"),
)


class TestReducerLotEviction(unittest.TestCase):
    """Verify exact, rollback-safe eviction of quarantined lots from the reducer."""

    def test_evict_lots_subtracts_exact_micro_and_journals(self) -> None:
        reducer = OctaveShardReducer(top_k=5)
        reducer.ingest_scored_batch(
            "b1", 1, [_feat(i, f"GUT-O3-A-{i}", "LOT-A") for i in range(1, 4)], _WEIGHTS
        )
        reducer.ingest_scored_batch(
            "b2", 2, [_feat(10 + i, f"GUT-O3-B-{i}", "LOT-B") for i in range(2)], _WEIGHTS
        )
        total_before = reducer.total_score_micro
        lot_a_micro = sum(
            e.score_micro for e in reducer._entries_by_batch["b1"]
        )

        count, micro = reducer.evict_lots(["LOT-A"], 3)
        self.assertEqual(count, 3)
        self.assertEqual(micro, lot_a_micro)
        self.assertEqual(reducer.total_score_micro, total_before - lot_a_micro)
        self.assertEqual(reducer.active_count, 2)
        self.assertTrue(all(item.lot_id == "LOT-B" for item in reducer.rank_top_k(5)))

    def test_eviction_undo_on_rollback_restores_exact_state(self) -> None:
        reducer = OctaveShardReducer(top_k=5)
        reducer.ingest_scored_batch(
            "b1", 1, [_feat(i, f"GUT-O3-A-{i}", "LOT-A") for i in range(1, 4)], _WEIGHTS
        )
        total_ep1 = reducer.total_score_micro
        reducer.ingest_scored_batch(
            "b2", 2, [_feat(10 + i, f"GUT-O3-B-{i}", "LOT-B") for i in range(2)], _WEIGHTS
        )
        reducer.evict_lots(["LOT-A"], 3)
        self.assertEqual(reducer.active_count, 2)

        reducer.reset_to_epoch(1)
        self.assertEqual(reducer.total_score_micro, total_ep1)
        self.assertEqual(reducer.active_count, 3)
        self.assertEqual(
            [item.string_sku for item in reducer.rank_top_k(3)],
            ["GUT-O3-A-1", "GUT-O3-A-2", "GUT-O3-A-3"],
        )

    def test_retracted_batch_evictions_never_resurrect(self) -> None:
        reducer = OctaveShardReducer(top_k=5)
        reducer.ingest_scored_batch("b1", 1, [_feat(1, "GUT-O3-A-1", "LOT-A")], _WEIGHTS)
        reducer.ingest_scored_batch("b2", 2, [_feat(2, "GUT-O3-B-2", "LOT-B")], _WEIGHTS)
        reducer.evict_lots(["LOT-A"], 3)
        reducer.retract_batch("b1")

        reducer.reset_to_epoch(1)
        self.assertEqual(reducer.total_score_micro, 0)
        self.assertEqual(reducer.active_count, 0)

    def test_recommit_after_eviction_then_rollback_stays_exact(self) -> None:
        reducer = OctaveShardReducer(top_k=5)
        reducer.ingest_scored_batch("b1", 1, [_feat(1, "GUT-O3-A-1", "LOT-A")], _WEIGHTS)
        total_ep1 = reducer.total_score_micro
        reducer.evict_lots(["LOT-A"], 2)
        reducer.ingest_scored_batch("b3", 3, [_feat(1, "GUT-O3-A-1", "LOT-A2")], _WEIGHTS)

        reducer.reset_to_epoch(1)
        self.assertEqual(reducer.total_score_micro, total_ep1)
        self.assertEqual(reducer.active_count, 1)
        self.assertEqual(reducer.rank_top_k(1)[0].lot_id, "LOT-A")

    def test_evict_lots_rejects_stale_epoch(self) -> None:
        reducer = OctaveShardReducer(top_k=5)
        reducer.ingest_scored_batch("b1", 2, [_feat(1, "GUT-O3-A-1", "LOT-A")], _WEIGHTS)
        with self.assertRaises(ValueError):
            reducer.evict_lots(["LOT-A"], 1)


class TestPipelineQuarantineBoard(unittest.TestCase):
    """Verify high-risk strings exit the board and weights, with status reporting."""

    def test_quarantined_lot_evicted_from_board_and_weight_update(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            query = _query()
            healthy = [_rec(i, "LOT-X", gauge=0.9, tension=20.0, humidity=45.0) for i in range(1, 6)]
            res_1 = pipeline.recommend_batch("ep1", healthy, query, expected_epoch=0)
            self.assertEqual(res_1["board_status"], "complete")
            self.assertEqual(len(res_1["ranking"]["top_k"]), 5)

            brittle = [
                _rec(10 + i, "LOT-X", gauge=0.55, tension=34.0, humidity=88.0)
                for i in range(3)
            ]
            res_2 = pipeline.recommend_batch("ep2", brittle, query, expected_epoch=1)
            self.assertIn("LOT-X", res_2["risk_decision"]["newly_quarantined_lots"])
            self.assertEqual(res_2["quarantine_eviction"]["evicted_count"], 5)
            self.assertEqual(res_2["ranking"]["top_k"], [])
            self.assertEqual(res_2["board_status"], "suspended")
            # High-risk strings never entered the gradient accumulator.
            self.assertEqual(res_2["weight_step"]["sample_count"], 0)

            state = pipeline.snapshot_state()
            self.assertEqual(state["ranking"]["top_k"], [])
            self.assertEqual(state["board_status"], "suspended")
        finally:
            pipeline.close()

    def test_never_suspend_while_qualified_strings_remain(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            query = _query()
            good = [_rec(i, "LOT-GOOD", gauge=1.4, tension=22.0) for i in range(1, 7)]
            pipeline.recommend_batch("g1", good, query, expected_epoch=0)
            bad = [_rec(10 + i, "LOT-BAD", gauge=0.52, tension=34.0, humidity=90.0) for i in range(3)]
            res = pipeline.recommend_batch("g2", bad, query, expected_epoch=1)
            self.assertEqual(res["risk_decision"]["accepted_records_count"], 0)
            self.assertEqual(res["board_status"], "complete")
            self.assertEqual(len(res["ranking"]["top_k"]), 5)
            self.assertTrue(
                all(item["lot_id"] == "LOT-GOOD" for item in res["ranking"]["top_k"])
            )
        finally:
            pipeline.close()

    def test_board_status_truncated_then_complete(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            query = _query()
            res_1 = pipeline.recommend_batch(
                "t1", [_rec(i, "LOT-A", gauge=1.4) for i in range(1, 4)], query, expected_epoch=0
            )
            self.assertEqual(res_1["board_status"], "truncated")
            self.assertEqual(len(res_1["ranking"]["top_k"]), 3)

            res_2 = pipeline.recommend_batch(
                "t2", [_rec(10 + i, "LOT-B", gauge=1.4, tension=23.0) for i in range(3)],
                query, expected_epoch=1,
            )
            self.assertEqual(res_2["board_status"], "complete")
            self.assertEqual(len(res_2["ranking"]["top_k"]), 5)
        finally:
            pipeline.close()

    def test_partial_quarantine_keeps_qualified_strings_on_board(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            query = _query()
            mixed = [
                *[_rec(i, "LOT-OK", gauge=1.4, tension=22.0) for i in range(1, 4)],
                *[_rec(10 + i, "LOT-BRITTLE", gauge=0.55, tension=34.0, humidity=85.0) for i in range(2)],
            ]
            res = pipeline.recommend_batch("m1", mixed, query, expected_epoch=0)
            self.assertEqual(res["board_status"], "truncated")
            self.assertEqual(len(res["ranking"]["top_k"]), 3)
            self.assertTrue(
                all(item["lot_id"] == "LOT-OK" for item in res["ranking"]["top_k"])
            )
            self.assertEqual(res["weight_step"]["sample_count"], 3)
        finally:
            pipeline.close()

    def test_rollback_after_eviction_reconciles_board_weights_receipts(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            query = _query()
            res_1 = pipeline.recommend_batch(
                "e1", [_rec(i, "LOT-X", gauge=0.9, tension=20.0, humidity=45.0) for i in range(1, 6)],
                query, expected_epoch=0,
            )
            ep1_total = res_1["ranking"]["total_score_micro"]
            ep1_weights = res_1["weights"]

            brittle = [
                _rec(10 + i, "LOT-X", gauge=0.55, tension=34.0, humidity=88.0)
                for i in range(3)
            ]
            pipeline.recommend_batch("e2", brittle, query, expected_epoch=1)

            out = pipeline.rollback_version(1)
            self.assertEqual(out["released_quarantined_lots"], ["LOT-X"])
            self.assertEqual(out["board_status"], "complete")

            state = pipeline.snapshot_state()
            self.assertEqual(state["ranking"]["total_score_micro"], ep1_total)
            self.assertEqual(
                state["active_epoch"]["total_micro_score"],
                state["ranking"]["total_score_micro"],
            )
            self.assertEqual(
                state["active_epoch"]["active_count"], state["ranking"]["active_count"]
            )
            self.assertEqual(state["weights"], ep1_weights)
            self.assertEqual(len(state["ranking"]["top_k"]), 5)
        finally:
            pipeline.close()

    def test_withdraw_then_rollback_to_same_epoch_reconciles_totals(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            query = _query()
            pipeline.recommend_batch(
                "w1", [_rec(i, "LOT-A", gauge=1.4, tension=21.0) for i in range(1, 6)],
                query, expected_epoch=0,
            )
            pipeline.recommend_batch(
                "w2", [_rec(10 + i, "LOT-B", gauge=1.4, tension=23.0) for i in range(3)],
                query, expected_epoch=1,
            )
            pipeline.recommend_batch(
                "w3", [_rec(20 + i, "LOT-C", gauge=1.4, tension=24.0) for i in range(2)],
                query, expected_epoch=2,
            )
            pipeline.withdraw_batch("w2", "late_retraction")
            pipeline.rollback_version(2)

            state = pipeline.snapshot_state()
            self.assertEqual(
                state["active_epoch"]["total_micro_score"],
                state["ranking"]["total_score_micro"],
            )
            self.assertEqual(
                state["active_epoch"]["active_count"], state["ranking"]["active_count"]
            )
            self.assertEqual(state["ranking"]["active_count"], 5)
            receipts = {r.batch_key: r.status for r in pipeline._ledger.list_receipts()}
            self.assertEqual(receipts["w2"], "WITHDRAWN")
            self.assertEqual(receipts["w3"], "ROLLED_BACK")
        finally:
            pipeline.close()

    def test_shuffled_same_batch_yields_identical_quarantine_and_board(self) -> None:
        query = _query()
        records = [
            *[_rec(i, "LOT-A", gauge=1.4, tension=20.0, humidity=46.0) for i in range(1, 3)],
            *[_rec(10 + i, "LOT-B", gauge=1.4, tension=20.4, humidity=47.0) for i in range(2)],
            *[_rec(20 + i, "LOT-C", gauge=1.4, tension=20.8, humidity=48.0) for i in range(2)],
            *[_rec(30 + i, "LOT-HUMID", gauge=1.1, tension=30.0, humidity=88.0) for i in range(2)],
        ]
        shuffled = [records[i] for i in (5, 2, 7, 0, 3, 6, 1, 4)]

        outcomes = []
        for seq in (records, shuffled, list(reversed(records))):
            pipeline = HarpMatchPipeline(db_path=":memory:")
            try:
                res = pipeline.recommend_batch("b1", seq, query, expected_epoch=0)
                outcomes.append(
                    (
                        res["risk_decision"]["newly_quarantined_lots"],
                        res["ranking"]["total_score_micro"],
                        tuple(item["string_sku"] for item in res["ranking"]["top_k"]),
                        res["board_status"],
                    )
                )
            finally:
                pipeline.close()
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[0], outcomes[2])


if __name__ == "__main__":
    unittest.main()
