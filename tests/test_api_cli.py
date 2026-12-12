"""Unit tests for HTTP API dispatcher, ephemeral HTTP server smoke, and CLI commands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import Request, urlopen

from harp_gutstring_match.cli import main as cli_main
from harp_gutstring_match.http_api import HarpApiDispatcher, create_http_server
from harp_gutstring_match.pipeline import HarpMatchPipeline
from harp_gutstring_match.string_parity_audit import (
    build_sample_catalog,
    build_sample_query,
)


def _sample_recommend_body(batch_key: str, start_seq: int = 1, expected_epoch: int | None = None) -> dict:
    q = build_sample_query()
    recs = build_sample_catalog(count=6, start_seq=start_seq)
    body = {
        "batch_key": batch_key,
        "query": {
            "query_id": q.query_id,
            "target_tension_kg": q.target_tension_kg,
            "target_decay_ms": q.target_decay_ms,
            "hall_humidity_pct": q.hall_humidity_pct,
            "preferred_varnish": q.preferred_varnish,
            "cutoff_ts": q.cutoff_ts,
        },
        "records": [r.to_dict() for r in recs],
        "apply_weight_step": True,
        "top_k": 4,
    }
    if expected_epoch is not None:
        body["expected_epoch"] = expected_epoch
    return body


class TestApiAndCli(unittest.TestCase):
    """Verify HTTP routes, rollback/conflict status codes, live smoke, and CLI commands."""

    def test_dispatcher_healthz_routes_and_state(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            api = HarpApiDispatcher(pipeline)
            code, health = api.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = api.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/strings/recommend", paths)
            self.assertIn("/api/v1/strings/rollback", paths)

            code, state = api.dispatch("GET", "/api/v1/strings/state")
            self.assertEqual(code, 200)
            self.assertEqual(state["active_epoch"]["epoch_id"], 0)
        finally:
            pipeline.close()

    def test_dispatcher_recommend_replay_conflict_and_rollback(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            api = HarpApiDispatcher(pipeline)
            body_1 = _sample_recommend_body("api-b1", start_seq=1, expected_epoch=0)
            code, res_1 = api.dispatch("POST", "/api/v1/strings/recommend", body_1)
            self.assertEqual(code, 200)
            self.assertEqual(res_1["epoch_id"], 1)
            self.assertFalse(res_1["replayed"])

            code, replay = api.dispatch("POST", "/api/v1/strings/recommend", body_1)
            self.assertEqual(code, 200)
            self.assertTrue(replay["replayed"])

            body_stale = _sample_recommend_body("api-b2", start_seq=20, expected_epoch=0)
            code, _ = api.dispatch("POST", "/api/v1/strings/recommend", body_stale)
            self.assertEqual(code, 409)

            code, rb = api.dispatch("POST", "/api/v1/strings/rollback", {"target_epoch": 0})
            self.assertEqual(code, 200)
            self.assertEqual(rb["restored_epoch_id"], 0)
            self.assertEqual(rb["total_score_micro"], 0)
        finally:
            pipeline.close()

    def test_dispatcher_parity_and_not_found(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        try:
            api = HarpApiDispatcher(pipeline)
            code, parity = api.dispatch("POST", "/api/v1/strings/parity", {"micro_batch_size": 3})
            self.assertEqual(code, 200)
            self.assertTrue(parity["all_modes_equal"])

            code, missing = api.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(code, 404)
            self.assertIn("error", missing)
        finally:
            pipeline.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        pipeline = HarpMatchPipeline(db_path=":memory:")
        server = create_http_server("127.0.0.1", 0, pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            payload = json.dumps(_sample_recommend_body("http-smoke-1")).encode("utf-8")
            req = Request(
                f"http://127.0.0.1:{port}/api/v1/strings/recommend",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                rec = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rec["epoch_id"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipeline.close()

    def test_cli_demo_command_emits_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "demo")
        self.assertEqual(parsed["batch_2_epoch"], 2)
        self.assertGreater(len(parsed["top_k"]), 0)

    def test_cli_bench_command_emits_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "60", "--batches", "4"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "bench")
        self.assertEqual(parsed["items_processed"], 60)
        self.assertGreater(parsed["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_command_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "fault-replay")
        self.assertTrue(parsed["all_passed"])


if __name__ == "__main__":
    unittest.main()
