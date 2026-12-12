import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree

from benchmark import benchmark_api_load as bench


class Stream:
    def __init__(self, *lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def raise_for_status(self):
        pass

    def iter_lines(self, **kwargs):
        return iter(self.lines)


def streamed(*lines):
    session = Mock()
    session.post.return_value = Stream(*lines)
    return bench.stream_completion(session, "local", "stub", "fixture", 24, 1)


def reply(text):
    return json.dumps({"request_id": "id", "choices": [{"delta": {"content": text}}]}, ensure_ascii=False)


def session_response(ok=True, content="answer"):
    session = Mock()
    response = session.post.return_value
    response.ok = ok
    response.status_code = 200 if ok else 500
    response.json.return_value = {"choices": [{"message": {"content": content}}]} if ok else {"detail": "busy"}
    return session


class BenchmarkTests(unittest.TestCase):
    def test_partial_or_empty_stream_cannot_count_as_success(self):
        for lines in ([], ["data: " + reply("partial")], ["data: [DONE]"], ["data: " + reply(" "), "data: [DONE]"]):
            with self.subTest(lines=lines), self.assertRaises(RuntimeError):
                streamed(*lines)

    def test_utf8_stream_counts_text_and_preserves_usage(self):
        result = streamed(
            ": heartbeat", "data:" + reply("Été"), "data: " + reply(" !"),
            'data: {"choices":[{"finish_reason":"stop"}],"usage":{"completion_tokens":2}}', "data:[DONE]",
        )
        self.assertEqual(result["output_preview"], "Été !")
        self.assertEqual(result["output_chars"], 5)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["completion_tokens"], 2)

    def test_failure_after_visible_text_is_not_a_valid_timing(self):
        with self.assertRaisesRegex(RuntimeError, "busy"):
            streamed("data: " + reply("first"), 'data: {"error":"busy"}', "data: [DONE]")

    def test_failed_or_empty_completions_are_excluded_from_the_chart(self):
        for session in (session_response(False), session_response(content="")):
            batch = bench.run_parallel(lambda: session, "local", "stub", 1, 1)
            self.assertFalse(batch["ok"])
            self.assertIsNone(batch["avg_latency_seconds"])
            self.assertIsNone(batch["max_latency_seconds"])
            session.close.assert_called_once()
            row = bench.parallel_row("Failed", batch, batch)
            self.assertIsNone(row["effective_parallelism"])
            with tempfile.TemporaryDirectory() as folder:
                graph = Path(folder) / "plot.svg"
                bench.build_parallel_svg([row], graph)
                self.assertNotIn("Failed", graph.read_text(encoding="utf-8"))

    def test_invalid_baseline_cannot_imply_a_speedup(self):
        batch = bench.run_parallel(session_response, "local", "stub", 2, 1)
        batch["makespan_seconds"] = 1.5
        baseline = {**batch, "concurrent_requests": 1, "makespan_seconds": 1}
        self.assertEqual(bench.parallel_row("OK", batch, baseline)["effective_parallelism"], 1.33)
        baseline["ok"] = False
        self.assertIsNone(bench.parallel_row("KO", batch, baseline)["effective_parallelism"])

    def test_zero_rounding_is_a_valid_measurement(self):
        with tempfile.TemporaryDirectory() as folder:
            graph = Path(folder) / "plot.svg"
            bench.build_parallel_svg([{"label": "Fast", "concurrent_requests": 1, "makespan_seconds": 0.0}], graph)
            ElementTree.parse(graph)
            workload = {"name": "short", "ok": True, "input_chars": 4, "total_seconds": 0.0, "output_chars": 1}
            bench.build_latency_svg([{"label": "Fast", "load": {"ok": True}, "workloads": [workload]}], graph)
            ElementTree.parse(graph)

    def test_incorrect_model_selection_is_not_timed(self):
        session = Mock()
        response = Mock(status_code=200)
        response.json.side_effect = [
            {"load_state": {"status": "loaded"}},
            {"current_model": {"model_key": "other", "quantization_key": "bf16"}},
        ]
        session.request.return_value = response
        result = bench.ensure_loaded(session, "local", "stub", "bf16", 1)
        self.assertFalse(result["ok"])

    def test_audio_probe_requires_a_successful_load(self):
        session = Mock()
        with patch.object(bench, "ensure_loaded", return_value={"ok": False, "error": "offline"}):
            result = bench.build_audio_probe(session, "local")
        session.request.assert_not_called()
        self.assertIn("offline", result["detail"])

    def test_worker_session_failure_releases_its_peers_without_inference(self):
        session = session_response()
        factory = Mock(side_effect=[session, RuntimeError("session unavailable")])
        batch = bench.run_parallel(factory, "local", "stub", 2, 1)
        self.assertFalse(batch["ok"])
        self.assertEqual(len(batch["results"]), 2)
        session.post.assert_not_called()
        session.close.assert_called_once()

    def test_load_deadline_includes_the_initial_request(self):
        session = Mock()
        response = Mock(status_code=202)
        response.json.return_value = {"load_state": {"status": "loading"}}
        session.request.return_value = response
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        with patch.object(bench.time, "sleep", side_effect=advance), patch.object(
            bench.time, "perf_counter", side_effect=lambda: clock[0]
        ):
            result = bench.ensure_loaded(session, "local", "stub", "bf16", 1)
        session.request.assert_called_once()
        self.assertEqual(clock[0], 1)
        self.assertFalse(result["ok"])
        self.assertIn("timed out", result["error"])

    def test_load_error_is_reported_without_starting_the_workload(self):
        session = Mock()
        session.request.side_effect = TimeoutError("offline")
        result = bench.ensure_loaded(session, "local", "stub", "bf16", 1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "offline")
        self.assertIsNone(result["current_model"])

    def test_invalid_load_or_current_payload_is_reported_as_a_failed_load(self):
        for body in (
            [{"load_state": ["unexpected"]}],
            [{"load_state": {"status": []}}],
            [{"load_state": {"status": "loaded"}}, {"current_model": "unknown"}],
        ):
            session = Mock()
            response = Mock(status_code=200)
            response.json.side_effect = body
            session.request.return_value = response
            result = bench.ensure_loaded(session, "local", "stub", "bf16", 1)
            self.assertFalse(result["ok"])
            self.assertIn("invalid", result["error"])

    def test_partial_run_writes_working_report_links_and_counts_failed_requests(self):
        # The driver owns one session. Each worker gets an independent fake.
        session = Mock()
        session.post.return_value = Stream("data: " + reply("valid"), "data: [DONE]")
        clients = [session, session_response(False)] + [session_response() for _ in range(6)]
        requests = Mock(Session=Mock(side_effect=clients), RequestException=OSError)
        loads = [{"ok": True}, {"ok": True}, {"ok": False}, {"ok": False, "error": "fixture"}]
        args = Mock(base_url="https://fixture.invalid/", load_timeout=1, request_timeout=1)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("sys.modules", {"requests": requests}),
            patch.object(bench, "RESULTS_DIR", Path(folder)),
            patch.object(bench, "MODELS", [("e2b", "sfp8", "Fixture & test")]),
            patch.object(bench, "ensure_loaded", side_effect=loads),
            patch.object(bench, "parse_args", return_value=args),
            patch("builtins.print"),
        ):
            bench.main()
            report = json.loads((Path(folder) / "gemma4-api-loadtest-latest.json").read_text(encoding="utf-8"))
            self.assertTrue(all(w["ok"] for w in report["results"][0]["workloads"]))
            batches = report["parallel_results"]
            self.assertEqual([row["successful_requests"] for row in batches], [0, 2, 4])
            self.assertTrue(all(row["effective_parallelism"] is None for row in batches))
            self.assertIsNone(report["audio_probe"]["status_code"])
            markdown = (Path(folder) / "gemma4-api-loadtest-latest.md").read_text(encoding="utf-8")
            self.assertIn("0 / 1", markdown)
            self.assertIn("Skipped", markdown)
            graphs = list(Path(folder).glob("*-latest.svg"))
            self.assertEqual(len(graphs), 3)
            for graph in graphs:
                self.assertIn(f"({graph.name})", markdown)
                ElementTree.parse(graph)
            for client in clients:
                client.close.assert_called_once()
