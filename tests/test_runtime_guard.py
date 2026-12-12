import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from benchmark.benchmark_nvfp4_vllm_guarded import query_gpu_snapshot
from backend import runtime_guard
from backend.runtime_guard import quote_wsl_path, read_text_tail, require_free_port, stop_wsl_child


class RuntimeGuardTests(unittest.TestCase):
    def test_conflict_reports_the_port_without_launching_a_command(self):
        with patch("socket.socket") as socket, patch("subprocess.Popen") as popen:
            probe = socket.return_value.__enter__.return_value
            probe.bind.side_effect = OSError("address in use")
            with self.assertRaisesRegex(RuntimeError, "127.0.0.1:8011"):
                require_free_port("127.0.0.1", 8011)
            popen.assert_not_called()
            socket.return_value.__exit__.assert_called_once()

    def test_shutdown_closes_only_the_tracked_pipe_on_normal_exit(self):
        child = Mock()
        child.poll.return_value = None
        stop_wsl_child(child)
        child.stdin.close.assert_called_once()
        child.wait.assert_called_once()
        child.terminate.assert_not_called()
        child.kill.assert_not_called()

    def test_unresponsive_supervisor_escalates_only_on_its_own_handle(self):
        child = Mock()
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("wsl", 20), 0]
        stop_wsl_child(child)
        child.terminate.assert_called_once()
        child.kill.assert_not_called()

    def test_wsl_activation_quotes_spaces_and_shell_characters(self):
        value = "/opt/lab's files/$version/bin/activate"
        self.assertEqual(shlex.split(quote_wsl_path(value)), [value])
        self.assertEqual(quote_wsl_path("~/my lab/bin/activate"), '"$HOME"/\'my lab/bin/activate\'')

    def test_gpu_poll_errors_do_not_abort_the_watchdog(self):
        for error in [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 1)]:
            with patch("subprocess.run", side_effect=error):
                self.assertEqual(query_gpu_snapshot()["status"], "error")
        with patch("subprocess.run", return_value=Mock(returncode=0, stdout="GPU, 20, 200, N/A")):
            self.assertEqual(query_gpu_snapshot()["status"], "error")

    def test_log_tail_preserves_multibyte_text_and_handles_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime.log"
            self.assertEqual(read_text_tail(path), "")
            path.write_text("x" * 100000 + "prêt ✓", encoding="utf-8")
            self.assertEqual(read_text_tail(path, max_chars=6), "prêt ✓")
            self.assertEqual(read_text_tail(path, max_chars=0), "")

    @unittest.skipUnless(os.name == "posix", "WSL side")
    def test_supervisor_reports_child_status(self):
        # Keep the pipe open until the child exits, as the Windows parent does.
        with subprocess.Popen(
            [sys.executable, runtime_guard.__file__, "0", sys.executable, "-c", "raise SystemExit(7)"],
            stdin=subprocess.PIPE,
        ) as process:
            self.assertEqual(process.wait(timeout=5), 7)

    @unittest.skipUnless(os.name == "posix", "WSL side")
    def test_supervisor_stops_its_child_on_pipe_close(self):
        code = (
            "import signal, sys, time; "
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
            "print('ready', flush=True); time.sleep(20)"
        )
        with subprocess.Popen(
            [sys.executable, runtime_guard.__file__, "0", sys.executable, "-c", code],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        ) as process:
            self.assertEqual(process.stdout.readline().strip(), "ready")
            stop_wsl_child(process)
            self.assertEqual(process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
