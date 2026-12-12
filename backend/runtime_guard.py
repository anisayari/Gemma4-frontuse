"""Lifecycle helpers shared by the Windows lab and the WSL benchmark.

The WSL supervisor owns one process group. Its stdin is a pipe held open by
the Windows parent, so even a parent crash signals shutdown without PID scans.
"""
from __future__ import annotations

import os
import select
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def require_free_port(host: str, port: int) -> None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port))
    except OSError as exc:
        raise RuntimeError(
            f"Cannot bind {host}:{port}. Check for an existing server and close "
            "it yourself before retrying. No other process was stopped."
        ) from exc


def quote_wsl_path(path: str) -> str:
    path = path.strip()
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def read_text_tail(path: Path, *, max_chars: int = 2400) -> str:
    """Bound memory use even if the server has produced gigabytes of logs."""
    if max_chars <= 0:
        return ""
    try:
        with path.open("rb") as stream:
            end = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, end - 4 * max_chars))
            return stream.read(4 * max_chars).decode("utf-8", errors="replace")[-max_chars:].strip()
    except OSError:
        return ""


def stop_wsl_child(process: subprocess.Popen[str]) -> None:
    """Close our supervisor's pipe and wait before stopping the Windows handle."""
    if process.stdin is not None:
        process.stdin.close()
    if process.poll() is not None:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def supervise(command: list[str], port: int) -> int:
    if os.name != "posix" or not command:
        raise RuntimeError("Run this supervisor inside WSL with a child command.")
    if port:
        require_free_port("127.0.0.1", port)
    child = subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL)
    try:
        while child.poll() is None:
            readable, _, _ = select.select([sys.stdin], [], [], 0.25)
            if readable:  # Parent closed the pipe or requested shutdown.
                break
    finally:
        # Only the group created above can be signaled. Include workers that
        # outlive a failed server launch or an early benchmark exit.
        try:
            os.killpg(child.pid, signal.SIGTERM)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                child.poll()
                os.killpg(child.pid, 0)
                time.sleep(0.1)
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=3)
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(supervise(sys.argv[2:], int(sys.argv[1])))
