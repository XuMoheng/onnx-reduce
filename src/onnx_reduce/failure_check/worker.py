"""Persistent JSON-lines worker runner to amortize heavy backend startup costs.

Protocol (one JSON object per line):
- Request  (stdin):  {"model": "/abs/path/to/model.onnx"}\n
- Response (stdout): {"returncode": 1, "stdout": "...", "stderr": "..."}\n

Each worker runs in its own POSIX process group. Timeouts, cancellations,
crashes, or malformed responses kill the worker's process group and respawn
a fresh worker for the next check.
"""

from __future__ import annotations

import json
import os
import selectors
import shlex
import subprocess
import threading
import time

from onnx_reduce.failure_check.contract import (
    FailureCheckConfig,
    FailureCheckResult,
    classify_return_code,
)
from onnx_reduce.failure_check.runner import (
    FailureCheckError,
    FailureCheckObservation,
    _kill_process_group,
)


def _truncate_text(text: str, limit: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return text, False
    return encoded[:limit].decode("utf-8", errors="ignore"), True


class _WorkerProcess:
    def __init__(self, command: tuple[str, ...], display_command: str, log_limit: int):
        self.command = command
        self.display_command = display_command
        self.log_limit = log_limit
        self.process: subprocess.Popen[bytes] | None = None
        self._stdout_buf = bytearray()

    def ensure_started(self) -> subprocess.Popen[bytes]:
        if self.process is not None and self.process.poll() is None:
            return self.process
        self.kill()
        self._stdout_buf.clear()
        try:
            self.process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise FailureCheckError(
                f"cannot execute interestingness worker {self.display_command!r}: {exc}"
            ) from exc
        return self.process

    def kill(self) -> int | None:
        process = self.process
        self.process = None
        self._stdout_buf.clear()
        if process is None:
            return None
        _kill_process_group(process)
        returncode = process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        return returncode

    def close(self) -> None:
        process = self.process
        if process is not None and process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        self.kill()


class PersistentWorkerRunner:
    """Reuse long-lived backend worker processes across candidate checks."""

    def __init__(self, failure_check_config: FailureCheckConfig, *, log_limit: int = 1024 * 1024):
        if log_limit <= 0:
            raise ValueError("log_limit must be positive")
        self.failure_check_config = failure_check_config
        self.log_limit = log_limit
        self._lock = threading.Lock()
        self._idle: list[_WorkerProcess] = []
        self._all: list[_WorkerProcess] = []
        self._closed = False

    @property
    def display_command(self) -> str:
        return shlex.join(self.failure_check_config.command)

    def __enter__(self) -> PersistentWorkerRunner:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            workers = list(self._all)
            self._all.clear()
            self._idle.clear()
        for worker in workers:
            worker.close()

    def _checkout(self) -> _WorkerProcess:
        with self._lock:
            if self._idle:
                return self._idle.pop()
            worker = _WorkerProcess(
                self.failure_check_config.command, self.display_command, self.log_limit
            )
            if not self._closed:
                self._all.append(worker)
            return worker

    def _checkin(self, worker: _WorkerProcess) -> None:
        with self._lock:
            if self._closed:
                should_close = True
            else:
                self._idle.append(worker)
                should_close = False
        if should_close:
            worker.close()

    def run(self, model_path: str | os.PathLike[str]) -> FailureCheckResult:
        return self.observe(model_path).outcome

    def observe(
        self,
        model_path: str | os.PathLike[str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> FailureCheckObservation:
        if cancel_event is not None and cancel_event.is_set():
            return FailureCheckObservation(
                outcome=FailureCheckResult.INCONCLUSIVE,
                returncode=None,
                timed_out=False,
                duration_seconds=0.0,
            )
        worker = self._checkout()
        try:
            return self._observe_with_worker(worker, model_path, cancel_event=cancel_event)
        finally:
            self._checkin(worker)

    def _observe_with_worker(
        self,
        worker: _WorkerProcess,
        model_path: str | os.PathLike[str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> FailureCheckObservation:
        started = time.monotonic()
        process = worker.ensure_started()
        request = (json.dumps({"model": os.fspath(model_path)}) + "\n").encode("utf-8")
        try:
            assert process.stdin is not None
            process.stdin.write(request)
            process.stdin.flush()
        except OSError:
            # Worker died between checks; restart once and resend.
            process = worker.ensure_started()
            try:
                assert process.stdin is not None
                process.stdin.write(request)
                process.stdin.flush()
            except OSError as exc:
                worker.kill()
                return FailureCheckObservation(
                    outcome=FailureCheckResult.INCONCLUSIVE,
                    returncode=None,
                    timed_out=False,
                    duration_seconds=time.monotonic() - started,
                    stderr=f"worker stdin write failed: {exc}",
                )

        assert process.stdout is not None and process.stderr is not None
        stderr_buf = bytearray()
        stderr_truncated = False
        stdout_truncated = False
        # Allow a generous bound on the raw JSON response line to fit stdout+stderr payloads.
        max_line_bytes = self.log_limit * 2 + 65536
        deadline = started + self.failure_check_config.timeout_seconds
        poll_interval = 0.02 if cancel_event is not None else 0.05
        line: bytes | None = None
        timed_out = False
        cancelled = False
        eof = False

        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ, 0)
            selector.register(process.stderr, selectors.EVENT_READ, 1)

            while True:
                newline = worker._stdout_buf.find(b"\n")
                if newline != -1:
                    line = bytes(worker._stdout_buf[:newline])
                    del worker._stdout_buf[: newline + 1]
                    break
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                events = selector.select(min(remaining, poll_interval))
                if not events:
                    if process.poll() is not None and not selector.get_map():
                        eof = True
                        break
                    continue
                for key, _ in events:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        if key.data == 0:
                            eof = True
                        continue
                    if key.data == 0:
                        if len(worker._stdout_buf) < max_line_bytes:
                            allowed = max_line_bytes - len(worker._stdout_buf)
                            worker._stdout_buf.extend(chunk[:allowed])
                            if len(chunk) > allowed:
                                stdout_truncated = True
                        else:
                            stdout_truncated = True
                    else:
                        rem = self.log_limit - len(stderr_buf)
                        stderr_buf.extend(chunk[:rem])
                        stderr_truncated |= len(chunk) > rem
                if eof and b"\n" not in worker._stdout_buf:
                    break

        if cancelled:
            worker.kill()
            return FailureCheckObservation(
                outcome=FailureCheckResult.INCONCLUSIVE,
                returncode=None,
                timed_out=False,
                duration_seconds=time.monotonic() - started,
                stderr=stderr_buf.decode("utf-8", errors="replace"),
                output_truncated=stderr_truncated,
            )

        if timed_out:
            returncode = worker.kill()
            outcome = (
                FailureCheckResult.INTERESTING
                if self.failure_check_config.timeout_is_interesting
                else FailureCheckResult.INCONCLUSIVE
            )
            return FailureCheckObservation(
                outcome=outcome,
                returncode=returncode,
                timed_out=True,
                duration_seconds=time.monotonic() - started,
                stderr=stderr_buf.decode("utf-8", errors="replace"),
                output_truncated=stderr_truncated,
            )

        if line is None:
            # Worker exited or crashed before sending a JSON response.
            raw_stdout = bytes(worker._stdout_buf[: self.log_limit])
            stdout_truncated |= len(worker._stdout_buf) > self.log_limit
            returncode = worker.kill()
            if returncode is None:
                outcome = FailureCheckResult.INCONCLUSIVE
            elif returncode == 0:
                # Worker exited cleanly without answering the request: treat as protocol failure.
                outcome = FailureCheckResult.INCONCLUSIVE
            else:
                outcome = classify_return_code(returncode, self.failure_check_config)
            return FailureCheckObservation(
                outcome=outcome,
                returncode=returncode,
                timed_out=False,
                duration_seconds=time.monotonic() - started,
                stdout=raw_stdout.decode("utf-8", errors="replace"),
                stderr=stderr_buf.decode("utf-8", errors="replace"),
                output_truncated=stdout_truncated or stderr_truncated,
            )

        if stdout_truncated:
            worker.kill()
            return FailureCheckObservation(
                outcome=FailureCheckResult.INCONCLUSIVE,
                returncode=None,
                timed_out=False,
                duration_seconds=time.monotonic() - started,
                stderr="worker response line exceeded size limit",
                output_truncated=True,
            )

        try:
            payload = json.loads(line.decode("utf-8", errors="replace"))
            if not isinstance(payload, dict) or type(payload.get("returncode")) is not int:
                raise ValueError("missing integer returncode")
            returncode = payload["returncode"]
            raw_out = payload.get("stdout", "")
            raw_err = payload.get("stderr", "")
            if not isinstance(raw_out, str) or not isinstance(raw_err, str):
                raise ValueError("stdout/stderr must be strings")
        except (ValueError, TypeError) as exc:
            worker.kill()
            return FailureCheckObservation(
                outcome=FailureCheckResult.INCONCLUSIVE,
                returncode=None,
                timed_out=False,
                duration_seconds=time.monotonic() - started,
                stderr=f"invalid worker response: {exc}",
                output_truncated=stderr_truncated,
            )

        stdout_text, out_trunc = _truncate_text(raw_out, self.log_limit)
        combined_err = raw_err
        if stderr_buf:
            extra_err = stderr_buf.decode("utf-8", errors="replace")
            combined_err = combined_err + ("\n" if combined_err else "") + extra_err
        stderr_text, err_trunc = _truncate_text(combined_err, self.log_limit)
        outcome = classify_return_code(returncode, self.failure_check_config)
        return FailureCheckObservation(
            outcome=outcome,
            returncode=returncode,
            timed_out=False,
            duration_seconds=time.monotonic() - started,
            stdout=stdout_text,
            stderr=stderr_text,
            output_truncated=out_trunc or err_trunc or stderr_truncated,
        )
