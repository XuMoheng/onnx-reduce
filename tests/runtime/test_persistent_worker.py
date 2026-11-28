"""Persistent JSON-lines worker runner lifecycle, isolation, recovery and CLI integration."""

from __future__ import annotations

import json
import os
import signal
import sys
import textwrap
import threading
import time
from pathlib import Path

import onnx
import pytest

from onnx_reduce.cli import main
from onnx_reduce.config import EngineConfig
from onnx_reduce.failure_check.contract import FailureCheckResult, make_failure_check_config
from onnx_reduce.failure_check.worker import PersistentWorkerRunner
from onnx_reduce.model import OnnxModel
from onnx_reduce.runtime.engine import ReductionEngine
from tests.helpers import chain_model


def write_worker(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(
        f"#!{sys.executable}\n" + textwrap.dedent(body),
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def make_runner(script: Path, **kwargs) -> PersistentWorkerRunner:
    defaults = {
        "timeout_seconds": 5.0,
        "crash_is_interesting": True,
        "timeout_is_interesting": False,
        "persistent_worker": True,
    }
    defaults.update(kwargs)
    config = make_failure_check_config([sys.executable, str(script)], **defaults)
    return PersistentWorkerRunner(config, log_limit=kwargs.pop("log_limit", 1024 * 1024))


def test_persistent_worker_reuses_process_and_classifies_results(tmp_path):
    script = write_worker(
        tmp_path,
        "worker.py",
        """\
        import json, os, sys, onnx
        pid = os.getpid()
        for line in sys.stdin:
            req = json.loads(line)
            model = onnx.load(req["model"])
            has_relu = any(n.op_type == "Relu" for n in model.graph.node)
            resp = {
                "returncode": 1 if has_relu else 0,
                "stdout": f"pid={pid} signature:DEMO_OK\\n",
                "stderr": "",
            }
            sys.stdout.write(json.dumps(resp) + "\\n")
            sys.stdout.flush()
        """,
    )
    m1 = tmp_path / "with_relu.onnx"
    m2 = tmp_path / "no_relu.onnx"
    onnx.save(chain_model(3, 1), m1)
    proto = chain_model(3, 1)
    proto.graph.node[1].op_type = "Identity"
    onnx.save(proto, m2)

    with make_runner(script) as runner:
        obs1 = runner.observe(m1)
        obs2 = runner.observe(m2)
        assert obs1.outcome is FailureCheckResult.INTERESTING
        assert obs2.outcome is FailureCheckResult.NOT_INTERESTING
        assert obs1.returncode == 1
        assert obs2.returncode == 0
        # Same worker PID proves process reuse across checks.
        assert obs1.stdout == obs2.stdout
        assert "pid=" in obs1.stdout


@pytest.mark.parametrize("deny_group_signal", [False, True], ids=["normal", "exiting-group"])
def test_persistent_worker_recovers_from_timeout_crash_and_malformed_json(
    tmp_path, monkeypatch, deny_group_signal
):
    def deny_signal(pid, sig):
        raise PermissionError("cannot signal exiting process group")

    script = write_worker(
        tmp_path,
        "flaky_worker.py",
        """\
        import json, os, signal, sys, time
        pid = os.getpid()
        for line in sys.stdin:
            mode = json.loads(line)["model"]
            if mode == "hang":
                time.sleep(10)
            elif mode == "crash":
                # Platform crash reporters can keep a SIGSEGV process alive past the deadline.
                os.kill(pid, signal.SIGTERM)
            elif mode == "bad_json":
                sys.stdout.write("not-json\\n")
                sys.stdout.flush()
            else:
                sys.stdout.write(json.dumps({"returncode": 1, "stdout": str(pid)}) + "\\n")
                sys.stdout.flush()
        """,
    )
    with make_runner(script, timeout_seconds=0.15) as runner:
        first = runner.observe("ok")
        assert first.outcome is FailureCheckResult.INTERESTING
        pid1 = first.stdout

        timed = runner.observe("hang")
        assert timed.timed_out
        assert timed.outcome is FailureCheckResult.INCONCLUSIVE

        after_timeout = runner.observe("ok")
        assert after_timeout.outcome is FailureCheckResult.INTERESTING
        pid2 = after_timeout.stdout
        assert pid2 != pid1

        with monkeypatch.context() as patch:
            if deny_group_signal:
                patch.setattr(os, "killpg", deny_signal)
            crashed = runner.observe("crash")
        assert crashed.outcome is FailureCheckResult.INTERESTING
        assert crashed.returncode == -signal.SIGTERM
        assert not crashed.timed_out

        after_crash = runner.observe("ok")
        assert after_crash.outcome is FailureCheckResult.INTERESTING
        pid3 = after_crash.stdout
        assert pid3 != pid2

        malformed = runner.observe("bad_json")
        assert malformed.outcome is FailureCheckResult.INCONCLUSIVE

        after_malformed = runner.observe("ok")
        assert after_malformed.outcome is FailureCheckResult.INTERESTING
        assert after_malformed.stdout != pid3


def test_persistent_worker_cancellation_and_log_truncation(tmp_path):
    script = write_worker(
        tmp_path,
        "cancel_worker.py",
        """\
        import json, sys, time
        for line in sys.stdin:
            mode = json.loads(line)["model"]
            if mode == "sleep":
                time.sleep(10)
            elif mode == "big":
                sys.stdout.write(json.dumps({"returncode": 1, "stdout": "A" * 4096}) + "\\n")
                sys.stdout.flush()
            else:
                sys.stdout.write(json.dumps({"returncode": 0, "stdout": "ok"}) + "\\n")
                sys.stdout.flush()
        """,
    )
    config = make_failure_check_config(
        [sys.executable, str(script)],
        timeout_seconds=10.0,
        crash_is_interesting=True,
        timeout_is_interesting=False,
        persistent_worker=True,
    )
    with PersistentWorkerRunner(config, log_limit=256) as runner:
        cancel = threading.Event()
        timer = threading.Timer(0.1, cancel.set)
        started = time.monotonic()
        timer.start()
        try:
            obs = runner.observe("sleep", cancel_event=cancel)
        finally:
            timer.cancel()
        assert time.monotonic() - started < 2.0
        assert obs.outcome is FailureCheckResult.INCONCLUSIVE

        # After cancellation kills the worker, a fresh worker handles subsequent requests.
        big = runner.observe("big")
        assert big.outcome is FailureCheckResult.INTERESTING
        assert len(big.stdout) == 256
        assert big.output_truncated


def test_persistent_worker_parallel_and_cli_with_candidate_cleanup(tmp_path):
    script = write_worker(
        tmp_path,
        "relu_worker.py",
        """\
        import json, sys, onnx
        for line in sys.stdin:
            req = json.loads(line)
            model = onnx.load(req["model"])
            has_relu = any(n.op_type == "Relu" for n in model.graph.node)
            resp = {
                "returncode": 1 if has_relu else 0,
                "stdout": "assertion: WORKER_RELU\\n" if has_relu else "",
                "stderr": "",
            }
            sys.stdout.write(json.dumps(resp) + "\\n")
            sys.stdout.flush()
        """,
    )
    # Library run with check_workers=2 + cleanup_rejected_candidates=True
    config = make_failure_check_config(
        [sys.executable, str(script)],
        timeout_seconds=5.0,
        crash_is_interesting=True,
        timeout_is_interesting=False,
        persistent_worker=True,
    )
    with PersistentWorkerRunner(config) as runner:
        reduced, report = ReductionEngine(
            config=EngineConfig(
                check_workers=2,
                cleanup_rejected_candidates=True,
                signature_regex=r"assertion: (\w+)",
            )
        ).run(OnnxModel.from_proto(chain_model(8, 3)), runner, tmp_path / "lib")
    assert reduced.op_types == ("Relu",)
    assert report.stop_reason == "fixed_point"
    assert report.minimality["status"] == "pass_fixed_point"
    assert report.artifact_recheck["outcome"] == "interesting"
    remaining = list((Path(report.work_directory) / "candidates").glob("*/model.onnx"))
    # Only accepted candidate files (if any) remain; rejected/discarded files were removed.
    assert len(remaining) <= report.candidates_accepted

    # End-to-end CLI test with --persistent-worker and --cleanup-rejected-candidates
    source = tmp_path / "source.onnx"
    output = tmp_path / "reduced.onnx"
    report_path = tmp_path / "report.json"
    onnx.save(chain_model(6, 2), source)
    code = main(
        [
            str(source),
            "--test",
            f"{sys.executable} {script}",
            "--persistent-worker",
            "--cleanup-rejected-candidates",
            "--check-workers",
            "2",
            "--signature-regex",
            r"assertion: (\w+)",
            "-o",
            str(output),
            "--report",
            str(report_path),
        ]
    )
    assert code == 0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["final"]["node_count"] == 1
    assert payload["minimality"]["status"] == "pass_fixed_point"
    task = json.loads((Path(payload["work_directory"]) / "task.json").read_text())
    assert task["failure_check_config"]["persistent_worker"] is True
    assert task["engine"]["cleanup_rejected_candidates"] is True
