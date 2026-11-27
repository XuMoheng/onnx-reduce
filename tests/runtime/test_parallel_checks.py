"""Concurrent checks keep scheduler ordering and coverage evidence."""

import json
from pathlib import Path
from threading import Event

import onnx
import pytest

from onnx_reduce.config import EngineConfig
from onnx_reduce.edits import Candidate, DeleteNodes
from onnx_reduce.failure_check.contract import FailureCheckResult
from onnx_reduce.model import OnnxModel
from onnx_reduce.runtime.engine import ReductionEngine
from tests.helpers import chain_model


class TwoEdits:
    name = "two_edits"

    def generate(self, model):
        if model.cost().node_count == 4:
            yield Candidate((DeleteNodes((0,)),))
            yield Candidate((DeleteNodes((1,)),))


class OrderedResults:
    def __init__(self, concurrent):
        self.concurrent = concurrent
        self.second_finished = Event()

    def run(self, path):
        names = {node.name for node in onnx.load(path).graph.node}
        if Path(path).parent.parent.name == "candidates" and self.concurrent:
            if "n0" not in names:
                assert self.second_finished.wait(5), "checks did not overlap"
            else:
                self.second_finished.set()
        return FailureCheckResult.INTERESTING


def test_parallel_checks_commit_in_order_and_discard_stale_results(tmp_path):
    reports = {}
    for workers in (1, 2):
        _, reports[workers] = ReductionEngine(
            [TwoEdits()], config=EngineConfig(check_workers=workers, collect_performance=True)
        ).run(
            OnnxModel.from_proto(chain_model(4)),
            OrderedResults(concurrent=workers == 2),
            tmp_path / str(workers),
        )

    report = reports[2]
    assert report.final_hash == reports[1].final_hash
    assert report.minimality == reports[1].minimality
    assert report.minimality["status"] == "pass_fixed_point"
    assert report.candidates_accepted == 1
    assert report.failure_check_calls == 4
    assert report.optimizations["discarded_check_calls"] == 1
    assert report.performance.stages["external_check"]["calls"] == 4
    workdir = Path(report.work_directory)
    rows = list(map(json.loads, (workdir / "evaluations.jsonl").read_text().splitlines()))
    assert [row.get("discarded", False) for row in rows] == [False, False, True, False]
    assert len({row["observation"]["logs"] for row in rows}) == 4


@pytest.mark.parametrize("scheduler", ["legacy", "stateful", "staged"])
@pytest.mark.parametrize("call_budget", [1, None])
def test_parallel_checks_preserve_call_quota_and_inconclusive_coverage(
    tmp_path, scheduler, call_budget
):
    class Uncertain:
        def run(self, path):
            if Path(path).parent.parent.name == "candidates":
                return FailureCheckResult.INCONCLUSIVE
            return FailureCheckResult.INTERESTING

    _, report = ReductionEngine(
        [TwoEdits()],
        config=EngineConfig(
            scheduler=scheduler, check_workers=4, max_candidate_check_calls=call_budget
        ),
    ).run(OnnxModel.from_proto(chain_model(4)), Uncertain(), tmp_path)
    assert report.minimality["status"] == "unproven"
    assert report.artifact_recheck["outcome"] == "interesting"
    if call_budget is None:
        assert report.minimality["sweep_inconclusive_candidate_count"] == 2
        assert report.scheduler["coverage"]["completed"]
    else:
        assert report.stop_reason == "budget_exhausted"
        assert report.failure_check_calls == call_budget + 2
        assert not report.scheduler["coverage"]["completed"]


def test_parallel_duplicate_waits_for_cache_at_exact_call_budget(tmp_path):
    class DuplicateEdits:
        name = "duplicates"

        def generate(self, model):
            for _ in range(2):
                yield Candidate((DeleteNodes((0,)),))

    class RejectCandidates:
        def run(self, path):
            if Path(path).parent.parent.name == "candidates":
                return FailureCheckResult.NOT_INTERESTING
            return FailureCheckResult.INTERESTING

    _, report = ReductionEngine(
        [DuplicateEdits()], config=EngineConfig(check_workers=4, max_candidate_check_calls=1)
    ).run(OnnxModel.from_proto(chain_model(4)), RejectCandidates(), tmp_path)
    assert report.failure_check_calls == 3
    assert report.cache_hits == 1
    assert report.minimality["status"] == "pass_fixed_point"


def test_parallel_sliding_window_refills_without_waiting_for_full_batch(tmp_path):
    class ThreeEdits:
        name = "three_edits"

        def generate(self, model):
            if model.cost().node_count == 5:
                yield Candidate((DeleteNodes((0,)),))
                yield Candidate((DeleteNodes((1,)),))
                yield Candidate((DeleteNodes((2,)),))

    third_started = Event()

    class WindowCheck:
        def run(self, path):
            if Path(path).parent.parent.name != "candidates":
                return FailureCheckResult.INTERESTING
            names = {node.name for node in onnx.load(path).graph.node}
            if "n0" not in names:
                # Candidate 0 finishes immediately as NOT_INTERESTING.
                return FailureCheckResult.NOT_INTERESTING
            if "n1" not in names:
                # Candidate 1 blocks until candidate 2 has actually started in parallel.
                assert third_started.wait(3), "sliding window did not refill while worker 2 ran"
                return FailureCheckResult.NOT_INTERESTING
            third_started.set()
            return FailureCheckResult.NOT_INTERESTING

    _, report = ReductionEngine([ThreeEdits()], config=EngineConfig(check_workers=2)).run(
        OnnxModel.from_proto(chain_model(5, 4)), WindowCheck(), tmp_path
    )
    assert third_started.is_set()
    assert report.minimality["status"] == "pass_fixed_point"


def test_parallel_acceptance_cancels_stale_subprocesses_immediately(tmp_path):
    import sys
    import textwrap
    import time

    from onnx_reduce.failure_check.contract import make_failure_check_config
    from onnx_reduce.failure_check.runner import FailureCheckRunner

    script = tmp_path / "check.py"
    script.write_text(
        textwrap.dedent(
            """\
            import sys, time, onnx
            from pathlib import Path
            path = Path(sys.argv[1])
            names = {n.name for n in onnx.load(path).graph.node}
            if path.parent.parent.name == "candidates" and "n1" not in names:
                time.sleep(10)
            raise SystemExit(1 if "n3" in names else 0)
            """
        ),
        encoding="utf-8",
    )
    runner = FailureCheckRunner(
        make_failure_check_config(
            [sys.executable, str(script)],
            timeout_seconds=10.0,
            crash_is_interesting=True,
            timeout_is_interesting=False,
        )
    )
    started = time.monotonic()
    _, report = ReductionEngine(
        [TwoEdits()],
        config=EngineConfig(check_workers=2, cleanup_rejected_candidates=True),
    ).run(OnnxModel.from_proto(chain_model(4, 3)), runner, tmp_path)
    elapsed = time.monotonic() - started
    assert elapsed < 3.0, f"stale speculative check was not cancelled promptly ({elapsed:.2f}s)"
    assert report.candidates_accepted == 1
    assert report.optimizations["discarded_check_calls"] == 1
    # Discarded candidate file should have been cleaned up.
    candidates = list((Path(report.work_directory) / "candidates").glob("*/model.onnx"))
    assert len(candidates) <= 1


def test_stateful_parallel_lookahead_overlaps_heuristic_checks_deterministically(tmp_path):
    reports = {}
    for workers in (1, 2):
        _, reports[workers] = ReductionEngine(
            [TwoEdits()],
            config=EngineConfig(scheduler="stateful", check_workers=workers),
        ).run(
            OnnxModel.from_proto(chain_model(4)),
            OrderedResults(concurrent=workers == 2),
            tmp_path / str(workers),
        )
    assert reports[2].final_hash == reports[1].final_hash
    assert reports[2].minimality == reports[1].minimality
    assert reports[2].minimality["status"] == "pass_fixed_point"
    assert reports[2].optimizations["discarded_check_calls"] == 1
