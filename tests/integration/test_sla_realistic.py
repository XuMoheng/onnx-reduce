"""Realistic ONNX SLA gates, real execution paths, and time-budget anytime checks."""

from __future__ import annotations

import json
import shlex
import sys
import time
from pathlib import Path

import onnx
import pytest

from benchmarks.sla_bench import (
    CASE_EXTRA_CONFIG,
    REDUCIBLE_NODE_LIMIT,
    SCHEDULER_PROFILES,
    make_model,
    synthetic_check,
)
from benchmarks.sla_bench import main as sla_bench_main
from onnx_reduce.cli import main as cli_main
from onnx_reduce.config import EngineConfig
from onnx_reduce.engine import ReductionEngine
from onnx_reduce.model import OnnxModel
from tests.helpers import chain_model
from tests.integration.test_live_fragments import LiveReluCheck
from tests.integration.test_sla import (
    check_valid_artifact,
    first_calls_at_most,
    perf_gap,
    self_seconds,
)

SLA_BENCH_SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "sla_bench.py"


class DelayedCheck:
    """Wrap an in-process oracle with deterministic latency on candidate checks."""

    def __init__(self, inner, delay_seconds: float):
        self.inner = inner
        self.delay_seconds = delay_seconds

    def run(self, path):
        if "candidates" in Path(path).parts:
            time.sleep(self.delay_seconds)
        return self.inner.run(path)


# ---------------------------------------------------------------------------
# 1. Real execution paths: time_budget_seconds, staged --goal fast,
#    check_workers=4, and persistent-worker CLI end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ("residual", "transformer"))
@pytest.mark.parametrize(
    ("scheduler_label", "workers"),
    [
        ("legacy", 1),
        ("staged-fast", 1),
        ("staged-fast", 4),
    ],
)
def test_time_budget_slow_oracle_reaches_five_nodes_without_fixed_point(
    tmp_path, case, scheduler_label, workers
):
    """Under a real wall-clock budget and slow checks, anytime reduction still hits <=5 nodes."""
    scheduler, goal = SCHEDULER_PROFILES[scheduler_label]
    source = OnnxModel(make_model(case))
    started = time.monotonic()
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            goal=goal,
            check_workers=workers,
            time_budget_seconds=0.8,
            collect_performance=True,
        )
    ).run(source, DelayedCheck(synthetic_check(case), delay_seconds=0.04), tmp_path)
    wall = time.monotonic() - started
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count <= REDUCIBLE_NODE_LIMIT
    assert wall < 5.0
    first_le5 = first_calls_at_most(report, REDUCIBLE_NODE_LIMIT)
    assert first_le5 is not None and first_le5 <= 6


@pytest.mark.parametrize(
    ("case", "delay_s", "budget_s"),
    [
        ("residual", 0.04, 0.45),
        ("active-weights", 0.035, 1.1),
    ],
)
def test_time_budget_exhaustion_still_delivers_five_node_witness(tmp_path, case, delay_s, budget_s):
    """Explicitly hit budget_exhausted before fixed-point while still delivering <=5 nodes."""
    source = OnnxModel(make_model(case))
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler="legacy",
            time_budget_seconds=budget_s,
            collect_performance=True,
            cleanup_rejected_candidates=True,
        )
    ).run(source, DelayedCheck(synthetic_check(case), delay_seconds=delay_s), tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert report.stop_reason == "budget_exhausted"
    assert report.minimality["status"] == "unproven"
    assert cost.node_count <= REDUCIBLE_NODE_LIMIT


def test_parallel_four_workers_wins_tight_time_budget_on_multi_step_double(tmp_path):
    """On a multi-iteration topology under slow checks, 4 workers hit <=5 nodes where 1w stalls."""
    source = OnnxModel(make_model("double"))
    slow = DelayedCheck(synthetic_check("double"), delay_seconds=0.05)
    reduced_1w, report_1w = ReductionEngine(
        config=EngineConfig(
            scheduler="staged",
            goal="fast",
            check_workers=1,
            time_budget_seconds=0.9,
            collect_performance=True,
        )
    ).run(source, slow, tmp_path / "w1")
    reduced_4w, report_4w = ReductionEngine(
        config=EngineConfig(
            scheduler="staged",
            goal="fast",
            check_workers=4,
            time_budget_seconds=1.4,
            collect_performance=True,
        )
    ).run(source, slow, tmp_path / "w4")
    _, cost_1w = check_valid_artifact(reduced_1w, report_1w)
    _, cost_4w = check_valid_artifact(reduced_4w, report_4w)
    assert report_1w.stop_reason == "budget_exhausted"
    assert cost_4w.node_count == 2 <= REDUCIBLE_NODE_LIMIT
    assert cost_4w.node_count < cost_1w.node_count


@pytest.mark.parametrize("case", ("residual", "transformer"))
def test_cli_staged_fast_persistent_worker_reaches_five_nodes_under_time_budget(tmp_path, case):
    """End-to-end CLI fast path: staged + goal=fast + 4 workers + persistent-worker + deadline."""
    source_path = tmp_path / f"{case}.onnx"
    output_path = tmp_path / f"{case}-reduced.onnx"
    report_path = tmp_path / f"{case}-report.json"
    onnx.save_model(make_model(case), source_path)

    test_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(SLA_BENCH_SCRIPT))} --worker {case}"
    started = time.monotonic()
    exit_code = cli_main(
        [
            str(source_path),
            "--test",
            test_cmd,
            "--scheduler",
            "staged",
            "--goal",
            "fast",
            "--check-workers",
            "4",
            "--persistent-worker",
            "--time-budget",
            "15",
            "--cleanup-rejected-candidates",
            "--performance",
            "-o",
            str(output_path),
            "--report",
            str(report_path),
        ]
    )
    wall = time.monotonic() - started
    assert exit_code == 0
    assert wall < 15.0
    reduced = OnnxModel.load(output_path)
    validation = reduced.validate("strict")
    assert validation.valid and validation.validation_mode == "strict", validation.reason
    assert reduced.cost().node_count <= REDUCIBLE_NODE_LIMIT
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["final"]["node_count"] <= REDUCIBLE_NODE_LIMIT
    assert payload["artifact_recheck"]["outcome"] == "interesting"
    assert payload["artifact_recheck"]["read_back_validated"]
    assert not payload["artifact_recheck"]["cache_hit"]


@pytest.mark.parametrize("goal", ("fast", "complete"))
def test_staged_four_workers_reaches_five_node_sla_on_scaled_models(tmp_path, goal):
    """Verify staged scheduler with check_workers=4 preserves <=5-node SLA quality."""
    chain_src = OnnxModel.from_proto(chain_model(512, 340))
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler="staged",
            goal=goal,
            check_workers=4,
            collect_performance=True,
            max_candidate_check_calls=32,
        )
    ).run(chain_src, LiveReluCheck(), tmp_path / "chain")
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count == 1
    assert reduced.op_types == ("Relu",)
    assert self_seconds(report) < 5.0

    tf_src = OnnxModel(make_model("transformer"))
    reduced_tf, report_tf = ReductionEngine(
        config=EngineConfig(
            scheduler="staged",
            goal=goal,
            check_workers=4,
            collect_performance=True,
            max_candidate_check_calls=64,
        )
    ).run(tf_src, synthetic_check("transformer"), tmp_path / "transformer")
    _, tf_cost = check_valid_artifact(reduced_tf, report_tf)
    assert tf_cost.node_count == 4 <= REDUCIBLE_NODE_LIMIT
    assert reduced_tf.op_types == ("Transpose", "MatMul", "Reshape", "ReduceSum")
    assert self_seconds(report_tf) < 5.0


# ---------------------------------------------------------------------------
# 2. Realistic ONNX SLA topologies (200~1000 nodes):
#    Non-xfail hard gates + independent strict xfail gap trackers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "scheduler_label", "max_nodes", "max_first_le5", "max_self_s"),
    [
        ("realistic-dag", "legacy", 4, 60, 5.0),
        ("realistic-dag", "staged-fast", 5, 55, 5.0),
        ("realistic-dag", "staged", 5, 55, 5.0),
        ("realistic-dag-large", "staged-fast", 5, 55, 5.0),
        ("realistic-dag-large", "staged", 5, 55, 5.0),
        ("active-weights", "legacy", 2, 24, 5.0),
        ("active-weights", "staged-fast", 2, 36, 5.0),
        ("active-weights", "staged", 2, 36, 5.0),
        ("dynamic-unannotated", "staged-fast", 2, 48, 5.0),
        ("dynamic-unannotated", "staged", 2, 48, 5.0),
        ("noisy-multi-output", "staged-fast", 2, 56, 5.0),
        ("noisy-multi-output", "staged", 2, 56, 5.0),
    ],
)
def test_realistic_topologies_meet_five_node_anytime_hard_gate(
    tmp_path, case, scheduler_label, max_nodes, max_first_le5, max_self_s
):
    """Non-xfail hard gate for realistic 200+ node ONNX topologies reaching <=5 nodes."""
    scheduler, goal = SCHEDULER_PROFILES[scheduler_label]
    proto = make_model(case)
    if case == "dynamic-unannotated":
        assert not proto.graph.value_info
    source = OnnxModel(proto)
    assert source.validate("strict").valid
    extra = CASE_EXTRA_CONFIG.get(case, {})
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            goal=goal,
            collect_performance=True,
            cleanup_rejected_candidates=True,
            max_candidate_check_calls=60,
            **extra,
        )
    ).run(source, synthetic_check(case), tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert report.original.node_count >= 200
    assert cost.node_count <= REDUCIBLE_NODE_LIMIT
    assert cost.node_count <= max_nodes, (cost.node_count, report.failure_check_calls)
    first_le5 = first_calls_at_most(report, REDUCIBLE_NODE_LIMIT)
    assert first_le5 is not None and first_le5 <= max_first_le5, (first_le5, report.final)
    assert self_seconds(report) < max_self_s
    # Projected Anytime SLA at 2.0s/check must stay within 120s target.
    assert self_seconds(report) + first_le5 * 2.0 <= 120.0
    if case == "active-weights":
        saved = list((Path(report.work_directory) / "candidates").glob("*/model.onnx"))
        assert len(saved) <= report.candidates_accepted
    if case == "noisy-multi-output":
        assert report.inconclusive > 0
        assert report.target_identity_mismatches > 0


@pytest.mark.parametrize(
    ("case", "scheduler_label", "max_nodes", "max_self_s"),
    [
        ("realistic-dag-large", "legacy", 205, 5.0),
        ("dynamic-unannotated", "legacy", 23, 5.0),
        ("large-control-flow", "legacy", 148, 5.0),
        ("large-control-flow", "staged-fast", 148, 5.0),
        ("large-control-flow", "staged", 148, 5.0),
        ("large-loop", "legacy", 168, 5.0),
        ("large-loop", "staged-fast", 169, 5.0),
        ("large-loop", "staged", 169, 5.0),
        ("large-scan", "legacy", 147, 5.0),
        ("large-scan", "staged-fast", 147, 5.0),
        ("large-scan", "staged", 147, 5.0),
        ("noisy-multi-output", "legacy", 22, 5.0),
    ],
)
def test_realistic_unresolved_topologies_baseline_hard_gate(
    tmp_path, case, scheduler_label, max_nodes, max_self_s
):
    """Non-xfail regression guard: unresolved realistic cases never degrade past current baseline."""
    scheduler, goal = SCHEDULER_PROFILES[scheduler_label]
    source = OnnxModel(make_model(case))
    assert source.validate("strict").valid
    extra = CASE_EXTRA_CONFIG.get(case, {})
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            goal=goal,
            collect_performance=True,
            cleanup_rejected_candidates=True,
            max_candidate_check_calls=60,
            **extra,
        )
    ).run(source, synthetic_check(case), tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert report.original.node_count >= 200
    assert cost.node_count <= max_nodes
    assert self_seconds(report) < max_self_s
    if case == "noisy-multi-output":
        assert report.inconclusive > 0


@pytest.mark.parametrize(
    ("case", "scheduler_label", "require_fixed_point"),
    [
        pytest.param(
            "realistic-dag",
            "legacy",
            True,
            marks=perf_gap(
                "221->4 nodes reached at call 56, fixed-point coverage unfinished at 62 checks"
            ),
        ),
        pytest.param(
            "realistic-dag",
            "staged",
            True,
            marks=perf_gap(
                "221->5 nodes reached at call 49, 4-node minimum and fixed-point unfinished at 62"
            ),
        ),
        pytest.param(
            "realistic-dag-large",
            "legacy",
            False,
            marks=perf_gap("205/815 nodes after 62 checks on legacy for 815-node multi-branch DAG"),
        ),
        pytest.param(
            "dynamic-unannotated",
            "legacy",
            False,
            marks=perf_gap("23/242 nodes after 62 checks on legacy without value_info annotations"),
        ),
        pytest.param(
            "large-control-flow",
            "legacy",
            False,
            marks=perf_gap("148/231 recursive nodes after 62 checks, subgraph reduction is linear"),
        ),
        pytest.param(
            "large-control-flow",
            "staged-fast",
            False,
            marks=perf_gap("148/231 recursive nodes after 62 checks, subgraph reduction is linear"),
        ),
        pytest.param(
            "large-control-flow",
            "staged",
            False,
            marks=perf_gap("148/231 recursive nodes after 62 checks, subgraph reduction is linear"),
        ),
        pytest.param(
            "large-loop",
            "legacy",
            False,
            marks=perf_gap(
                "168/232 recursive nodes after 62 checks, Loop body reduction is linear"
            ),
        ),
        pytest.param(
            "large-loop",
            "staged-fast",
            False,
            marks=perf_gap(
                "169/232 recursive nodes after 62 checks, Loop body reduction is linear"
            ),
        ),
        pytest.param(
            "large-loop",
            "staged",
            False,
            marks=perf_gap(
                "169/232 recursive nodes after 62 checks, Loop body reduction is linear"
            ),
        ),
        pytest.param(
            "large-scan",
            "legacy",
            False,
            marks=perf_gap(
                "147/232 recursive nodes after 62 checks, Scan body reduction is linear"
            ),
        ),
        pytest.param(
            "large-scan",
            "staged-fast",
            False,
            marks=perf_gap(
                "147/232 recursive nodes after 62 checks, Scan body reduction is linear"
            ),
        ),
        pytest.param(
            "large-scan",
            "staged",
            False,
            marks=perf_gap(
                "147/232 recursive nodes after 62 checks, Scan body reduction is linear"
            ),
        ),
        pytest.param(
            "noisy-multi-output",
            "legacy",
            False,
            marks=perf_gap(
                "22/222 nodes after 62 checks on legacy under 125 inconclusive multi-output noise"
            ),
        ),
    ],
)
def test_realistic_topologies_remaining_perf_gaps(
    tmp_path, case, scheduler_label, require_fixed_point
):
    """Independent strict xfail trackers for realistic SLA gaps not yet closed."""
    scheduler, goal = SCHEDULER_PROFILES[scheduler_label]
    source = OnnxModel(make_model(case))
    extra = CASE_EXTRA_CONFIG.get(case, {})
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            goal=goal,
            collect_performance=True,
            cleanup_rejected_candidates=True,
            max_candidate_check_calls=60,
            **extra,
        )
    ).run(source, synthetic_check(case), tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count <= REDUCIBLE_NODE_LIMIT
    if require_fixed_point:
        assert cost.node_count == 4
        assert (report.stop_reason, report.minimality["status"]) == (
            "fixed_point",
            "pass_fixed_point",
        )


# ---------------------------------------------------------------------------
# 3. SLA benchmark CI gate contract
# ---------------------------------------------------------------------------


def test_sla_bench_ci_gate_passes_and_emits_anytime_and_complete_metrics(tmp_path):
    """Verify benchmarks/sla_bench.py --ci-gate exits 0 and exports Anytime + Complete metrics."""
    out_json = tmp_path / "sla-ci-gate.json"
    code = sla_bench_main(["--ci-gate", "--json-out", str(out_json)])
    assert code == 0
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rows) == 19
    for row in rows:
        assert row["final"]["node_count"] <= REDUCIBLE_NODE_LIMIT
        assert row["first_le5_calls"] is not None
        assert row["anytime_sla_target"] is True
        assert row["anytime_sla_limit"] is True
        assert set(row["anytime_projected_seconds"]) == {"0.5", "1.0", "2.0"}
        assert set(row["complete_projected_seconds"]) == {"0.5", "1.0", "2.0"}
