"""Bounded default-search checks on scaled, independently observable faults."""

from pathlib import Path

import onnx
import pytest
from onnx import TensorProto as T
from onnx import helper as h

from benchmarks.sla_bench import (
    CASES,
    REDUCIBLE_NODE_LIMIT,
    SCHEDULER_PROFILES,
    make_model,
    synthetic_check,
)
from onnx_reduce.config import EngineConfig
from onnx_reduce.edits import Candidate, DropInitializers
from onnx_reduce.engine import ReductionEngine
from onnx_reduce.failure_check.contract import FailureCheckResult as F
from onnx_reduce.model import OnnxModel
from onnx_reduce.passes import RemoveUnusedPass
from onnx_reduce.passes.combinations import CombinationsPass
from onnx_reduce.passes.rewrite import BypassNodesPass, SimplifyAttributesPass
from tests.helpers import chain_model, tensor_value
from tests.integration.test_batch_cleanup import resource_model
from tests.integration.test_compact_fragments import ConnectedChainCheck, branched_model
from tests.integration.test_live_fragments import LiveReluCheck

SCHEDULERS = ("legacy", "stateful", "staged")


class GraphCheck:
    def __init__(self, predicate):
        self.predicate = predicate

    def run(self, path):
        return F.INTERESTING if self.predicate(onnx.load(path).graph) else F.NOT_INTERESTING


def live_nodes(graph):
    producers = {name: node for node in graph.node for name in node.output if name}
    pending = [v.name for v in graph.output]
    seen = set()
    while pending:
        name = pending.pop()
        if name in producers and name not in seen:
            seen.add(name)
            node = producers[name]
            yield node
            pending.extend(node.input)


def check_valid_artifact(reduced, report):
    path = Path(report.artifact_recheck["model"])
    actual = OnnxModel.load(path)
    validation = actual.validate("strict")
    assert validation.valid and validation.validation_mode == "strict", validation.reason
    assert actual.canonical_hash() == reduced.canonical_hash() == report.final_hash
    assert report.artifact_recheck["outcome"] == "interesting"
    assert report.artifact_recheck["read_back_validated"]
    assert not report.artifact_recheck["cache_hit"]
    cost = actual.cost()
    assert report.final == cost
    return actual, cost


def self_seconds(report):
    external = report.performance.stages["external_check"]["exclusive_seconds"]
    return max(0.0, report.duration_seconds - external)


def first_calls_at_most(report, node_limit):
    progress = (p for p in report.performance.progress if p["stage"] != "final")
    return next(
        (p["failure_check_calls"] for p in progress if p["cost"]["node_count"] <= node_limit),
        None,
    )


def check_artifact(reduced, report, expected):
    actual, cost = check_valid_artifact(reduced, report)
    attrs = sum(len(n.attribute) for n in actual.candidate_snapshot().graph.node)
    assert (
        cost.node_count,
        cost.tensor_elements,
        cost.initializer_count,
        cost.input_count,
        cost.output_count,
        attrs,
    ) == expected, (report.final, report.failure_check_calls, report.stop_reason)


def check_fixed_point(report, limit):
    assert report.failure_check_calls <= limit
    assert (report.stop_reason, report.minimality["status"]) == ("fixed_point", "pass_fixed_point")


def perf_gap(reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"PERF: {reason}")


@pytest.mark.parametrize(
    ("case", "scheduler"),
    [
        *((case, scheduler) for case in ("single", "shape") for scheduler in SCHEDULERS),
        pytest.param(
            "double",
            "legacy",
            marks=perf_gap(
                "169 of 300 nodes after 120 checks, interval probes and deletions dominate"
            ),
        ),
        ("double", "stateful"),
        ("double", "staged"),
        ("residual", "legacy"),
        pytest.param(
            "residual",
            "stateful",
            marks=perf_gap(
                "3 nodes with 2 inputs after 32 checks, split intermediate boundary remains"
            ),
        ),
        pytest.param(
            "residual",
            "staged",
            marks=perf_gap(
                "3-node minimum reached, extra coverage checks still exhaust the 32-call budget"
            ),
        ),
        *(
            pytest.param(
                "locked",
                scheduler,
                marks=perf_gap(
                    "200 nodes, zero accepts and 600 checks, rejected candidates exhaust the coverage budget"
                ),
            )
            for scheduler in SCHEDULERS
        ),
    ],
)
def test_scaled_topologies_reach_the_minimum_and_fixed_point(tmp_path, scheduler, case):
    size, expected, cap = CASES[case]
    source = OnnxModel(make_model(case))
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            collect_performance=True,
            max_candidate_check_calls=cap - 2,
        )
    ).run(source, synthetic_check(case), tmp_path)
    if case == "locked":
        assert report.candidates_accepted == 0
        assert reduced.canonical_hash() == source.canonical_hash()
    check_artifact(reduced, report, expected)
    check_fixed_point(report, cap)
    if size >= 1000:
        external = report.performance.stages["external_check"]["exclusive_seconds"]
        assert report.duration_seconds - external < 10


@pytest.mark.parametrize(
    "scheduler",
    [
        pytest.param(
            scheduler,
            marks=perf_gap(
                f"{nodes}/500 nodes after 32 checks, one-output extraction refuses two-output interface arity"
            ),
        )
        for scheduler, nodes in zip(SCHEDULERS, (500, 375, 375), strict=True)
    ],
)
def test_fixed_interface_includes_order_types_and_extents(tmp_path, scheduler):
    proto = chain_model(500, 230)
    graph = proto.graph
    graph.input[0].CopyFrom(tensor_value("x", shape=(2, 3)))
    graph.output[0].CopyFrom(tensor_value("y", shape=(2, 3)))
    graph.input.append(tensor_value("aux", shape=(2,)))
    graph.output.append(graph.input[-1])

    def signature(g):
        return tuple(tuple(v.SerializeToString() for v in values) for values in (g.input, g.output))

    required = signature(graph)
    oracle = GraphCheck(
        lambda g: signature(g) == required and any(n.op_type == "Relu" for n in live_nodes(g))
    )
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            max_candidate_check_calls=30,
        )
    ).run(OnnxModel(proto), oracle, tmp_path)
    assert reduced.op_types == ("Relu",)
    check_artifact(reduced, report, (1, 8, 0, 2, 2, 0))
    check_fixed_point(report, 32)


@pytest.mark.parametrize(
    "scheduler",
    [
        pytest.param(
            "legacy",
            marks=perf_gap(
                "282 of 500 nodes after 32 calls, 25 fragment probes precede constant promotion"
            ),
        ),
        "stateful",
        "staged",
    ],
)
def test_large_constant_folding_fault_survives_materialized_boundary(tmp_path, scheduler):
    proto = chain_model(500, 250)
    graph = proto.graph
    default = h.make_tensor("seed", T.FLOAT, [1], [0])
    graph.initializer.append(default)
    del graph.input[:]
    graph.node[0].input[0] = "seed"

    def folds_relu(g):
        constants = {t.name for t in g.initializer} - {v.name for v in g.input}
        for node in g.node:
            if node.op_type == "Identity" and node.input[0] in constants:
                constants.add(node.output[0])
        return any(n.op_type == "Relu" and n.input[0] in constants for n in live_nodes(g))

    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            max_candidate_check_calls=30,
        )
    ).run(OnnxModel(proto), GraphCheck(folds_relu), tmp_path)
    assert reduced.op_types == ("Relu",)
    check_artifact(reduced, report, (1, 1, 1, 0, 1, 0))
    check_fixed_point(report, 32)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_scaled_parallel_interference_leaves_connected_three_node_witness(tmp_path, scheduler):
    proto = chain_model(120, 0)
    graph = proto.graph
    graph.node[1].op_type = "Neg"
    graph.node[2].op_type = "Sigmoid"
    for i in range(3, 120):
        graph.node[i].op_type = "Tanh"
    graph.node[3].input[0] = "x"
    graph.node[-1].output[0] = "side"
    graph.node.append(h.make_node("Add", ["v2", "side"], ["y"]))

    def connected(g):
        by_output = {n.output[0]: n for n in live_nodes(g)}
        for node in by_output.values():
            if node.op_type == "Sigmoid":
                middle = by_output.get(node.input[0])
                if middle is not None and middle.op_type == "Neg":
                    start = by_output.get(middle.input[0])
                    if start is not None and start.op_type == "Relu":
                        return True
        return False

    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            max_candidate_check_calls=118,
        )
    ).run(OnnxModel(proto), GraphCheck(connected), tmp_path)
    assert reduced.op_types == ("Relu", "Neg", "Sigmoid")
    check_artifact(reduced, report, (3, 1, 0, 1, 1, 0))
    check_fixed_point(report, 120)


@pytest.mark.parametrize(
    "scheduler",
    [
        pytest.param(
            scheduler,
            marks=perf_gap(
                f"{early} nodes by checks 32/64 and {final} of 240 after 200, "
                "local edits fail to contract all anchor intervals early"
            ),
        )
        for scheduler, early, final in [
            ("legacy", "240/225", 225),
            ("stateful", "226/226", 174),
            ("staged", "225/225", 211),
        ]
    ],
)
def test_sparse_gates_make_early_progress_and_keep_only_required_nodes(tmp_path, scheduler):
    source = OnnxModel.from_proto(chain_model(240, 120))
    required = {f"n{i}" for i in range(15, 240, 30)}
    oracle = GraphCheck(lambda g: required <= {n.name for n in live_nodes(g)})
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            max_candidate_check_calls=198,
            collect_performance=True,
        )
    ).run(source, oracle, tmp_path)
    validation = reduced.validate("strict")
    assert validation.valid and report.artifact_recheck["outcome"] == "interesting"
    progress = report.performance.progress
    checkpoint_sizes = [
        min(p["cost"]["node_count"] for p in progress if p["failure_check_calls"] <= budget)
        for budget in (32, 64)
    ]
    assert max(checkpoint_sizes) <= source.node_count // 10, (checkpoint_sizes, report.final)
    check_artifact(reduced, report, (8, 1, 0, 1, 1, 0))
    check_fixed_point(report, 200)


@pytest.mark.parametrize(("kind", "size"), [("inputs", 512), ("initializers", 512)])
def test_batch_resources_keep_one_required_item(tmp_path, kind, size):
    source = resource_model(kind, size)
    resource = f"resource_{size // 2}"
    attribute = {"inputs": "input", "initializers": "initializer"}[kind]
    check = GraphCheck(lambda g: resource in {v.name for v in getattr(g, attribute)})
    expected = {
        "inputs": (1, 2, 0, 2, 1, 0),
        "initializers": (1, 2, 1, 1, 1, 0),
    }
    reduced, report = ReductionEngine(
        [RemoveUnusedPass()],
        config=EngineConfig(max_candidate_check_calls=38),
    ).run(source, check, tmp_path)
    check_artifact(reduced, report, expected[kind])
    check_fixed_point(report, 40)


def test_optional_attribute_cleanup_is_batched_even_when_all_nodes_are_required(tmp_path):
    proto = chain_model(200, 100)
    for node in proto.graph.node:
        node.op_type = "Elu"
        node.attribute.append(h.make_attribute("alpha", 1.0))
    reduced, report = ReductionEngine(
        [SimplifyAttributesPass()],
        config=EngineConfig(max_candidate_check_calls=38),
    ).run(OnnxModel(proto), GraphCheck(lambda g: len(g.node) == 200), tmp_path)
    check_artifact(reduced, report, (200, 1, 0, 1, 1, 0))
    check_fixed_point(report, 40)


@pytest.mark.parametrize(
    ("scheduler", "workers"),
    [
        ("legacy", 2),
        ("legacy", 4),
        ("stateful", 2),
        ("stateful", 4),
    ],
)
def test_parallel_checks_preserve_scaled_witness_and_quality(tmp_path, scheduler, workers):
    source = OnnxModel.from_proto(chain_model(512, 340))
    oracle = LiveReluCheck()
    serial, baseline = ReductionEngine(config=EngineConfig(scheduler=scheduler)).run(
        source,
        oracle,
        tmp_path / "serial",
    )
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            check_workers=workers,
            max_candidate_check_calls=30,
        )
    ).run(source, oracle, tmp_path / "parallel")
    assert reduced.canonical_hash() == serial.canonical_hash()
    assert report.minimality["status"] == baseline.minimality["status"]
    check_artifact(reduced, report, (1, 1, 0, 1, 1, 0))
    check_fixed_point(report, 32)


def test_large_weights_are_removed_without_mutating_source_or_retaining_rejects(tmp_path):
    proto = chain_model(3, 1)
    size = 24 << 20
    proto.graph.initializer.append(h.make_tensor("unused", T.UINT8, [size], bytes(size), raw=True))
    source = OnnxModel(proto)
    pruned = source.apply_candidate(Candidate((DropInitializers(("unused",)),)))
    assert pruned.validate("strict").valid
    assert pruned.cost().tensor_elements == 1
    assert source.cost().tensor_elements == size + 1

    reduced, report = ReductionEngine(
        config=EngineConfig(
            cleanup_rejected_candidates=True,
            max_candidate_check_calls=23,
        )
    ).run(source, LiveReluCheck(), tmp_path)
    check_artifact(reduced, report, (1, 1, 0, 1, 1, 0))
    check_fixed_point(report, 25)
    assert report.not_interesting > 0
    paths = list((Path(report.work_directory) / "candidates").glob("*/model.onnx"))
    assert len(paths) <= report.candidates_accepted
    assert sum(p.stat().st_size for p in paths) < 1 << 20
    assert source.unused_initializer_names() == ("unused",)


@pytest.mark.parametrize("size", [64, 128])
def test_many_outputs_keep_only_the_live_fault_output(tmp_path, size):
    source = resource_model("outputs", size)
    reduced, report = ReductionEngine(config=EngineConfig(max_candidate_check_calls=38)).run(
        source, LiveReluCheck(), tmp_path
    )
    assert report.original.output_count == size + 1
    check_artifact(reduced, report, (1, 1, 0, 1, 1, 0))
    check_fixed_point(report, 40)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_attribute_and_bypass_must_change_together(tmp_path, scheduler):
    proto = chain_model(2, 1)
    proto.graph.node[1].op_type = "Elu"
    proto.graph.node[1].attribute.append(h.make_attribute("alpha", 1.0))

    def paired(graph):
        nodes = list(live_nodes(graph))
        activation = next((n for n in nodes if n.op_type == "Elu"), None)
        return activation is not None and bool(activation.attribute) == any(
            n.op_type == "Identity" for n in nodes
        )

    source = OnnxModel(proto)
    for rewrite in (BypassNodesPass(), SimplifyAttributesPass()):
        edited = source.apply_candidate(next(rewrite.generate(source)))
        assert edited.validate("strict").valid
        assert not paired(edited.candidate_snapshot().graph)

    reduced, report = ReductionEngine(
        [BypassNodesPass(), SimplifyAttributesPass(), CombinationsPass()],
        config=EngineConfig(scheduler=scheduler, max_candidate_check_calls=23),
    ).run(source, GraphCheck(paired), tmp_path)
    check_artifact(reduced, report, (1, 1, 0, 1, 1, 0))
    check_fixed_point(report, 25)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_shape_reduction_is_equivalent_without_checks_cache_or_profiling(tmp_path, scheduler):
    proto = make_model("shape")
    graph = proto.graph
    target = next(i for i, node in enumerate(graph.node) if node.op_type == "Reshape")
    graph.node[target].input[1] = "sliced"
    graph.node.insert(target, h.make_node("Slice", ["target", "start", "end"], ["sliced"]))
    graph.initializer.extend(
        h.make_tensor(name, T.INT64, [1], [value]) for name, value in [("start", 0), ("end", 2)]
    )
    source = OnnxModel(proto)
    runner = synthetic_check("shape")
    results = []
    for enabled in (True, False):
        reduced, report = ReductionEngine(
            config=EngineConfig(
                scheduler=scheduler,
                cache_enabled=enabled,
                collect_performance=enabled,
                max_candidate_check_calls=94,
            ),
        ).run(source, runner, tmp_path / str(enabled))
        check_artifact(reduced, report, CASES["shape"][1])
        check_fixed_point(report, 96)
        assert (report.performance is not None) == enabled
        results.append((report.final_hash, report.minimality["status"]))
    assert results[0] == results[1]


@pytest.mark.parametrize(("scheduler", "budget"), [("legacy", 1), ("staged", 16)])
def test_anytime_single_trigger_reaches_exact_minimum_at_tight_budget(tmp_path, scheduler, budget):
    source = OnnxModel(make_model("single"))
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            max_candidate_check_calls=budget,
        )
    ).run(source, synthetic_check("single"), tmp_path)
    check_artifact(reduced, report, CASES["single"][1])
    if budget == 1:
        assert report.failure_check_calls == 3
        assert (report.stop_reason, report.minimality["status"]) == ("budget_exhausted", "unproven")
    else:
        check_fixed_point(report, budget)


def test_batch_bypass_removes_two_hundred_intermediate_nodes(tmp_path):
    source = OnnxModel.from_proto(chain_model(225, 112))
    reduced, report = ReductionEngine(
        [BypassNodesPass()],
        config=EngineConfig(max_candidate_check_calls=38),
    ).run(source, LiveReluCheck(), tmp_path)
    assert reduced.op_types == ("Relu",)
    check_artifact(reduced, report, (1, 1, 0, 1, 1, 0))
    check_fixed_point(report, 40)


@perf_gap("4-node minimum reached, 25 fragment checks leave fixed-point coverage unfinished at 32")
def test_transformer_like_residual_blocks_leave_four_node_compiler_witness(tmp_path):
    nodes = []
    current = "x"
    for i in range(98):
        norm, skip = f"norm{i}", f"skip{i}"
        nodes.append(h.make_node("LayerNormalization", [current, "scale"], [norm]))
        nodes.append(h.make_node("Add", [current, norm], [skip]))
        current = skip
    nodes.extend(
        [
            h.make_node("Transpose", [current], ["t"]),
            h.make_node("MatMul", ["t", "weight"], ["m"]),
            h.make_node("Reshape", ["m", "shape"], ["r"]),
            h.make_node("ReduceSum", ["r"], ["y"]),
        ]
    )
    weights = [
        h.make_tensor("scale", T.FLOAT, [1], [1]),
        h.make_tensor("weight", T.FLOAT, [1, 1], [2]),
        h.make_tensor("shape", T.INT64, [2], [1, 1]),
    ]
    graph = h.make_graph(
        nodes,
        "transformer-residuals",
        [tensor_value("x", shape=(1, 1))],
        [tensor_value("y", shape=(1, 1))],
        weights,
    )
    source = OnnxModel(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)]))
    witness = ("Transpose", "MatMul", "Reshape", "ReduceSum")

    def connected(g):
        producers = {n.output[0]: n for n in live_nodes(g)}
        for leaf in producers.values():
            node = leaf
            for op in reversed(witness):
                if node is None or node.op_type != op:
                    break
                node = producers.get(node.input[0])
            else:
                return True
        return False

    reduced, report = ReductionEngine(config=EngineConfig(max_candidate_check_calls=30)).run(
        source,
        GraphCheck(connected),
        tmp_path,
    )
    assert report.original.node_count == 200
    assert reduced.op_types == witness
    check_artifact(reduced, report, (4, 4, 2, 1, 1, 0))
    check_fixed_point(report, 32)


@pytest.mark.parametrize(
    ("case", "scheduler_label", "max_nodes", "max_first_le5", "budget", "max_self_s"),
    [
        ("single", "legacy", 1, 4, 14, 5.0),
        ("single", "staged-fast", 1, 4, 14, 5.0),
        ("shape", "legacy", 1, 10, 30, 5.0),
        ("shape", "staged-fast", 1, 10, 30, 5.0),
        ("double", "stateful", 2, 24, 118, 5.0),
        ("double", "staged", 2, 24, 118, 5.0),
        ("double", "staged-fast", 2, 24, 118, 5.0),
        ("residual", "legacy", 3, 4, 30, 5.0),
        ("residual", "stateful", 3, 4, 30, 5.0),
        ("residual", "staged", 3, 4, 30, 5.0),
        ("residual", "staged-fast", 3, 4, 30, 5.0),
        ("transformer", "legacy", 4, 4, 30, 5.0),
        ("transformer", "stateful", 4, 4, 30, 5.0),
        ("transformer", "staged", 4, 4, 30, 5.0),
        ("transformer", "staged-fast", 4, 4, 30, 5.0),
    ],
)
def test_reducible_sla_topologies_meet_five_node_anytime_hard_gate(
    tmp_path, case, scheduler_label, max_nodes, max_first_le5, budget, max_self_s
):
    """Non-xfail hard gate: decouple <=5-node anytime reduction from fixed-point proof."""
    scheduler, goal = SCHEDULER_PROFILES[scheduler_label]
    source = OnnxModel(make_model(case))
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            goal=goal,
            collect_performance=True,
            max_candidate_check_calls=budget,
        )
    ).run(source, synthetic_check(case), tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count <= REDUCIBLE_NODE_LIMIT
    assert cost.node_count <= max_nodes, (cost.node_count, report.failure_check_calls)
    first_le5 = first_calls_at_most(report, REDUCIBLE_NODE_LIMIT)
    assert first_le5 is not None and first_le5 <= max_first_le5, (first_le5, report.final)
    assert self_seconds(report) < max_self_s
    if case == "transformer":
        assert reduced.op_types == ("Transpose", "MatMul", "Reshape", "ReduceSum")


@pytest.mark.parametrize("scheduler_label", ("legacy", "stateful", "staged", "staged-fast"))
def test_compact_fragments_meets_five_node_anytime_hard_gate(tmp_path, scheduler_label):
    scheduler, goal = SCHEDULER_PROFILES[scheduler_label]
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            goal=goal,
            collect_performance=True,
            max_candidate_check_calls=1,
        )
    ).run(branched_model(), ConnectedChainCheck(), tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count <= REDUCIBLE_NODE_LIMIT
    assert reduced.op_types == ("Transpose", "MatMul", "Reshape", "ReduceSum")
    first_le5 = first_calls_at_most(report, REDUCIBLE_NODE_LIMIT)
    assert first_le5 is not None and first_le5 <= 2
    assert self_seconds(report) < 2.0


def test_double_legacy_baseline_hard_gate(tmp_path):
    """Non-xfail regression guard: double/legacy must never degrade worse than 169/300 nodes."""
    source = OnnxModel(make_model("double"))
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler="legacy",
            collect_performance=True,
            max_candidate_check_calls=118,
        )
    ).run(source, synthetic_check("double"), tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count <= 169
    first_best = first_calls_at_most(report, 169)
    assert first_best is not None and first_best <= 30
    assert self_seconds(report) < 5.0


@pytest.mark.parametrize(
    ("scheduler_label", "max_calls"),
    [
        ("legacy", 600),
        ("stateful", 600),
        ("staged", 600),
        ("staged-fast", 420),
    ],
)
def test_locked_topology_baseline_hard_gate(tmp_path, scheduler_label, max_calls):
    """Non-xfail guard: locked graph stays valid, bounded in self-time, and staged-fast plateaus."""
    scheduler, goal = SCHEDULER_PROFILES[scheduler_label]
    source = OnnxModel(make_model("locked"))
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            goal=goal,
            collect_performance=True,
            max_candidate_check_calls=598,
        )
    ).run(source, synthetic_check("locked"), tmp_path)
    check_valid_artifact(reduced, report)
    assert report.candidates_accepted == 0
    assert reduced.canonical_hash() == source.canonical_hash()
    assert report.failure_check_calls <= max_calls
    assert self_seconds(report) < 10.0
    if scheduler_label == "staged-fast":
        assert report.stop_reason == "plateau"


@pytest.mark.parametrize(
    ("scheduler", "max_nodes"),
    [("legacy", 500), ("stateful", 375), ("staged", 375)],
)
def test_fixed_interface_baseline_hard_gate(tmp_path, scheduler, max_nodes):
    """Non-xfail regression guard for fixed two-output interface current baseline."""
    proto = chain_model(500, 230)
    graph = proto.graph
    graph.input[0].CopyFrom(tensor_value("x", shape=(2, 3)))
    graph.output[0].CopyFrom(tensor_value("y", shape=(2, 3)))
    graph.input.append(tensor_value("aux", shape=(2,)))
    graph.output.append(graph.input[-1])

    def signature(g):
        return tuple(tuple(v.SerializeToString() for v in values) for values in (g.input, g.output))

    required = signature(graph)
    oracle = GraphCheck(
        lambda g: signature(g) == required and any(n.op_type == "Relu" for n in live_nodes(g))
    )
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            collect_performance=True,
            max_candidate_check_calls=30,
        )
    ).run(OnnxModel(proto), oracle, tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count <= max_nodes
    assert self_seconds(report) < 5.0


def test_constant_folding_legacy_baseline_hard_gate(tmp_path):
    """Non-xfail regression guard: constant folding on legacy never degrades past 282/500."""
    proto = chain_model(500, 250)
    graph = proto.graph
    graph.initializer.append(h.make_tensor("seed", T.FLOAT, [1], [0]))
    del graph.input[:]
    graph.node[0].input[0] = "seed"

    def folds_relu(g):
        constants = {t.name for t in g.initializer} - {v.name for v in g.input}
        for node in g.node:
            if node.op_type == "Identity" and node.input[0] in constants:
                constants.add(node.output[0])
        return any(n.op_type == "Relu" and n.input[0] in constants for n in live_nodes(g))

    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler="legacy",
            collect_performance=True,
            max_candidate_check_calls=30,
        )
    ).run(OnnxModel(proto), GraphCheck(folds_relu), tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count <= 282
    first_best = first_calls_at_most(report, 282)
    assert first_best is not None and first_best <= 20
    assert self_seconds(report) < 5.0


@pytest.mark.parametrize(
    ("scheduler", "max_nodes"),
    [("legacy", 225), ("stateful", 174), ("staged", 211)],
)
def test_sparse_gates_baseline_hard_gate(tmp_path, scheduler, max_nodes):
    """Non-xfail regression guard for sparse-gates current node-count baseline."""
    source = OnnxModel.from_proto(chain_model(240, 120))
    required = {f"n{i}" for i in range(15, 240, 30)}
    oracle = GraphCheck(lambda g: required <= {n.name for n in live_nodes(g)})
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler=scheduler,
            collect_performance=True,
            max_candidate_check_calls=198,
        )
    ).run(source, oracle, tmp_path)
    _, cost = check_valid_artifact(reduced, report)
    assert cost.node_count <= max_nodes
    assert self_seconds(report) < 10.0
