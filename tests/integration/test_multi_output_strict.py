"""Regression tests for multi-output strict-signature attention-backward models.

Captures a 51-node, 5-output (3 required + 2 non-adjacent droppable) opset-18
graph with an ``Identity`` node on the shared softmax-backward trunk, three
dangling graph inputs, and no pre-populated intermediate ``value_info``.
"""

from __future__ import annotations

from threading import Event, Lock

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from onnx_reduce.config import CheckConfig, EngineConfig, ExecutionConfig, SearchConfig
from onnx_reduce.failure_check.contract import FailureCheckResult as F
from onnx_reduce.failure_check.runner import FailureCheckObservation
from onnx_reduce.model import OnnxModel
from onnx_reduce.runtime.engine import ReductionEngine

REQUIRED_OUTPUTS = ("q_grad", "k_grad", "main_grad")
SIGNATURE_REGEX = r"outputs_mismatch:\[q_grad,k_grad,main_grad\]"

# All 32 non-Identity core outputs required under the tight 3-output closure.
CORE_CLOSURE_VALUES = frozenset(
    {
        "n0",
        "n1",
        "n2",
        "n3",
        "n4",
        "n5",
        "n6",
        "n8",
        "n9",
        "n10",
        "n11",
        "n12",
        "n13",
        "n14",
        "n15",
        "q_grad",
        "n17",
        "n18",
        "n19",
        "n20",
        "n21",
        "n22",
        "n23",
        "n24",
        "k_grad",
        "n26",
        "n27",
        "n28",
        "n29",
        "n30",
        "n31",
        "main_grad",
    }
)


def _i64(name: str, values: list[int]) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(values, dtype=np.int64), name)


def attention_backward_multi_output_model() -> onnx.ModelProto:
    """51-node, 5-output attention-backward graph with 3 required and 2 extra outputs."""
    inputs = [
        helper.make_tensor_value_info("I0", TensorProto.FLOAT, [128, 4, 18, 24]),
        helper.make_tensor_value_info("I1", TensorProto.FLOAT, [128, 4, 18, 24]),
        helper.make_tensor_value_info("I2", TensorProto.FLOAT, [128, 4, 18, 24]),
        helper.make_tensor_value_info("I3", TensorProto.FLOAT, [128, 18, 96]),
        helper.make_tensor_value_info("I4", TensorProto.FLOAT, [96, 96]),
        helper.make_tensor_value_info("I5", TensorProto.FLOAT, [96, 96]),
        helper.make_tensor_value_info("I6", TensorProto.FLOAT, [512, 18, 24]),
        helper.make_tensor_value_info("I7", TensorProto.FLOAT, [512, 24, 18]),  # dangling
        helper.make_tensor_value_info("I8", TensorProto.FLOAT, [512, 18, 18]),
        helper.make_tensor_value_info("I9", TensorProto.FLOAT, [1, 96]),  # dangling
        helper.make_tensor_value_info("I10", TensorProto.FLOAT, [1, 96]),  # dangling
        helper.make_tensor_value_info("I11", TensorProto.FLOAT, [128, 18, 96]),
        helper.make_tensor_value_info("I12", TensorProto.FLOAT, [128, 4, 18, 24]),
        helper.make_tensor_value_info("I13", TensorProto.FLOAT, [96, 96]),
        helper.make_tensor_value_info("I14", TensorProto.FLOAT, [128, 18, 96]),
    ]
    initializers = [
        _i64("C0", [512, 24, 18]),
        _i64("C1", [512, 18, 24]),
        _i64("C2", [128, 4, 18, 24]),
        _i64("C3", [2304, 96]),
        _i64("C4", [2304, 96]),
        _i64("C5", [512, 18, 24]),
        _i64("C6", [128, 4, 18, 24]),
        _i64("C7", [2304, 96]),
        _i64("C8", [128, 18, 96]),
        _i64("C9", [128, 18, 96]),
        _i64("C10", [2304, 96]),
        _i64("C11", [2]),
        _i64("E0", [512, 18, 24]),
        _i64("E1", [128, 4, 18, 24]),
        _i64("E2", [2304, 96]),
        _i64("E3", [128, 18, 96]),
        _i64("E4", [2304, 96]),
        _i64("E5", [512, 18, 24]),
        _i64("E6", [128, 4, 18, 24]),
        _i64("E7", [2304, 96]),
        _i64("E8", [128, 18, 96]),
    ]
    nodes = [
        # Core 33 nodes (32 semantic closure + 1 redundant Identity n7)
        helper.make_node("Transpose", ["I2"], ["n0"]),
        helper.make_node("Reshape", ["n0", "C0"], ["n1"]),
        helper.make_node("MatMul", ["I6", "n1"], ["n2"]),
        helper.make_node("Mul", ["I8", "n2"], ["n3"]),
        helper.make_node("ReduceSum", ["n3", "C11"], ["n4"]),
        helper.make_node("Sub", ["n2", "n4"], ["n5"]),
        helper.make_node("Mul", ["I8", "n5"], ["n6"]),
        helper.make_node("Identity", ["n6"], ["n7"]),
        helper.make_node("Reshape", ["I1", "C1"], ["n8"]),
        helper.make_node("MatMul", ["n7", "n8"], ["n9"]),
        helper.make_node("Reshape", ["n9", "C2"], ["n10"]),
        helper.make_node("Transpose", ["n10"], ["n11"]),
        helper.make_node("Reshape", ["n11", "C3"], ["n12"]),
        helper.make_node("Transpose", ["n12"], ["n13"]),
        helper.make_node("Reshape", ["I3", "C4"], ["n14"]),
        helper.make_node("MatMul", ["n13", "n14"], ["n15"]),
        helper.make_node("Transpose", ["n15"], ["q_grad"]),
        helper.make_node("Transpose", ["n7"], ["n17"], perm=[0, 2, 1]),
        helper.make_node("Reshape", ["I0", "C5"], ["n18"]),
        helper.make_node("MatMul", ["n17", "n18"], ["n19"]),
        helper.make_node("Reshape", ["n19", "C6"], ["n20"]),
        helper.make_node("Transpose", ["n20"], ["n21"]),
        helper.make_node("Reshape", ["n21", "C7"], ["n22"]),
        helper.make_node("Transpose", ["n22"], ["n23"]),
        helper.make_node("MatMul", ["n23", "n14"], ["n24"]),
        helper.make_node("Transpose", ["n24"], ["k_grad"]),
        helper.make_node("MatMul", ["n12", "I4"], ["n26"]),
        helper.make_node("MatMul", ["n22", "I5"], ["n27"]),
        helper.make_node("Reshape", ["n26", "C8"], ["n28"]),
        helper.make_node("Reshape", ["n27", "C9"], ["n29"]),
        helper.make_node("Add", ["n28", "n29"], ["n30"]),
        helper.make_node("Add", ["n30", "I11"], ["n31"]),
        helper.make_node("Reshape", ["n31", "C10"], ["main_grad"]),
        # Two droppable output branches (18 nodes -> 51 total)
        helper.make_node("Reshape", ["I12", "E0"], ["a0"]),
        helper.make_node("MatMul", ["n7", "a0"], ["a1"]),
        helper.make_node("Reshape", ["a1", "E1"], ["a2"]),
        helper.make_node("Transpose", ["a2"], ["a3"]),
        helper.make_node("Reshape", ["a3", "E2"], ["a4"]),
        helper.make_node("MatMul", ["a4", "I13"], ["a5"]),
        helper.make_node("Reshape", ["a5", "E3"], ["a6"]),
        helper.make_node("Add", ["a6", "I14"], ["a7"]),
        helper.make_node("Reshape", ["a7", "E4"], ["extra_out_0"]),
        helper.make_node("Reshape", ["I12", "E5"], ["b0"]),
        helper.make_node("MatMul", ["n17", "b0"], ["b1"]),
        helper.make_node("Reshape", ["b1", "E6"], ["b2"]),
        helper.make_node("Transpose", ["b2"], ["b3"]),
        helper.make_node("Reshape", ["b3", "E7"], ["b4"]),
        helper.make_node("Transpose", ["b4"], ["b5"]),
        helper.make_node("MatMul", ["b5", "n14"], ["b6"]),
        helper.make_node("Transpose", ["b6"], ["b7"]),
        helper.make_node("Identity", ["b7"], ["extra_out_1"]),
    ]
    # Non-adjacent extra outputs (positions 0 and 3) prevent a single coarse half-drop.
    outputs = [
        helper.make_tensor_value_info("extra_out_0", TensorProto.FLOAT, [2304, 96]),
        helper.make_tensor_value_info("q_grad", TensorProto.FLOAT, [96, 96]),
        helper.make_tensor_value_info("k_grad", TensorProto.FLOAT, [96, 96]),
        helper.make_tensor_value_info("extra_out_1", TensorProto.FLOAT, [96, 96]),
        helper.make_tensor_value_info("main_grad", TensorProto.FLOAT, [2304, 96]),
    ]
    graph = helper.make_graph(nodes, "attention_backward_51", inputs, outputs, initializers)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


class StrictThreeOutputCheck:
    """Requires all 3 target outputs and the 32-node non-Identity core closure.

    Missing any required output returns rc=125 (inconclusive), mirroring a
    strict multi-output verifier. Redundant ``Identity`` nodes, dangling inputs,
    and the two extra output branches are not required.
    """

    def observe(self, path, cancel_event=None) -> FailureCheckObservation:
        graph = onnx.load(str(path)).graph
        out_names = {value.name for value in graph.output}
        if not set(REQUIRED_OUTPUTS).issubset(out_names):
            return FailureCheckObservation(F.INCONCLUSIVE, returncode=125)

        producers = {name: node for node in graph.node for name in node.output if name}

        def reachable_produced(root: str) -> set[str]:
            seen: set[str] = set()
            produced: set[str] = set()
            stack = [root]
            while stack:
                current = stack.pop()
                if current in seen:
                    continue
                seen.add(current)
                node = producers.get(current)
                if node is not None:
                    produced.add(current)
                    stack.extend(name for name in node.input if name)
            return produced

        q_vals = reachable_produced("q_grad")
        k_vals = reachable_produced("k_grad")
        m_vals = reachable_produced("main_grad")
        all_live = q_vals | k_vals | m_vals

        if (
            CORE_CLOSURE_VALUES.issubset(all_live)
            and "n6" in q_vals
            and "n6" in k_vals
            and "n6" in m_vals
        ):
            return FailureCheckObservation(
                F.INTERESTING,
                returncode=1,
                stdout="outputs_mismatch:[q_grad,k_grad,main_grad]\n",
            )
        return FailureCheckObservation(F.NOT_INTERESTING, returncode=0)


@pytest.mark.parametrize("scheduler", ["legacy", "staged"])
def test_strict_multi_output_reduces_to_minimal_closure(tmp_path, scheduler):
    """Ensure the 51-node strict 3-output model always reduces to its 32-node minimum."""
    model = OnnxModel.from_proto(attention_backward_multi_output_model())
    cfg = EngineConfig(
        search=SearchConfig(
            scheduler=scheduler, goal="fast" if scheduler == "staged" else None, combination_limit=0
        ),
        checking=CheckConfig(validation_mode="strict", signature_regex=SIGNATURE_REGEX),
    )
    reduced, report = ReductionEngine(config=cfg).run(model, StrictThreeOutputCheck(), tmp_path)

    assert reduced.validate("strict").valid
    assert reduced.output_names == REQUIRED_OUTPUTS
    assert reduced.node_count == 32
    assert all(node.op_type != "Identity" for node in reduced.candidate_snapshot().graph.node)
    assert reduced.unused_input_names() == ()
    assert reduced.unused_initializer_names() == ()
    assert report.artifact_recheck["outcome"] == "interesting"


def test_strict_multi_output_reaches_compact_3out_within_budget(tmp_path):
    """Tight-budget gate: drops extra outputs, Identity, and avoids invalid bypasses."""
    model = OnnxModel.from_proto(attention_backward_multi_output_model())
    cfg = EngineConfig(
        search=SearchConfig(scheduler="staged", goal="complete"),
        execution=ExecutionConfig(max_candidate_check_calls=180),
        checking=CheckConfig(validation_mode="strict", signature_regex=SIGNATURE_REGEX),
    )
    reduced, report = ReductionEngine(config=cfg).run(model, StrictThreeOutputCheck(), tmp_path)

    assert reduced.validate("strict").valid
    assert reduced.output_names == REQUIRED_OUTPUTS
    assert reduced.node_count <= 33
    assert all(node.op_type != "Identity" for node in reduced.candidate_snapshot().graph.node)
    assert reduced.unused_input_names() == ()
    assert report.pass_stats["bypass_nodes"].invalid == 0


def test_staged_check_workers_overlap_during_coarse_stage(tmp_path):
    """Deterministic overlap check: check_workers>1 must run coarse checks concurrently."""
    model = OnnxModel.from_proto(attention_backward_multi_output_model())
    lock = Lock()
    overlapped = Event()
    active = 0
    max_active = 0

    class OverlapProbe:
        def observe(self, path, cancel_event=None) -> FailureCheckObservation:
            nonlocal active, max_active
            if "candidates" in str(path):
                with lock:
                    active += 1
                    if active > max_active:
                        max_active = active
                    current = active
                try:
                    if current >= 2:
                        overlapped.set()
                    else:
                        overlapped.wait(0.2)
                finally:
                    with lock:
                        active -= 1
                return FailureCheckObservation(F.NOT_INTERESTING, returncode=0)
            return FailureCheckObservation(
                F.INTERESTING,
                returncode=1,
                stdout="outputs_mismatch:[q_grad,k_grad,main_grad]\n",
            )

    cfg = EngineConfig(
        search=SearchConfig(scheduler="staged", goal="fast"),
        execution=ExecutionConfig(check_workers=4, max_candidate_check_calls=4),
        checking=CheckConfig(validation_mode="strict", signature_regex=SIGNATURE_REGEX),
    )
    ReductionEngine(config=cfg).run(model, OverlapProbe(), tmp_path)
    assert max_active >= 2, f"staged coarse checks ran serially (max_active={max_active})"


def test_drop_outputs_coarse_includes_bounded_singletons_only_for_small_multi_output():
    from onnx_reduce.passes.drop_outputs import DropOutputsPass

    small = OnnxModel.from_proto(attention_backward_multi_output_model())
    coarse_small = list(DropOutputsPass().generate_stage(small, "coarse"))
    fine_small = list(DropOutputsPass().generate_stage(small, "fine"))
    assert any(len(c.edits[0].names) == 1 for c in coarse_small)
    assert fine_small == []

    # Large multi-output (>8) stays coarse-only in coarse stage (no O(N) singleton scan).
    large_outs = [helper.make_tensor_value_info(f"y{i}", TensorProto.FLOAT, [1]) for i in range(10)]
    large_nodes = [helper.make_node("Identity", ["x"], [f"y{i}"]) for i in range(10)]
    large_proto = helper.make_model(
        helper.make_graph(
            large_nodes,
            "ten_outputs",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            large_outs,
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    coarse_large = list(
        DropOutputsPass().generate_stage(OnnxModel.from_proto(large_proto), "coarse")
    )
    assert all(len(c.edits[0].names) >= 2 for c in coarse_large)


def test_bypass_sites_skips_untyped_shape_changing_ops():
    from onnx_reduce.passes.candidates import bypass_sites

    proto = attention_backward_multi_output_model()
    sites = bypass_sites(proto)
    ops = {proto.graph.node[i].op_type for i, _ in sites}
    assert ops.isdisjoint({"Reshape", "Transpose", "MatMul", "ReduceSum"})
    assert "Identity" in ops
