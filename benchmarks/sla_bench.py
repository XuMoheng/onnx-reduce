"""Synthetic and realistic ONNX SLA gates and optional real persistent-worker measurements.

Projections assume ideal worker utilization. Anytime SLA measures accounted checks
to first reach the target node ceiling (<= 5 nodes for reducible cases); Complete SLA
measures full fixed-point convergence. The hard gate exits 1 on any failing row.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import nullcontext
from itertools import product
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from onnx_reduce.engine import EngineConfig, ReductionEngine
from onnx_reduce.failure_check.contract import FailureCheckResult as F
from onnx_reduce.failure_check.contract import make_failure_check_config
from onnx_reduce.failure_check.runner import FailureCheckObservation
from onnx_reduce.failure_check.worker import PersistentWorkerRunner
from onnx_reduce.model import OnnxModel

# Expected recursive nodes, tensor elements, initializers, inputs, outputs and attributes.
METRICS = ("node_count", "tensor_elements", "initializer_count", "input_count", "output_count")
REDUCIBLE_NODE_LIMIT = 5
SELF_SECONDS_LIMIT = 10.0

CASES = {
    "single": (1500, (1, 1, 0, 1, 1, 0), 16),
    "double": (300, (2, 1, 0, 1, 1, 0), 120),
    "residual": (200, (3, 1, 0, 1, 1, 0), 32),
    "shape": (500, (1, 6, 1, 1, 1, 0), 32),
    "cleanup": (201, (1, 1, 0, 1, 1, 0), 40),
    "large-weight": (1, (1, 1, 0, 1, 1, 0), 25),
    "locked": (200, (200, 1, 0, 1, 1, 0), 600),
}

# Realistic scaled topologies (200~1000 nodes); None entries skip exact non-node metric matching.
REALISTIC_CASES = {
    "transformer": (200, (4, 4, 2, 1, 1, 0), 32),
    "realistic-dag": (221, (4, None, None, None, None, None), 62),
    "realistic-dag-large": (815, (4, None, None, None, None, None), 62),
    "active-weights": (200, (2, None, None, None, None, None), 62),
    "dynamic-unannotated": (242, (2, None, None, None, None, None), 62),
    "large-control-flow": (231, (3, None, None, None, None, None), 62),
    "large-loop": (232, (2, None, None, None, None, None), 62),
    "large-scan": (232, (2, None, None, None, None, None), 62),
    "noisy-multi-output": (222, (2, None, None, None, None, None), 62),
}

ALL_CASES = {**CASES, **REALISTIC_CASES}

CASE_EXTRA_CONFIG = {
    "noisy-multi-output": {"signature_regex": r"err_sig:([A-Z0-9_]+)"},
}

SCHEDULER_PROFILES = {
    "legacy": ("legacy", None),
    "stateful": ("stateful", None),
    "staged": ("staged", "complete"),
    "staged-fast": ("staged", "fast"),
}

# Curated fast, deterministic CI gate matrix:
# (case, scheduler_label) -> (max_first_le5_calls, max_total_calls) at check_workers=1.
CI_GATE_CALL_CAPS = {
    ("single", "legacy"): (4, 16),
    ("single", "staged-fast"): (4, 16),
    ("double", "legacy"): (14, 24),
    ("double", "staged-fast"): (12, 24),
    ("double", "staged"): (12, 24),
    ("residual", "legacy"): (4, 32),
    ("residual", "staged-fast"): (4, 32),
    ("shape", "legacy"): (10, 22),
    ("shape", "staged-fast"): (10, 22),
    ("cleanup", "legacy"): (4, 12),
    ("large-weight", "legacy"): (4, 8),
    ("transformer", "legacy"): (4, 32),
    ("transformer", "staged-fast"): (4, 32),
    ("realistic-dag", "legacy"): (10, 62),
    ("realistic-dag", "staged-fast"): (10, 62),
    ("realistic-dag-large", "legacy"): (12, 62),
    ("realistic-dag-large", "staged-fast"): (12, 62),
    ("active-weights", "legacy"): (8, 30),
    ("active-weights", "staged-fast"): (8, 32),
    ("dynamic-unannotated", "legacy"): (16, 30),
    ("dynamic-unannotated", "staged-fast"): (16, 32),
    ("large-control-flow", "legacy"): (10, 12),
    ("large-control-flow", "staged-fast"): (6, 12),
    ("large-loop", "legacy"): (14, 20),
    ("large-loop", "staged-fast"): (8, 18),
    ("large-scan", "legacy"): (10, 14),
    ("large-scan", "staged-fast"): (8, 14),
    ("noisy-multi-output", "legacy"): (20, 62),
    ("noisy-multi-output", "staged-fast"): (16, 62),
}
CI_GATE_MATRIX = tuple(CI_GATE_CALL_CAPS)


def _live_nodes(graph):
    producers = {out: node for node in graph.node for out in node.output if out}
    pending = [v.name for v in graph.output]
    seen = set()
    while pending:
        name = pending.pop()
        if name in producers and name not in seen:
            seen.add(name)
            node = producers[name]
            yield node
            pending.extend(node.input)


def _has_connected_chain(graph, op_chain):
    producers = {out: node for node in _live_nodes(graph) for out in node.output if out}
    for leaf in producers.values():
        node = leaf
        for op in reversed(op_chain):
            if node is None or node.op_type != op:
                break
            node = producers.get(node.input[0]) if node.input else None
        else:
            return True
    return False


def _make_transformer_model():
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
        [h.make_tensor_value_info("x", T.FLOAT, [1, 1])],
        [h.make_tensor_value_info("y", T.FLOAT, [1, 1])],
        weights,
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])


def _make_realistic_dag_model(blocks=24):
    nodes = []
    weights = [
        nh.from_array(np.ones((2, 2, 1, 1), dtype=np.float32), "conv_w"),
        nh.from_array(np.ones((4, 4), dtype=np.float32), "mm_w"),
        nh.from_array(np.array([1, 4, 4, 4], dtype=np.int64), "blk_shape"),
        nh.from_array(np.array([2, 2], dtype=np.int64), "split_sizes"),
        nh.from_array(np.ones((4, 4), dtype=np.float32), "wit_w"),
        nh.from_array(np.array([1, 4, 16], dtype=np.int64), "wit_shape"),
        nh.from_array(np.array([2], dtype=np.int64), "red_axes"),
    ]
    cur = "x"
    for i in range(blocks):
        if i == blocks // 2:
            nodes.extend(
                [
                    h.make_node("Transpose", [cur], ["wit_t"], perm=[0, 1, 3, 2]),
                    h.make_node("MatMul", ["wit_t", "wit_w"], ["wit_m"]),
                    h.make_node("Reshape", ["wit_m", "wit_shape"], ["wit_r"]),
                    h.make_node("ReduceSum", ["wit_r", "red_axes"], ["wit_sum"], keepdims=1),
                    h.make_node("Add", [cur, "wit_sum"], [f"wit_merge_{i}"]),
                ]
            )
            cur = f"wit_merge_{i}"
        s0, s1 = f"b{i}_s0", f"b{i}_s1"
        nodes.append(h.make_node("Split", [cur, "split_sizes"], [s0, s1], axis=1))
        c0, r0 = f"b{i}_conv", f"b{i}_relu"
        nodes.append(h.make_node("Conv", [s0, "conv_w"], [c0]))
        nodes.append(h.make_node("Relu", [c0], [r0]))
        t0, m0, t1 = f"b{i}_t0", f"b{i}_mm", f"b{i}_t1"
        nodes.append(h.make_node("Transpose", [s1], [t0], perm=[0, 1, 3, 2]))
        nodes.append(h.make_node("MatMul", [t0, "mm_w"], [m0]))
        nodes.append(h.make_node("Transpose", [m0], [t1], perm=[0, 1, 3, 2]))
        cat, rsh, add_out = f"b{i}_cat", f"b{i}_rsh", f"b{i}_out"
        nodes.append(h.make_node("Concat", [r0, t1], [cat], axis=1))
        nodes.append(h.make_node("Reshape", [cat, "blk_shape"], [rsh]))
        nodes.append(h.make_node("Add", [cur, rsh], [add_out]))
        cur = add_out
    proto = h.make_model(
        h.make_graph(
            nodes,
            "realistic_dag",
            [h.make_tensor_value_info("x", T.FLOAT, [1, 4, 4, 4])],
            [h.make_tensor_value_info(cur, T.FLOAT, [1, 4, 4, 4])],
            weights,
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )
    return onnx.shape_inference.infer_shapes(proto)


def _make_active_weights_model(num_layers=100):
    nodes = []
    weights = []
    raw_weight = bytes(256 * 256 * 4)  # 256 KiB per active MatMul (~25 MiB total)
    cur = "x"
    for i in range(num_layers):
        wname = f"W{i}"
        weights.append(h.make_tensor(wname, T.FLOAT, [256, 256], raw_weight, raw=True))
        m_out, r_out = f"m{i}", f"r{i}"
        nodes.append(h.make_node("MatMul", [cur, wname], [m_out]))
        op = "Sigmoid" if i == num_layers // 2 else "Relu"
        nodes.append(h.make_node(op, [m_out], [r_out]))
        cur = r_out
    return h.make_model(
        h.make_graph(
            nodes,
            "active_heavy_weights",
            [h.make_tensor_value_info("x", T.FLOAT, [1, 256])],
            [h.make_tensor_value_info(cur, T.FLOAT, [1, 256])],
            weights,
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )


def _make_dynamic_unannotated_model(layers=80):
    nodes = []
    weights = [
        nh.from_array(np.ones((16,), dtype=np.float32), "ln_scale"),
        nh.from_array(np.ones((16, 16), dtype=np.float32), "proj_w"),
    ]
    cur = "x"
    for i in range(layers):
        if i == layers // 2:
            nodes.append(h.make_node("Erf", [cur], ["wit_erf"]))
            nodes.append(h.make_node("Mul", [cur, "wit_erf"], ["wit_mul"]))
            cur = "wit_mul"
        ln, mm, add = f"ln{i}", f"mm{i}", f"add{i}"
        nodes.append(h.make_node("LayerNormalization", [cur, "ln_scale"], [ln]))
        nodes.append(h.make_node("MatMul", [ln, "proj_w"], [mm]))
        nodes.append(h.make_node("Add", [cur, mm], [add]))
        cur = add
    return h.make_model(
        h.make_graph(
            nodes,
            "dynamic_unannotated",
            [h.make_tensor_value_info("x", T.FLOAT, ["batch", "seq", 16])],
            [h.make_tensor_value_info(cur, T.FLOAT, ["batch", "seq", 16])],
            weights,
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )


def _make_large_control_flow_model(branch_len=100, outer_prefix=20):
    def make_branch(prefix, length):
        bnodes = []
        cur = "b_in"
        for i in range(length):
            op = "Sigmoid" if i == length // 2 else "Neg"
            out = f"{prefix}_out" if i == length - 1 else f"{prefix}_{i}"
            bnodes.append(h.make_node(op, [cur], [out]))
            cur = out
        return h.make_graph(
            bnodes,
            f"{prefix}_graph",
            [],
            [h.make_tensor_value_info(cur, T.FLOAT, [2, 2])],
        )

    nodes = []
    cur = "x"
    for i in range(outer_prefix):
        nxt = "b_in" if i == outer_prefix - 1 else f"pre_{i}"
        nodes.append(h.make_node("Relu", [cur], [nxt]))
        cur = nxt
    nodes.append(
        h.make_node(
            "If",
            ["cond"],
            ["if_out"],
            then_branch=make_branch("then", branch_len),
            else_branch=make_branch("else", branch_len),
        )
    )
    cur = "if_out"
    for i in range(10):
        nxt = "y" if i == 9 else f"post_{i}"
        nodes.append(h.make_node("Relu", [cur], [nxt]))
        cur = nxt
    return h.make_model(
        h.make_graph(
            nodes,
            "large_control_flow",
            [
                h.make_tensor_value_info("x", T.FLOAT, [2, 2]),
                h.make_tensor_value_info("cond", T.BOOL, []),
            ],
            [h.make_tensor_value_info("y", T.FLOAT, [2, 2])],
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )


def _make_large_loop_model(body_len=200, outer_len=15):
    bnodes = [h.make_node("Identity", ["cond_in"], ["cond_out"])]
    cur = "state"
    for i in range(body_len):
        op = "Sigmoid" if i == body_len // 2 else "Neg"
        out = "state_out" if i == body_len - 1 else f"b_{i}"
        bnodes.append(h.make_node(op, [cur], [out]))
        cur = out
    body = h.make_graph(
        bnodes,
        "loop_body",
        [
            h.make_tensor_value_info("iter", T.INT64, []),
            h.make_tensor_value_info("cond_in", T.BOOL, []),
            h.make_tensor_value_info("state", T.FLOAT, [2, 2]),
        ],
        [
            h.make_tensor_value_info("cond_out", T.BOOL, []),
            h.make_tensor_value_info("state_out", T.FLOAT, [2, 2]),
        ],
    )
    nodes = []
    cur = "x"
    for i in range(outer_len):
        nxt = "loop_in" if i == outer_len - 1 else f"pre_{i}"
        nodes.append(h.make_node("Relu", [cur], [nxt]))
        cur = nxt
    nodes.append(h.make_node("Loop", ["trip", "cond", "loop_in"], ["loop_out"], body=body))
    cur = "loop_out"
    for i in range(outer_len):
        nxt = "y" if i == outer_len - 1 else f"post_{i}"
        nodes.append(h.make_node("Relu", [cur], [nxt]))
        cur = nxt
    return h.make_model(
        h.make_graph(
            nodes,
            "large_loop",
            [
                h.make_tensor_value_info("trip", T.INT64, []),
                h.make_tensor_value_info("cond", T.BOOL, []),
                h.make_tensor_value_info("x", T.FLOAT, [2, 2]),
            ],
            [h.make_tensor_value_info("y", T.FLOAT, [2, 2])],
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )


def _make_large_scan_model(body_len=200, outer_len=15):
    bnodes = [h.make_node("Identity", ["state"], ["state_out"])]
    cur = "item"
    for i in range(body_len):
        op = "Sigmoid" if i == body_len // 2 else "Neg"
        out = "out" if i == body_len - 1 else f"s_{i}"
        bnodes.append(h.make_node(op, [cur], [out]))
        cur = out
    body = h.make_graph(
        bnodes,
        "scan_body",
        [
            h.make_tensor_value_info("state", T.FLOAT, [2, 2]),
            h.make_tensor_value_info("item", T.FLOAT, [2, 2]),
        ],
        [
            h.make_tensor_value_info("state_out", T.FLOAT, [2, 2]),
            h.make_tensor_value_info("out", T.FLOAT, [2, 2]),
        ],
    )
    nodes = []
    cur = "items"
    for i in range(outer_len):
        nxt = "scan_in" if i == outer_len - 1 else f"pre_{i}"
        nodes.append(h.make_node("Relu", [cur], [nxt]))
        cur = nxt
    nodes.append(
        h.make_node(
            "Scan", ["initial", "scan_in"], ["last", "scan_out"], body=body, num_scan_inputs=1
        )
    )
    cur = "scan_out"
    for i in range(outer_len):
        nxt = "y" if i == outer_len - 1 else f"post_{i}"
        nodes.append(h.make_node("Relu", [cur], [nxt]))
        cur = nxt
    return h.make_model(
        h.make_graph(
            nodes,
            "large_scan",
            [
                h.make_tensor_value_info("initial", T.FLOAT, [2, 2]),
                h.make_tensor_value_info("items", T.FLOAT, [3, 2, 2]),
            ],
            [
                h.make_tensor_value_info("last", T.FLOAT, [2, 2]),
                h.make_tensor_value_info("y", T.FLOAT, [3, 2, 2]),
            ],
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )


def _make_noisy_multi_output_model(aux_branches=5, branch_len=36, trunk_len=40):
    nodes = []
    weights = [nh.from_array(np.ones((2, 2), dtype=np.float32), "bias")]
    cur = "x"
    for i in range(trunk_len):
        if i == trunk_len // 2:
            nodes.append(h.make_node("Softplus", [cur], ["wit_sp"]))
            nodes.append(h.make_node("Tanh", ["wit_sp"], ["wit_th"]))
            cur = "wit_th"
        nxt = "target_out" if i == trunk_len - 1 else f"tr_{i}"
        op = "Add" if i % 2 == 0 else "Relu"
        inps = [cur, "bias"] if op == "Add" else [cur]
        nodes.append(h.make_node(op, inps, [nxt]))
        cur = nxt
    outputs = [h.make_tensor_value_info("target_out", T.FLOAT, [2, 2])]
    for b in range(aux_branches):
        bcur = "x" if b % 2 == 0 else "wit_th"
        for j in range(branch_len):
            nxt = f"aux_{b}" if j == branch_len - 1 else f"aux_{b}_{j}"
            nodes.append(h.make_node("Neg" if j % 2 == 0 else "Relu", [bcur], [nxt]))
            bcur = nxt
        outputs.append(h.make_tensor_value_info(f"aux_{b}", T.FLOAT, [2, 2]))
    proto = h.make_model(
        h.make_graph(
            nodes,
            "noisy_multi_output",
            [h.make_tensor_value_info("x", T.FLOAT, [2, 2])],
            outputs,
            weights,
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )
    return onnx.shape_inference.infer_shapes(proto)


def make_model(case):
    if case == "transformer":
        return _make_transformer_model()
    if case == "realistic-dag":
        return _make_realistic_dag_model()
    if case == "realistic-dag-large":
        return _make_realistic_dag_model(blocks=90)
    if case == "active-weights":
        return _make_active_weights_model()
    if case == "dynamic-unannotated":
        return _make_dynamic_unannotated_model()
    if case == "large-control-flow":
        return _make_large_control_flow_model()
    if case == "large-loop":
        return _make_large_loop_model()
    if case == "large-scan":
        return _make_large_scan_model()
    if case == "noisy-multi-output":
        return _make_noisy_multi_output_model()

    size = CASES[case][0]
    shape = (2, 2) if case == "shape" else (1,)
    nodes, weights = [], []

    def add(op, inputs, output, **attrs):
        nodes.append(h.make_node(op, inputs, [output], name=output, **attrs))
        return output

    current = "x"
    while len(nodes) < size:
        i = len(nodes)
        if case == "residual" and i == size // 2:
            side = add("Relu", [current], "side")
            other = add("Sigmoid", [current], "other")
            current = add("Add", [side, other], "merge")
        elif case == "shape" and i == size // 2:
            dims = add("Shape", [current], "dims")
            first = add("Gather", [dims, "index"], "first")
            target = add("Concat", [first, "width"], "target", axis=0)
            current = add("Reshape", [current, target], "reshaped")
            weights.extend(
                h.make_tensor(n, T.INT64, [1], [v]) for n, v in [("index", 0), ("width", 2)]
            )
        elif case == "cleanup" and i != size // 2:
            current = add("Elu", [current], f"v{i}", alpha=1.0)
        else:
            op = "Identity"
            if case in {"single", "cleanup", "large-weight"} and i == size // 2:
                op = "Relu"
            if case == "double":
                op = {size // 4: "Relu", 3 * size // 4: "Sigmoid"}.get(i, op)
            current = add(op, [current], f"v{i}")
    if case == "cleanup":
        weights.extend(h.make_tensor(f"w{i}", T.FLOAT, [1], [1.0]) for i in range(500))
    if case == "large-weight":
        weights.append(h.make_tensor("big", T.UINT8, [50 << 20], bytes(50 << 20), raw=True))
    x, y = (h.make_tensor_value_info(n, T.FLOAT, shape) for n in ("x", current))
    return h.make_model(
        h.make_graph(nodes, case, [x], [y], weights), opset_imports=[h.make_opsetid("", 17)]
    )


def observe_case(case, path) -> FailureCheckObservation:
    proto = onnx.load(str(path))
    graph = proto.graph
    if case == "noisy-multi-output":
        out_names = {v.name for v in graph.output}
        if "target_out" not in out_names:
            return FailureCheckObservation(F.INCONCLUSIVE, returncode=125)
        producers = {out: node for node in _live_nodes(graph) for out in node.output if out}
        pending = ["target_out"]
        seen = set()
        while pending:
            cur = pending.pop()
            if cur in seen or cur not in producers:
                continue
            seen.add(cur)
            pending.extend(producers[cur].input)
        target_nodes = [producers[name] for name in seen]
        has_witness = any(
            node.op_type == "Tanh"
            and node.input
            and producers.get(node.input[0]) is not None
            and producers[node.input[0]].op_type == "Softplus"
            for node in target_nodes
        )
        if has_witness:
            return FailureCheckObservation(
                F.INTERESTING, returncode=1, stdout="err_sig:SOFTPLUS_TANH_BUG\n"
            )
        if any(node.op_type == "Softplus" for node in target_nodes):
            return FailureCheckObservation(
                F.INTERESTING, returncode=1, stdout="err_sig:UNRELATED_SOFTPLUS_ONLY\n"
            )
        return FailureCheckObservation(F.NOT_INTERESTING, returncode=0)

    hit = reproduces(case, path)
    return FailureCheckObservation(F.INTERESTING if hit else F.NOT_INTERESTING, returncode=int(hit))


def reproduces(case, path):
    proto = onnx.load(str(path))
    graph = proto.graph
    if case == "locked":
        return len(graph.node) == CASES[case][0]
    if case in {"transformer", "realistic-dag", "realistic-dag-large"}:
        return _has_connected_chain(graph, ("Transpose", "MatMul", "Reshape", "ReduceSum"))
    if case == "active-weights":
        return _has_connected_chain(graph, ("MatMul", "Sigmoid"))
    if case == "dynamic-unannotated":
        producers = {out: node for node in _live_nodes(graph) for out in node.output if out}
        return any(
            node.op_type == "Mul"
            and any(
                producers.get(inp) is not None and producers[inp].op_type == "Erf"
                for inp in node.input
            )
            for node in producers.values()
        )
    if case == "large-control-flow":
        if_node = next((node for node in _live_nodes(graph) if node.op_type == "If"), None)
        if if_node is None:
            return False
        for attr in if_node.attribute:
            if attr.name in {"then_branch", "else_branch"} and not any(
                node.op_type == "Sigmoid" for node in _live_nodes(attr.g)
            ):
                return False
        return True
    if case in {"large-loop", "large-scan"}:
        op_type = "Loop" if case == "large-loop" else "Scan"
        cf_node = next((node for node in _live_nodes(graph) if node.op_type == op_type), None)
        if cf_node is None:
            return False
        body = next((attr.g for attr in cf_node.attribute if attr.name == "body"), None)
        return body is not None and any(node.op_type == "Sigmoid" for node in _live_nodes(body))
    if case == "noisy-multi-output":
        obs = observe_case(case, path)
        return obs.outcome == F.INTERESTING and "SOFTPLUS_TANH_BUG" in obs.stdout

    producers = {out: node for node in graph.node for out in node.output}
    pending = [v.name for v in graph.output]
    live = set()
    while pending:
        name = pending.pop()
        if name in producers and name not in live:
            live.add(name)
            pending.extend(producers[name].input)
    ops = {producers[name].op_type for name in live}
    if case == "double":
        return {"Relu", "Sigmoid"} <= ops
    if case == "residual":
        return any(
            producers[n].op_type == "Add"
            and all(v in producers for v in producers[n].input)
            and {producers[v].op_type for v in producers[n].input} == {"Relu", "Sigmoid"}
            for n in live
        )
    if case == "shape":
        reshape = next((producers[n] for n in live if producers[n].op_type == "Reshape"), None)
        if reshape is None or reshape.input[1] in {v.name for v in graph.input}:
            return False
        feeds = {
            v.name: np.ones([d.dim_value for d in v.type.tensor_type.shape.dim], np.float32)
            for v in graph.input
        }
        try:
            values = ReferenceEvaluator(proto).run(None, feeds, intermediate=True)
        except (TypeError, ValueError, RuntimeError):
            return False
        return tuple(values[reshape.input[1]]) == values[reshape.output[0]].shape == (2, 2)
    return "Relu" in ops


def synthetic_check(case):
    if case == "noisy-multi-output":
        return SimpleNamespace(
            run=lambda path: observe_case(case, path).outcome,
            observe=lambda path, cancel_event=None: observe_case(case, path),
        )
    return SimpleNamespace(
        run=lambda path: F.INTERESTING if reproduces(case, path) else F.NOT_INTERESTING
    )


def _matches_minimum(actual, expected):
    return all(exp is None or act == exp for act, exp in zip(actual, expected, strict=True))


def measure_case(case, scheduler_label, args, directory):
    _, minimum, cap = ALL_CASES[case]
    scheduler, goal = SCHEDULER_PROFILES[scheduler_label]
    source = OnnxModel(make_model(case))
    runner = nullcontext(synthetic_check(case))
    if args.real_worker:
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", case]
        worker_config = make_failure_check_config(
            command,
            timeout_seconds=10,
            crash_is_interesting=False,
            timeout_is_interesting=False,
            persistent_worker=True,
        )
        runner = PersistentWorkerRunner(worker_config)
    extra = CASE_EXTRA_CONFIG.get(case, {})
    call_budget = (cap - 2) * args.check_workers if args.ci_gate else cap - 2
    config = EngineConfig(
        scheduler=scheduler,
        goal=goal,
        check_workers=args.check_workers,
        collect_performance=True,
        cleanup_rejected_candidates=True,
        max_candidate_check_calls=call_budget,
        **extra,
    )
    started = perf_counter()
    with runner as check:
        reduced, report = ReductionEngine(config=config).run(source, check, directory)
    wall = perf_counter() - started
    payload = report.to_dict()
    external = payload["performance"]["stages"]["external_check"]["exclusive_seconds"]
    # Parallel stage times are summed across workers, so wall subtraction is an estimate.
    self_seconds = max(0.0, wall - external / args.check_workers)
    cost_metrics = itemgetter(*METRICS)
    attrs = sum(len(n.attribute) for n in reduced.candidate_snapshot().graph.node)
    actual = (*cost_metrics(payload["final"]), attrs)
    smallest = _matches_minimum(actual, minimum)
    node_limit = minimum[0] if case == "locked" else REDUCIBLE_NODE_LIMIT
    costs = [p for p in payload["performance"]["progress"] if p["stage"] != "final"]
    min_hits = (
        p["failure_check_calls"]
        for p in costs
        if _matches_minimum(cost_metrics(p["cost"]), minimum[:-1])
    )
    le5_hits = (p["failure_check_calls"] for p in costs if p["cost"]["node_count"] <= node_limit)
    first_min_calls = next(min_hits, None) if smallest else None
    if payload["original"]["node_count"] <= node_limit and case != "locked":
        first_le5_calls = first_min_calls
    else:
        first_le5_calls = next(le5_hits, None) if actual[0] <= node_limit else None

    artifact, calls = report.artifact_recheck, report.failure_check_calls
    minimality = report.minimality["status"]
    artifact_ok = (
        reduced.validate("strict").valid
        and artifact["outcome"] == "interesting"
        and artifact["read_back_validated"]
        and not artifact["cache_hit"]
    )
    size_ok = (
        smallest if payload["original"]["node_count"] <= node_limit else actual[0] <= node_limit
    )
    anytime_ok = artifact_ok and size_ok and first_le5_calls is not None
    complete_ok = (
        artifact_ok
        and smallest
        and minimality == "pass_fixed_point"
        and report.stop_reason == "fixed_point"
        and calls <= call_budget + 2
    )
    anytime_projections = {
        s: (self_seconds + first_le5_calls * s / args.check_workers) if anytime_ok else None
        for s in args.assumptions
    }
    complete_projections = {
        s: self_seconds + calls * s / args.check_workers for s in args.assumptions
    }
    gate_assumptions = tuple(s for s in args.assumptions if s <= args.gate_check_seconds)
    if not gate_assumptions:
        gate_assumptions = (args.gate_check_seconds,)
    anytime_worst = (
        max(
            *(self_seconds + first_le5_calls * s / args.check_workers for s in gate_assumptions),
            wall if args.real_worker else 0.0,
        )
        if anytime_ok
        else math.inf
    )
    complete_worst = max(
        *(self_seconds + calls * s / args.check_workers for s in gate_assumptions),
        wall if args.real_worker else 0.0,
    )
    self_ok = self_seconds < SELF_SECONDS_LIMIT
    raw_caps = CI_GATE_CALL_CAPS.get((case, scheduler_label))
    if raw_caps is not None:
        worker_scale = args.check_workers if args.ci_gate and args.check_workers > 1 else 1
        max_first_le5_calls = raw_caps[0] * (3 if worker_scale > 1 else 1)
        max_total_calls = raw_caps[1] * worker_scale
        calls_gate_ok = (
            anytime_ok and first_le5_calls <= max_first_le5_calls and calls <= max_total_calls
        )
    else:
        max_first_le5_calls = None
        max_total_calls = cap
        calls_gate_ok = anytime_ok and calls <= cap
    return {
        "case": case,
        "scheduler": scheduler_label,
        "original": payload["original"],
        "final": payload["final"],
        "expected": minimum,
        "actual": actual,
        "node_limit": node_limit,
        "first_min_calls": first_min_calls,
        "first_le5_calls": first_le5_calls,
        "max_first_le5_calls": max_first_le5_calls,
        "total_calls": calls,
        "max_total_calls": max_total_calls,
        "calls_gate_ok": calls_gate_ok,
        "self_seconds": self_seconds,
        "wall_seconds": wall,
        "anytime_projected_seconds": anytime_projections,
        "complete_projected_seconds": complete_projections,
        "projected_seconds": complete_projections,
        "stop_reason": report.stop_reason,
        "minimality": minimality,
        "minimum_ok": smallest,
        "anytime_ok": anytime_ok,
        "anytime_sla_target": anytime_ok and self_ok and anytime_worst <= args.target_seconds,
        "anytime_sla_limit": anytime_ok and self_ok and anytime_worst <= args.limit_seconds,
        "complete_sla_target": complete_ok and self_ok and complete_worst <= args.target_seconds,
        "complete_sla_limit": complete_ok and self_ok and complete_worst <= args.limit_seconds,
        "sla_target": complete_ok and complete_worst <= args.target_seconds,
        "sla_limit": complete_ok and complete_worst <= args.limit_seconds,
        "prepared": self_ok if source.node_count >= 200 else True,
    }


def _fmt_projections(values):
    return " ".join(f"{v:6.2f}" if v is not None else "     -" for v in values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedulers", default="legacy,stateful,staged")
    parser.add_argument(
        "--cases",
        default="classic",
        help="classic, realistic, all, or comma-separated case names",
    )
    parser.add_argument(
        "--ci-gate",
        action="store_true",
        help="Run the deterministic CI Anytime SLA gate (<=5 nodes, <=120s/300s)",
    )
    parser.add_argument("--check-workers", type=int, choices=(1, 4), default=1)
    parser.add_argument(
        "--assumed-check-seconds",
        dest="assumptions",
        type=lambda s: tuple(map(float, s.split(","))),
        default="1.0,2.0,5.0,10.0",
    )
    parser.add_argument(
        "--gate-check-seconds",
        type=float,
        default=2.0,
        help="Check duration used to enforce target/limit SLA seconds alongside call caps",
    )
    parser.add_argument("--target-seconds", type=float, default=120)
    parser.add_argument("--limit-seconds", type=float, default=300)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--real-worker", action="store_true")
    parser.add_argument("--worker", choices=tuple(ALL_CASES), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        for line in sys.stdin:
            obs = observe_case(args.worker, json.loads(line)["model"])
            payload = {"returncode": obs.returncode}
            if obs.stdout:
                payload["stdout"] = obs.stdout
            print(json.dumps(payload), flush=True)
        return 0

    durations = (*args.assumptions, args.limit_seconds, args.target_seconds)
    if not (all(0 < s < math.inf for s in durations) and args.target_seconds <= args.limit_seconds):
        parser.error("durations must be positive and finite with target <= limit")

    if args.ci_gate:
        pairs = list(CI_GATE_MATRIX)
    else:
        schedulers = tuple(dict.fromkeys(s.strip() for s in args.schedulers.split(",")))
        if not set(schedulers) <= set(SCHEDULER_PROFILES):
            parser.error(f"choose from {','.join(SCHEDULER_PROFILES)}")
        if args.cases == "classic":
            cases = tuple(CASES)
        elif args.cases == "realistic":
            cases = tuple(REALISTIC_CASES)
        elif args.cases == "all":
            cases = tuple(ALL_CASES)
        else:
            cases = tuple(dict.fromkeys(c.strip() for c in args.cases.split(",")))
            if not set(cases) <= set(ALL_CASES):
                parser.error(f"unknown cases: {', '.join(sorted(set(cases) - set(ALL_CASES)))}")
        pairs = list(product(cases, schedulers))

    labels = " ".join(f"{s:>5g}s" for s in args.assumptions)
    print(
        f"{'case/scheduler':32} {'nodes (<=lim)':15} {'<=5/cap':>8} {'tot/cap':>8} {'self':>5} "
        f"{'any(' + labels + ')':>29} "
        f"CALLS ANY_{args.target_seconds:g}s ANY_{args.limit_seconds:g}s minimality"
    )
    rows = []
    with TemporaryDirectory(prefix="onnx-reduce-sla-") as temporary:
        for case, scheduler in pairs:
            row = measure_case(case, scheduler, args, Path(temporary) / case / scheduler)
            rows.append(row)
            old, new = row["original"], row["final"]
            nodes = f"{old['node_count']}->{new['node_count']} (<={row['node_limit']})"
            any_times = _fmt_projections(row["anytime_projected_seconds"].values())
            le5_cap = row["max_first_le5_calls"]
            le5_str = f"{row['first_le5_calls'] or '-'}/{le5_cap or '-'}"
            tot_str = f"{row['total_calls']}/{row['max_total_calls']}"
            flags = " ".join(
                f"{'PASS' if row[k] else 'FAIL':>6}"
                for k in ("calls_gate_ok", "anytime_sla_target", "anytime_sla_limit")
            )
            print(
                f"{case + '/' + scheduler:32} {nodes:15} {le5_str:>8} {tot_str:>8} "
                f"{row['self_seconds']:5.2f}   {any_times} {flags} {row['minimality']}",
                flush=True,
            )
    if args.json_out:
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    if args.ci_gate:
        return int(
            any(
                not (
                    r["calls_gate_ok"]
                    and r["anytime_sla_target"]
                    and r["anytime_sla_limit"]
                    and r["prepared"]
                )
                for r in rows
            )
        )
    return int(any(not (r["sla_limit"] and r["prepared"]) for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
