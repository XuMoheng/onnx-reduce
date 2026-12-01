"""Parametric stress-topology host generators (T1..T8) for basecase_search.

All generated models are valid ONNX (opset 18, IR version 9), deterministic for a
given seed, scalable from ~60 to 1000+ nodes, and designed to avoid accidental
triggers of D1..D8 before defect grafting.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET_VERSION = 18
IR_VERSION = 9

STRESS_TOPO_IDS: tuple[str, ...] = (
    "T1_HOMO_STAGE_STACK",
    "T2_SHAPE_SPAGHETTI",
    "T3_COUPLED_BRANCHES",
    "T4_ZERO_VALUE_INFO",
    "T5_MULTI_SLOT_ROUTING",
    "T6_QDQ_SHARED_PARAMS",
    "T7_NESTED_SUBGRAPH",
    "T8_DECOY_MINEFIELD",
)


class _GraphBuilder:
    """Lightweight deterministic ONNX graph construction helper."""

    def __init__(self, name: str, seed: int = 0) -> None:
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []
        self.inputs: list[onnx.ValueInfoProto] = []
        self.outputs: list[onnx.ValueInfoProto] = []
        self._counter = 0

    def uid(self, prefix: str = "t") -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def add_float_init(
        self,
        name: str,
        shape: tuple[int, ...],
        scale: float = 0.05,
    ) -> str:
        arr = (self.rng.standard_normal(shape) * scale).astype(np.float32)
        self.initializers.append(numpy_helper.from_array(arr, name=name))
        return name

    def add_const_array(self, name: str, arr: np.ndarray) -> str:
        self.initializers.append(numpy_helper.from_array(arr, name=name))
        return name

    def add_node(
        self,
        op_type: str,
        inputs: list[str],
        outputs: list[str],
        name: str | None = None,
        **attrs: object,
    ) -> onnx.NodeProto:
        node_name = name or self.uid(op_type.lower())
        node = helper.make_node(op_type, inputs=inputs, outputs=outputs, name=node_name, **attrs)
        self.nodes.append(node)
        return node

    def build_model(self, *, infer_shapes: bool = True, clear_vi: bool = False) -> onnx.ModelProto:
        graph = helper.make_graph(
            self.nodes,
            self.name,
            self.inputs,
            self.outputs,
            initializer=self.initializers,
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
            ir_version=IR_VERSION,
        )
        if infer_shapes and not clear_vi:
            model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=False)
        if clear_vi:
            del model.graph.value_info[:]
        return model


def _build_t1_homo_stage_stack(scale_nodes: int, seed: int) -> onnx.ModelProto:
    """T1: Deep homogeneous Conv->Add->Relu stack across 4 dimension-changing stages.

    Channels are multiples of 16 (16, 32, 48, 64) and spatial dims are even
    (32, 16, 8, 4) with group=1 and same-shape bias/residual Add so no host block
    accidentally triggers D1 (odd H=W, group>1, C%16!=0) or D2 (channel-broadcast Add).
    """
    gb = _GraphBuilder("t1_homo_stage_stack", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 32, 32]))

    # 3 nodes per block (Conv, Add, Relu) + 1 final Conv
    num_blocks = max(16, (scale_nodes - 1) // 3)
    stage_channels = [16, 32, 48, 64]
    stage_spatial = [32, 16, 8, 4]
    blocks_per_stage = max(4, num_blocks // 4)

    cur = "x"
    cur_c = 16
    cur_hw = 32
    emitted = 0

    for stage_idx, (out_c, target_hw) in enumerate(zip(stage_channels, stage_spatial, strict=True)):
        n_stage = (
            num_blocks - emitted
            if stage_idx == len(stage_channels) - 1
            else min(blocks_per_stage, num_blocks - emitted)
        )
        for blk_idx in range(max(1, n_stage)):
            is_down = blk_idx == 0 and target_hw < cur_hw
            stride = 2 if is_down else 1
            k = 3 if is_down or (blk_idx % 2 == 0) else 1
            pad = 1 if k == 3 else 0

            w = gb.add_float_init(gb.uid("w"), (out_c, cur_c, k, k), scale=0.04)
            c_out = gb.uid("conv_out")
            gb.add_node(
                "Conv",
                [cur, w],
                [c_out],
                strides=[stride, stride],
                pads=[pad, pad, pad, pad],
                group=1,
            )
            cur_c = out_c
            cur_hw = target_hw

            # Full-shape (non-broadcast) bias add to keep host clean from D2 channel-broadcast trigger
            b = gb.add_float_init(gb.uid("b"), (1, cur_c, cur_hw, cur_hw), scale=0.01)
            a_out = gb.uid("add_out")
            gb.add_node("Add", [c_out, b], [a_out])

            r_out = gb.uid("relu_out")
            gb.add_node("Relu", [a_out], [r_out])
            cur = r_out
            emitted += 1

    # Final projection to output
    w_end = gb.add_float_init(gb.uid("w_end"), (cur_c, cur_c, 1, 1), scale=0.05)
    gb.add_node("Conv", [cur, w_end], ["y"], strides=[1, 1], pads=[0, 0, 0, 0])
    gb.outputs.append(
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, cur_c, cur_hw, cur_hw])
    )
    return gb.build_model(infer_shapes=True)


def _build_t2_shape_spaghetti(scale_nodes: int, seed: int) -> onnx.ModelProto:
    """T2: Dynamic shape computation web intertwined with Reshape/Slice/Expand."""
    gb = _GraphBuilder("t2_shape_spaghetti", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 8, 8]))

    # Shared integer constants for shape arithmetic
    idx0 = gb.add_const_array("idx_0", np.array(0, dtype=np.int64))
    idx1 = gb.add_const_array("idx_1", np.array(1, dtype=np.int64))
    idx2 = gb.add_const_array("idx_2", np.array(2, dtype=np.int64))
    idx3 = gb.add_const_array("idx_3", np.array(3, dtype=np.int64))
    axes0 = gb.add_const_array("axes_0", np.array([0], dtype=np.int64))
    zero_i64 = gb.add_const_array("zero_i64", np.array(0, dtype=np.int64))
    one_i64 = gb.add_const_array("one_i64", np.array(1, dtype=np.int64))
    slice_starts = gb.add_const_array("slice_starts", np.array([0], dtype=np.int64))
    slice_ends = gb.add_const_array("slice_ends", np.array([16], dtype=np.int64))
    slice_axes = gb.add_const_array("slice_axes", np.array([1], dtype=np.int64))

    # Each block creates 14 nodes (Shape, 4*Gather, Mul, Add, 4*Unsqueeze, Concat, Reshape, Add, Relu, Slice, Reshape)
    # Specifically ~16 nodes per block
    num_blocks = max(3, (scale_nodes - 2) // 16)
    cur = "x"
    prev_shape_d1: str | None = None

    for i in range(num_blocks):
        shp = gb.uid("shp")
        gb.add_node("Shape", [cur], [shp])

        d0 = gb.uid("d0")
        d1 = gb.uid("d1")
        d2 = gb.uid("d2")
        d3 = gb.uid("d3")
        gb.add_node("Gather", [shp, idx0], [d0], axis=0)
        gb.add_node("Gather", [shp, idx1], [d1], axis=0)
        gb.add_node("Gather", [shp, idx2], [d2], axis=0)
        gb.add_node("Gather", [shp, idx3], [d3], axis=0)

        # Intertwine shape dims across blocks via arithmetic identities
        d1_mod = gb.uid("d1_mod")
        if prev_shape_d1 is not None:
            diff = gb.uid("d1_diff")
            gb.add_node("Sub", [d1, prev_shape_d1], [diff])
            gb.add_node("Add", [d1, diff], [d1_mod])
        else:
            gb.add_node("Add", [d1, zero_i64], [d1_mod])
        prev_shape_d1 = d1

        hw = gb.uid("hw")
        gb.add_node("Mul", [d2, d3], [hw])

        u0 = gb.uid("u0")
        u1 = gb.uid("u1")
        uhw = gb.uid("uhw")
        gb.add_node("Unsqueeze", [d0, axes0], [u0])
        gb.add_node("Unsqueeze", [d1_mod, axes0], [u1])
        gb.add_node("Unsqueeze", [hw, axes0], [uhw])

        flat_shape = gb.uid("flat_shape")
        gb.add_node("Concat", [u0, u1, uhw], [flat_shape], axis=0)

        r1 = gb.uid("r_flat")
        gb.add_node("Reshape", [cur, flat_shape], [r1])

        bias = gb.add_float_init(gb.uid("b"), (1, 16, 64), scale=0.02)
        added = gb.uid("add")
        gb.add_node("Add", [r1, bias], [added])

        act = gb.uid("relu")
        gb.add_node("Relu", [added], [act])

        # Slice full channels (no-op slice keeping shape dynamic web live)
        sl = gb.uid("sl")
        gb.add_node("Slice", [act, slice_starts, slice_ends, slice_axes], [sl])

        # Restore 4D via Expand-like / Reshape back to [1, 16, 8, 8]
        d2_m = gb.uid("d2_m")
        gb.add_node("Mul", [d2, one_i64], [d2_m])
        u2 = gb.uid("u2")
        u3 = gb.uid("u3")
        gb.add_node("Unsqueeze", [d2_m, axes0], [u2])
        gb.add_node("Unsqueeze", [d3, axes0], [u3])
        shp4d = gb.uid("shp4d")
        gb.add_node("Concat", [u0, u1, u2, u3], [shp4d], axis=0)

        r2 = gb.uid("r_4d") if i < num_blocks - 1 else "y"
        gb.add_node("Reshape", [sl, shp4d], [r2])
        cur = r2

    gb.outputs.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 8, 8]))
    return gb.build_model(infer_shapes=True)


def _build_t3_coupled_branches(scale_nodes: int, seed: int) -> onnx.ModelProto:
    """T3: Dense multi-branch cross-layer Add, Concat(axis=1), and coupled projections."""
    gb = _GraphBuilder("t3_coupled_branches", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 8, 8]))

    # Initialize 3 parallel branch streams
    w0 = gb.add_float_init("w_init0", (16, 16, 1, 1), scale=0.05)
    w1 = gb.add_float_init("w_init1", (16, 16, 1, 1), scale=0.05)
    b0 = gb.uid("b0_init")
    b1 = gb.uid("b1_init")
    gb.add_node("Conv", ["x", w0], [b0])
    gb.add_node("Conv", ["x", w1], [b1])
    b2 = "x"

    # Each coupled stage emits ~10 nodes
    num_stages = max(5, (scale_nodes - 5) // 10)
    history: list[str] = [b0, b1, b2]

    for _i in range(num_stages):
        # Branch 0: Conv + Relu + skip from history
        wb0 = gb.add_float_init(gb.uid("wb0"), (16, 16, 3, 3), scale=0.04)
        c0 = gb.uid("c0")
        gb.add_node("Conv", [b0, wb0], [c0], pads=[1, 1, 1, 1])
        r0 = gb.uid("r0")
        gb.add_node("Relu", [c0], [r0])

        # Branch 1: Mul with Sigmoid gate from Branch 2
        g1 = gb.uid("sig")
        gb.add_node("Sigmoid", [b2], [g1])
        m1 = gb.uid("mul")
        gb.add_node("Mul", [b1, g1], [m1])

        # Coupled Concat(axis=1) of r0 and m1 -> 32 channels -> 1x1 Conv -> 16 channels
        cat = gb.uid("cat")
        gb.add_node("Concat", [r0, m1], [cat], axis=1)
        wproj = gb.add_float_init(gb.uid("wproj"), (16, 32, 1, 1), scale=0.04)
        proj = gb.uid("proj")
        gb.add_node("Conv", [cat, wproj], [proj])

        # Long skip connection Add from 2 stages ago
        skip_src = history[max(0, len(history) - 3)]
        skip_add = gb.uid("skip_add")
        gb.add_node("Add", [proj, skip_src], [skip_add])

        # Update branches in coupled cyclic fashion
        b2_next = gb.uid("b2_add")
        gb.add_node("Add", [b2, r0], [b2_next])
        b1_next = gb.uid("b1_relu")
        gb.add_node("Relu", [skip_add], [b1_next])
        b0_next = gb.uid("b0_add")
        gb.add_node("Add", [b0, m1], [b0_next])

        b0, b1, b2 = b0_next, b1_next, b2_next
        history.append(b1)

    # Final merge of all 3 streams so every branch is live
    f0 = gb.uid("f0")
    gb.add_node("Add", [b0, b1], [f0])
    gb.add_node("Add", [f0, b2], ["y"])
    gb.outputs.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 8, 8]))
    return gb.build_model(infer_shapes=True)


def _build_t4_zero_value_info(scale_nodes: int, seed: int) -> onnx.ModelProto:
    """T4: Symbolic-dimension graph [batch, seq, 64] with all value_info stripped."""
    gb = _GraphBuilder("t4_zero_value_info", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 64]))
    axes_last = gb.add_const_array("axes_last", np.array([-1], dtype=np.int64))
    eps = gb.add_const_array("ln_eps", np.array(1e-5, dtype=np.float32))
    two = gb.add_const_array("pow_two", np.array(2.0, dtype=np.float32))

    # Each block: Decomposed LayerNorm (9 ops) + MatMul + Add + Relu + MatMul + Add + Residual Add = 15 ops
    num_blocks = max(4, (scale_nodes - 1) // 15)
    cur = "x"

    for i in range(num_blocks):
        # Decomposed LayerNorm
        mean = gb.uid("mean")
        gb.add_node("ReduceMean", [cur, axes_last], [mean], keepdims=1)
        diff = gb.uid("diff")
        gb.add_node("Sub", [cur, mean], [diff])
        sq = gb.uid("sq")
        gb.add_node("Pow", [diff, two], [sq])
        var = gb.uid("var")
        gb.add_node("ReduceMean", [sq, axes_last], [var], keepdims=1)
        var_eps = gb.uid("var_eps")
        gb.add_node("Add", [var, eps], [var_eps])
        std = gb.uid("std")
        gb.add_node("Sqrt", [var_eps], [std])
        normed = gb.uid("normed")
        gb.add_node("Div", [diff, std], [normed])
        gamma = gb.add_float_init(gb.uid("gamma"), (64,), scale=0.1)
        beta = gb.add_float_init(gb.uid("beta"), (64,), scale=0.01)
        scaled = gb.uid("scaled")
        gb.add_node("Mul", [normed, gamma], [scaled])
        ln_out = gb.uid("ln_out")
        gb.add_node("Add", [scaled, beta], [ln_out])

        # MLP block
        w1 = gb.add_float_init(gb.uid("w1"), (64, 64), scale=0.05)
        b1 = gb.add_float_init(gb.uid("b1"), (64,), scale=0.01)
        m1 = gb.uid("m1")
        gb.add_node("MatMul", [ln_out, w1], [m1])
        a1 = gb.uid("a1")
        gb.add_node("Add", [m1, b1], [a1])
        act = gb.uid("relu")
        gb.add_node("Relu", [a1], [act])

        w2 = gb.add_float_init(gb.uid("w2"), (64, 64), scale=0.05)
        b2 = gb.add_float_init(gb.uid("b2"), (64,), scale=0.01)
        m2 = gb.uid("m2")
        gb.add_node("MatMul", [act, w2], [m2])
        a2 = gb.uid("a2")
        gb.add_node("Add", [m2, b2], [a2])

        res = gb.uid("res") if i < num_blocks - 1 else "y"
        gb.add_node("Add", [cur, a2], [res])
        cur = res

    gb.outputs.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", "seq", 64]))
    return gb.build_model(infer_shapes=False, clear_vi=True)


def _build_t5_multi_slot_routing(scale_nodes: int, seed: int) -> onnx.ModelProto:
    """T5: Multi-output Split(4) routing where slots 0..3 feed distinct cross-layer consumers.

    Each slot has 8 channels (even) so host Split nodes never accidentally trigger
    D5's odd-length slot defect.
    """
    gb = _GraphBuilder("t5_multi_slot_routing", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 32, 8, 8]))

    split_sizes = gb.add_const_array("split_4x8", np.array([8, 8, 8, 8], dtype=np.int64))
    # Each block: Split + 4 slot ops + 2 cross-slot ops + Concat + Add = 9 nodes
    num_blocks = max(6, (scale_nodes - 2) // 9)
    cur = "x"
    carry_slot1: str | None = None

    for i in range(num_blocks):
        s0, s1, s2, s3 = gb.uid("s0"), gb.uid("s1"), gb.uid("s2"), gb.uid("s3")
        gb.add_node("Split", [cur, split_sizes], [s0, s1, s2, s3], axis=1)

        # Slot 0: Relu
        p0 = gb.uid("p0")
        gb.add_node("Relu", [s0], [p0])

        # Slot 1: Conv 1x1 + cross-layer carry Add
        w1 = gb.add_float_init(gb.uid("w1"), (8, 8, 1, 1), scale=0.05)
        c1 = gb.uid("c1")
        gb.add_node("Conv", [s1, w1], [c1])
        if carry_slot1 is not None:
            p1 = gb.uid("p1")
            gb.add_node("Add", [c1, carry_slot1], [p1])
        else:
            p1 = gb.uid("p1")
            gb.add_node("Relu", [c1], [p1])
        carry_slot1 = p1

        # Slot 2: Sigmoid -> Mul with s3
        sig2 = gb.uid("sig2")
        gb.add_node("Sigmoid", [s2], [sig2])
        p2 = gb.uid("p2")
        gb.add_node("Mul", [sig2, s3], [p2])

        # Slot 3: Bias Add
        b3 = gb.add_float_init(gb.uid("b3"), (1, 8, 8, 8), scale=0.02)
        p3 = gb.uid("p3")
        gb.add_node("Add", [s3, b3], [p3])

        # Recombine all 4 slots in rotated order
        cat = gb.uid("cat")
        gb.add_node("Concat", [p1, p2, p3, p0], [cat], axis=1)

        out = gb.uid("out") if i < num_blocks - 1 else "y"
        gb.add_node("Add", [cur, cat], [out])
        cur = out

    gb.outputs.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 32, 8, 8]))
    return gb.build_model(infer_shapes=True)


def _build_t6_qdq_shared_params(scale_nodes: int, seed: int) -> onnx.ModelProto:
    """T6: Dense Q->DQ->Op network sharing common scale and zero_point initializers.

    Uses zero_point=0 and identical scale across pairs so host QDQ never triggers D6.
    """
    gb = _GraphBuilder("t6_qdq_shared_params", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 8, 8]))

    shared_scale = gb.add_const_array("shared_q_scale", np.array(0.05, dtype=np.float32))
    shared_zp = gb.add_const_array("shared_q_zp", np.array(0, dtype=np.uint8))

    # Each block: Q -> DQ -> Conv -> Q -> DQ -> Add -> Relu = 7 nodes
    num_blocks = max(8, (scale_nodes - 2) // 7)
    cur = "x"

    for i in range(num_blocks):
        q1 = gb.uid("q1")
        dq1 = gb.uid("dq1")
        gb.add_node("QuantizeLinear", [cur, shared_scale, shared_zp], [q1])
        gb.add_node("DequantizeLinear", [q1, shared_scale, shared_zp], [dq1])

        w = gb.add_float_init(gb.uid("w"), (16, 16, 3, 3), scale=0.04)
        conv = gb.uid("conv")
        gb.add_node("Conv", [dq1, w], [conv], pads=[1, 1, 1, 1])

        q2 = gb.uid("q2")
        dq2 = gb.uid("dq2")
        gb.add_node("QuantizeLinear", [conv, shared_scale, shared_zp], [q2])
        gb.add_node("DequantizeLinear", [q2, shared_scale, shared_zp], [dq2])

        added = gb.uid("add")
        gb.add_node("Add", [dq2, cur], [added])
        out = gb.uid("relu") if i < num_blocks - 1 else "y"
        gb.add_node("Relu", [added], [out])
        cur = out

    gb.outputs.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 8, 8]))
    return gb.build_model(infer_shapes=True)


def _build_t7_nested_subgraph(scale_nodes: int, seed: int) -> onnx.ModelProto:
    """T7: Nested If control-flow graphs implicitly capturing 10+ outer activations."""
    gb = _GraphBuilder("t7_nested_subgraph", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 8, 8]))

    # Allocate ~60% of nodes to outer backbone (producing captured activations)
    # and ~40% to nested If subgraphs
    outer_blocks = max(12, int(scale_nodes * 0.6) // 3)
    cur = "x"
    captures: list[str] = []

    for i in range(outer_blocks):
        w = gb.add_float_init(gb.uid("w"), (16, 16, 1, 1), scale=0.05)
        c = gb.uid("c")
        gb.add_node("Conv", [cur, w], [c])
        a = gb.uid("a")
        gb.add_node("Add", [c, cur], [a])
        r = gb.uid("r")
        gb.add_node("Relu", [a], [r])
        cur = r
        if i % max(1, outer_blocks // 12) == 0 and len(captures) < 12:
            captures.append(r)

    # Dynamic scalar bool condition (non-constant, always True for normal inputs)
    axes_all = gb.add_const_array("axes_all", np.array([0, 1, 2, 3], dtype=np.int64))
    thresh = gb.add_const_array("cond_thresh", np.array(-1e6, dtype=np.float32))
    mean_scalar = gb.uid("mean_s")
    gb.add_node("ReduceMean", [cur, axes_all], [mean_scalar], keepdims=0)
    cond = gb.uid("cond")
    gb.add_node("Greater", [mean_scalar, thresh], [cond])

    # Build inner nested If subgraphs capturing half of `captures`
    remaining = max(20, scale_nodes - len(gb.nodes) - 4)
    per_branch = max(4, remaining // 4)

    def _make_capture_chain(
        prefix: str, cap_list: list[str], extra_ops: int
    ) -> tuple[list[onnx.NodeProto], str]:
        nodes: list[onnx.NodeProto] = []
        acc = cur
        for idx, cap in enumerate(cap_list):
            out_n = f"{prefix}_cap_{idx}"
            nodes.append(helper.make_node("Add", [acc, cap], [out_n], name=f"{prefix}_add_{idx}"))
            acc = out_n
        for idx in range(max(1, extra_ops - len(cap_list))):
            out_n = f"{prefix}_act_{idx}"
            op = "Relu" if idx % 2 == 0 else "Sigmoid"
            nodes.append(helper.make_node(op, [acc], [out_n], name=f"{prefix}_{op.lower()}_{idx}"))
            acc = out_n
        return nodes, acc

    # Inner If
    inner_then_nodes, inner_then_out = _make_capture_chain("in_t", captures[:6], per_branch)
    inner_else_nodes, inner_else_out = _make_capture_chain("in_e", captures[:6], per_branch)
    inner_then_g = helper.make_graph(
        inner_then_nodes,
        "inner_then",
        [],
        [helper.make_tensor_value_info(inner_then_out, TensorProto.FLOAT, [1, 16, 8, 8])],
    )
    inner_else_g = helper.make_graph(
        inner_else_nodes,
        "inner_else",
        [],
        [helper.make_tensor_value_info(inner_else_out, TensorProto.FLOAT, [1, 16, 8, 8])],
    )
    inner_if_out = "inner_if_out"
    inner_if_node = helper.make_node(
        "If",
        [cond],
        [inner_if_out],
        name="inner_if",
        then_branch=inner_then_g,
        else_branch=inner_else_g,
    )

    # Outer then_branch includes inner_if + captures[6:]
    outer_then_nodes = [inner_if_node]
    acc_t = inner_if_out
    for idx, cap in enumerate(captures[6:]):
        nxt = f"out_t_cap_{idx}"
        outer_then_nodes.append(
            helper.make_node("Add", [acc_t, cap], [nxt], name=f"out_t_add_{idx}")
        )
        acc_t = nxt
    for idx in range(max(1, per_branch - len(captures[6:]))):
        nxt = f"out_t_act_{idx}"
        outer_then_nodes.append(helper.make_node("Relu", [acc_t], [nxt], name=f"out_t_relu_{idx}"))
        acc_t = nxt

    outer_else_nodes, acc_e = _make_capture_chain("out_e", captures, per_branch)

    outer_then_g = helper.make_graph(
        outer_then_nodes,
        "outer_then",
        [],
        [helper.make_tensor_value_info(acc_t, TensorProto.FLOAT, [1, 16, 8, 8])],
    )
    outer_else_g = helper.make_graph(
        outer_else_nodes,
        "outer_else",
        [],
        [helper.make_tensor_value_info(acc_e, TensorProto.FLOAT, [1, 16, 8, 8])],
    )

    if_out = gb.uid("outer_if_out")
    gb.add_node(
        "If",
        [cond],
        [if_out],
        name="outer_if",
        then_branch=outer_then_g,
        else_branch=outer_else_g,
    )
    gb.add_node("Add", [if_out, cur], ["y"])
    gb.outputs.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 8, 8]))
    return gb.build_model(infer_shapes=True)


def _build_t8_decoy_minefield(scale_nodes: int, seed: int) -> onnx.ModelProto:
    """T8: Backbone scattered with ~25 near-miss decoy blocks matching D1..D8 op topologies."""
    gb = _GraphBuilder("t8_decoy_minefield", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 16, 16]))

    q_scale = gb.add_const_array("decoy_q_scale", np.array(0.05, dtype=np.float32))
    q_zp = gb.add_const_array("decoy_q_zp", np.array(0, dtype=np.uint8))
    split_even = gb.add_const_array("decoy_split_even", np.array([4, 4, 4, 4], dtype=np.int64))
    shape_4d = gb.add_const_array("decoy_shape_4d", np.array([1, 16, 16, 16], dtype=np.int64))
    shape_3d = gb.add_const_array("decoy_shape_3d", np.array([1, 16, 256], dtype=np.int64))
    axes_last = gb.add_const_array("decoy_axes_last", np.array([-1], dtype=np.int64))

    # Each decoy cycle adds ~5-6 nodes; scale number of decoy blocks to hit scale_nodes
    num_decoys = max(10, (scale_nodes - 2) // 6)
    cur = "x"

    for i in range(num_decoys):
        kind = i % 6
        if kind == 0:
            # Near-miss D1: grouped Conv stride=1, C=16 (divisible by 16), H=W=16 (even)
            w = gb.add_float_init(gb.uid("w_gconv"), (16, 8, 3, 3), scale=0.04)
            c = gb.uid("gconv")
            gb.add_node("Conv", [cur, w], [c], strides=[1, 1], pads=[1, 1, 1, 1], group=2)
            r = gb.uid("grelu")
            gb.add_node("Relu", [c], [r])
            out = gb.uid("gmerge")
            gb.add_node("Add", [cur, r], [out])
            w2 = gb.add_float_init(gb.uid("w_g2"), (16, 16, 1, 1), scale=0.04)
            c2 = gb.uid("gc2")
            gb.add_node("Conv", [out, w2], [c2])
            r2 = gb.uid("gr2")
            gb.add_node("Relu", [c2], [r2])
            cur = r2
        elif kind == 1:
            # Near-miss D2: Conv -> Add(non-broadcast full shape) -> Relu -> Add
            w = gb.add_float_init(gb.uid("w_fus"), (16, 16, 1, 1), scale=0.04)
            b = gb.add_float_init(gb.uid("b_fus"), (1, 16, 16, 16), scale=0.01)
            c = gb.uid("fconv")
            gb.add_node("Conv", [cur, w], [c])
            a = gb.uid("fadd")
            gb.add_node("Add", [c, b], [a])
            r = gb.uid("frelu")
            gb.add_node("Relu", [a], [r])
            m = gb.uid("fmul")
            gb.add_node("Add", [r, cur], [m])
            cur = m
        elif kind == 2:
            # Near-miss D3: Transpose(0,1,3,2) + MatMul + Mul(same shape, not asymmetric broadcast)
            t = gb.uid("tr")
            gb.add_node("Transpose", [cur], [t], perm=[0, 1, 3, 2])
            mm = gb.uid("mm")
            gb.add_node("MatMul", [cur, t], [mm])
            sig = gb.uid("sig")
            gb.add_node("Sigmoid", [mm], [sig])
            mul = gb.uid("mul")
            gb.add_node("Mul", [cur, sig], [mul])
            cur = mul
        elif kind == 3:
            # Near-miss D4: Reshape to [1, 16, 256] (non-prime 256 != 37) and back
            r1 = gb.uid("r3d")
            gb.add_node("Reshape", [cur, shape_3d], [r1])
            act = gb.uid("ract")
            gb.add_node("Relu", [r1], [act])
            r2 = gb.uid("r4d")
            gb.add_node("Reshape", [act, shape_4d], [r2])
            a = gb.uid("radd")
            gb.add_node("Add", [r2, cur], [a])
            cur = a
        elif kind == 4:
            # Near-miss D5: Split(4) with even channels=4 -> Transpose on slot 2 -> Concat
            s0, s1, s2, s3 = gb.uid("s0"), gb.uid("s1"), gb.uid("s2"), gb.uid("s3")
            gb.add_node("Split", [cur, split_even], [s0, s1, s2, s3], axis=1)
            t2 = gb.uid("t2")
            gb.add_node("Transpose", [s2], [t2], perm=[0, 1, 3, 2])
            t2b = gb.uid("t2b")
            gb.add_node("Transpose", [t2], [t2b], perm=[0, 1, 3, 2])
            cat = gb.uid("cat")
            gb.add_node("Concat", [s0, s1, t2b, s3], [cat], axis=1)
            a = gb.uid("sadd")
            gb.add_node("Add", [cat, cur], [a])
            cur = a
        else:
            # Near-miss D6 + D8: Q->DQ(zp=0) + ReduceSum(axis=-1, len=16 < 33) -> Mul
            q = gb.uid("q")
            dq = gb.uid("dq")
            gb.add_node("QuantizeLinear", [cur, q_scale, q_zp], [q])
            gb.add_node("DequantizeLinear", [q, q_scale, q_zp], [dq])
            rs = gb.uid("rs")
            gb.add_node("ReduceSum", [dq, axes_last], [rs], keepdims=1)
            sig = gb.uid("rsig")
            gb.add_node("Sigmoid", [rs], [sig])
            m = gb.uid("rmul")
            gb.add_node("Mul", [cur, sig], [m])
            cur = m

    gb.add_node("Relu", [cur], ["y"])
    gb.outputs.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 16, 16]))
    return gb.build_model(infer_shapes=True)


def build_stress_host(topo_id: str, scale_nodes: int = 200, seed: int = 0) -> onnx.ModelProto:
    """Build a parametric stress-topology host model (T1..T8)."""
    if scale_nodes < 20:
        raise ValueError(f"scale_nodes must be >= 20, got {scale_nodes}")
    builders = {
        "T1_HOMO_STAGE_STACK": _build_t1_homo_stage_stack,
        "T2_SHAPE_SPAGHETTI": _build_t2_shape_spaghetti,
        "T3_COUPLED_BRANCHES": _build_t3_coupled_branches,
        "T4_ZERO_VALUE_INFO": _build_t4_zero_value_info,
        "T5_MULTI_SLOT_ROUTING": _build_t5_multi_slot_routing,
        "T6_QDQ_SHARED_PARAMS": _build_t6_qdq_shared_params,
        "T7_NESTED_SUBGRAPH": _build_t7_nested_subgraph,
        "T8_DECOY_MINEFIELD": _build_t8_decoy_minefield,
    }
    if topo_id not in builders:
        raise ValueError(f"Unknown stress topology {topo_id!r}. Expected one of {STRESS_TOPO_IDS}")
    return builders[topo_id](scale_nodes, seed)
