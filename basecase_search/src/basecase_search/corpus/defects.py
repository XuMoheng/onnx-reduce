"""Minimal known-ground-truth defect cores (D1..D8) for basecase_search.

Every defect core satisfies:
- Valid ONNX (opset 18, IR version 9)
- 1 <= total_recursive_nodes <= 5
- Non-constant graph inputs (survives Stage 1 ConstFold)
- Allowed chip IO dtypes and concrete shapes (passes Stage 0 FrontendGate)
- Matches the exact D1..D8 predicate schema of CompilerEmulatorOracle
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from basecase_search.contracts import GatePolicy, OracleSpec

OPSET_VERSION = 18
IR_VERSION = 9

DEFECT_IDS: tuple[str, ...] = (
    "D1_CONV_ODD_TILE",
    "D2_FUSION_SINK_ESCAPE",
    "D3_ASYM_BROADCAST_3OP",
    "D4_DYNAMIC_RESHAPE_VAL",
    "D5_SPLIT_NONZERO_SLOT",
    "D6_QDQ_SCALE_DRIFT",
    "D7_SUBGRAPH_CAPTURE_CRASH",
    "D8_E2E_FP16_ACCUM_OVERFLOW",
)


def _finalize_model(graph: onnx.GraphProto) -> onnx.ModelProto:
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
        ir_version=IR_VERSION,
    )
    return onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=False)


def _build_d1(seed: int) -> tuple[onnx.ModelProto, OracleSpec]:
    """D1: Grouped stride=2 Conv with odd square spatial (15x15) and C=18 (%16 != 0). V* = 1."""
    rng = np.random.default_rng(seed + 101)
    w = (rng.standard_normal((18, 9, 3, 3)) * 0.1).astype(np.float32)
    node = helper.make_node(
        "Conv",
        inputs=["d1_in", "d1_w"],
        outputs=["d1_out"],
        name="d1_conv_odd_tile",
        strides=[2, 2],
        pads=[1, 1, 1, 1],
        group=2,
    )
    graph = helper.make_graph(
        [node],
        "d1_conv_odd_tile",
        [helper.make_tensor_value_info("d1_in", TensorProto.FLOAT, [1, 18, 15, 15])],
        [helper.make_tensor_value_info("d1_out", TensorProto.FLOAT, [1, 18, 8, 8])],
        initializer=[numpy_helper.from_array(w, name="d1_w")],
    )
    spec = OracleSpec(
        defect_id="D1_CONV_ODD_TILE",
        target_signature="E_TYPHOON_SIM_CONV_ODD_TILE",
        gate=GatePolicy(),
        predicate_params={
            "stride": 2,
            "min_group": 2,
            "min_spatial": 13,
            "require_square": True,
            "require_odd_spatial": True,
            "channel_align": 16,
        },
    )
    return _finalize_model(graph), spec


def _build_d2(seed: int) -> tuple[onnx.ModelProto, OracleSpec]:
    """D2: Fused Conv->Add(channel-broadcast)->Relu followed by on-chip sink Sigmoid. V* = 4."""
    rng = np.random.default_rng(seed + 202)
    w = (rng.standard_normal((16, 16, 3, 3)) * 0.08).astype(np.float32)
    b = (rng.standard_normal((1, 16, 1, 1)) * 0.05).astype(np.float32)
    nodes = [
        helper.make_node(
            "Conv",
            inputs=["d2_in", "d2_w"],
            outputs=["d2_conv"],
            name="d2_conv",
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node(
            "Add",
            inputs=["d2_conv", "d2_bias"],
            outputs=["d2_add"],
            name="d2_add",
        ),
        helper.make_node(
            "Relu",
            inputs=["d2_add"],
            outputs=["d2_relu"],
            name="d2_relu",
        ),
        helper.make_node(
            "Sigmoid",
            inputs=["d2_relu"],
            outputs=["d2_out"],
            name="d2_sink_sigmoid",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "d2_fusion_sink_escape",
        [helper.make_tensor_value_info("d2_in", TensorProto.FLOAT, [1, 16, 8, 8])],
        [helper.make_tensor_value_info("d2_out", TensorProto.FLOAT, [1, 16, 8, 8])],
        initializer=[
            numpy_helper.from_array(w, name="d2_w"),
            numpy_helper.from_array(b, name="d2_bias"),
        ],
    )
    spec = OracleSpec(
        defect_id="D2_FUSION_SINK_ESCAPE",
        target_signature="E_TYPHOON_SIM_FUSION_L1_OVERFLOW",
        gate=GatePolicy(enable_escape_inhibition=True),
        predicate_params={
            "require_onchip_sink": True,
            "forbid_identity_sink": True,
            "min_channels": 8,
            "min_spatial": 4,
        },
    )
    return _finalize_model(graph), spec


def _build_d3(seed: int) -> tuple[onnx.ModelProto, OracleSpec]:
    """D3: Transpose(0,2,1,3) & MatMul feeding asymmetric 4D broadcast Mul. V* = 3."""
    rng = np.random.default_rng(seed + 303)
    w = (rng.standard_normal((1, 4, 4, 8)) * 0.1).astype(np.float32)
    nodes = [
        helper.make_node(
            "Transpose",
            inputs=["d3_in_a"],
            outputs=["d3_tr"],
            name="d3_transpose",
            perm=[0, 2, 1, 3],
        ),
        helper.make_node(
            "MatMul",
            inputs=["d3_in_b", "d3_w"],
            outputs=["d3_mm"],
            name="d3_matmul",
        ),
        helper.make_node(
            "Mul",
            inputs=["d3_tr", "d3_mm"],
            outputs=["d3_out"],
            name="d3_asym_mul",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "d3_asym_broadcast_3op",
        [
            helper.make_tensor_value_info("d3_in_a", TensorProto.FLOAT, [1, 6, 4, 1]),
            helper.make_tensor_value_info("d3_in_b", TensorProto.FLOAT, [1, 4, 1, 4]),
        ],
        [helper.make_tensor_value_info("d3_out", TensorProto.FLOAT, [1, 4, 6, 8])],
        initializer=[numpy_helper.from_array(w, name="d3_w")],
    )
    spec = OracleSpec(
        defect_id="D3_ASYM_BROADCAST_3OP",
        target_signature="E_TYPHOON_SIM_ASYM_BCAST_3OP",
        gate=GatePolicy(),
        predicate_params={
            "binary_ops": ["Mul", "Add"],
            "transpose_perm": [0, 2, 1, 3],
            "min_bcast_dim": 4,
        },
    )
    return _finalize_model(graph), spec


def _build_d4(seed: int) -> tuple[onnx.ModelProto, OracleSpec]:
    """D4: Reshape introducing prime dimension 37 (grafted with dynamic shape web). V* = 1."""
    del seed
    target_shape = np.array([1, 2, 37], dtype=np.int64)
    node = helper.make_node(
        "Reshape",
        inputs=["d4_in", "d4_target_shape"],
        outputs=["d4_out"],
        name="d4_reshape_prime",
    )
    graph = helper.make_graph(
        [node],
        "d4_dynamic_reshape_val",
        [helper.make_tensor_value_info("d4_in", TensorProto.FLOAT, [1, 1, 74])],
        [helper.make_tensor_value_info("d4_out", TensorProto.FLOAT, [1, 2, 37])],
        initializer=[numpy_helper.from_array(target_shape, name="d4_target_shape")],
    )
    spec = OracleSpec(
        defect_id="D4_DYNAMIC_RESHAPE_VAL",
        target_signature="E_TYPHOON_SIM_RESHAPE_PRIME_DIM",
        gate=GatePolicy(),
        predicate_params={
            "target_prime_dim": 37,
            "min_rank": 2,
            "require_dim_change": True,
        },
    )
    return _finalize_model(graph), spec


def _build_d5(seed: int) -> tuple[onnx.ModelProto, OracleSpec]:
    """D5: Split with odd-length slot 2 (len=5) directly feeding Transpose. V* = 2."""
    del seed
    split_lens = np.array([4, 4, 5, 2], dtype=np.int64)
    nodes = [
        helper.make_node(
            "Split",
            inputs=["d5_in", "d5_split_lens"],
            outputs=["d5_s0", "d5_s1", "d5_s2", "d5_s3"],
            name="d5_split",
            axis=1,
        ),
        helper.make_node(
            "Transpose",
            inputs=["d5_s2"],
            outputs=["d5_out"],
            name="d5_slot2_transpose",
            perm=[0, 1, 3, 2],
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "d5_split_nonzero_slot",
        [helper.make_tensor_value_info("d5_in", TensorProto.FLOAT, [1, 15, 4, 4])],
        [helper.make_tensor_value_info("d5_out", TensorProto.FLOAT, [1, 5, 4, 4])],
        initializer=[numpy_helper.from_array(split_lens, name="d5_split_lens")],
    )
    spec = OracleSpec(
        defect_id="D5_SPLIT_NONZERO_SLOT",
        target_signature="E_TYPHOON_SIM_SPLIT_ODD_SLOT",
        gate=GatePolicy(),
        predicate_params={
            "target_slot": 2,
            "consumer_ops": ["Transpose", "Cast"],
            "require_odd_length": True,
            "min_slot_dim": 3,
        },
    )
    return _finalize_model(graph), spec


def _build_d6(seed: int) -> tuple[onnx.ModelProto, OracleSpec]:
    """D6: Fused DQ->Conv->Q with scale ratio 25x (>=8) and nonzero zero_point. V* = 3."""
    rng = np.random.default_rng(seed + 606)
    w = (rng.standard_normal((16, 16, 1, 1)) * 0.1).astype(np.float32)
    s_in = np.array(0.01, dtype=np.float32)
    zp_in = np.array(128, dtype=np.uint8)
    s_out = np.array(0.25, dtype=np.float32)
    zp_out = np.array(120, dtype=np.uint8)
    nodes = [
        helper.make_node(
            "DequantizeLinear",
            inputs=["d6_in", "d6_s_in", "d6_zp_in"],
            outputs=["d6_dq"],
            name="d6_dq",
        ),
        helper.make_node(
            "Conv",
            inputs=["d6_dq", "d6_w"],
            outputs=["d6_conv"],
            name="d6_conv",
            strides=[1, 1],
            pads=[0, 0, 0, 0],
        ),
        helper.make_node(
            "QuantizeLinear",
            inputs=["d6_conv", "d6_s_out", "d6_zp_out"],
            outputs=["d6_out"],
            name="d6_q",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "d6_qdq_scale_drift",
        [helper.make_tensor_value_info("d6_in", TensorProto.UINT8, [1, 16, 8, 8])],
        [helper.make_tensor_value_info("d6_out", TensorProto.UINT8, [1, 16, 8, 8])],
        initializer=[
            numpy_helper.from_array(w, name="d6_w"),
            numpy_helper.from_array(s_in, name="d6_s_in"),
            numpy_helper.from_array(zp_in, name="d6_zp_in"),
            numpy_helper.from_array(s_out, name="d6_s_out"),
            numpy_helper.from_array(zp_out, name="d6_zp_out"),
        ],
    )
    spec = OracleSpec(
        defect_id="D6_QDQ_SCALE_DRIFT",
        target_signature="E_TYPHOON_SIM_QDQ_SCALE_DRIFT",
        gate=GatePolicy(enable_escape_inhibition=True),
        predicate_params={
            "min_scale_ratio": 8.0,
            "require_nonzero_zp": True,
        },
    )
    return _finalize_model(graph), spec


def _build_d7(seed: int) -> tuple[onnx.ModelProto, OracleSpec]:
    """D7: If subgraph MatMul implicitly capturing outer unaligned tensor dim=19. V* = 3."""
    rng = np.random.default_rng(seed + 707)
    w_then = (rng.standard_normal((19, 19)) * 0.1).astype(np.float32)
    cond = np.array(True, dtype=np.bool_)

    then_graph = helper.make_graph(
        [
            helper.make_node(
                "MatMul",
                inputs=["d7_in", "d7_w_then"],
                outputs=["d7_then_out"],
                name="d7_inner_matmul",
            )
        ],
        "d7_then_branch",
        [],
        [helper.make_tensor_value_info("d7_then_out", TensorProto.FLOAT, [1, 4, 19])],
        initializer=[numpy_helper.from_array(w_then, name="d7_w_then")],
    )
    else_graph = helper.make_graph(
        [
            helper.make_node(
                "Relu",
                inputs=["d7_in"],
                outputs=["d7_else_out"],
                name="d7_inner_relu",
            )
        ],
        "d7_else_branch",
        [],
        [helper.make_tensor_value_info("d7_else_out", TensorProto.FLOAT, [1, 4, 19])],
    )
    if_node = helper.make_node(
        "If",
        inputs=["d7_cond"],
        outputs=["d7_out"],
        name="d7_if_capture",
        then_branch=then_graph,
        else_branch=else_graph,
    )
    graph = helper.make_graph(
        [if_node],
        "d7_subgraph_capture_crash",
        [helper.make_tensor_value_info("d7_in", TensorProto.FLOAT, [1, 4, 19])],
        [helper.make_tensor_value_info("d7_out", TensorProto.FLOAT, [1, 4, 19])],
        initializer=[numpy_helper.from_array(cond, name="d7_cond")],
    )
    spec = OracleSpec(
        defect_id="D7_SUBGRAPH_CAPTURE_CRASH",
        target_signature="E_TYPHOON_SIM_SUBGRAPH_CAPTURE",
        gate=GatePolicy(),
        predicate_params={
            "inner_op": "MatMul",
            "min_dim": 17,
            "align": 16,
        },
    )
    return _finalize_model(graph), spec


def _build_d8(seed: int) -> tuple[onnx.ModelProto, OracleSpec]:
    """D8: ReduceSum(axis=-1, len=40 >= 33) -> Mul causing Stage 4 FP16 accum drift. V* = 2."""
    rng = np.random.default_rng(seed + 808)
    axes = np.array([-1], dtype=np.int64)
    scale = (1.5 + np.abs(rng.standard_normal((1, 8, 1))) * 0.25).astype(np.float32)
    nodes = [
        helper.make_node(
            "ReduceSum",
            inputs=["d8_in", "d8_axes"],
            outputs=["d8_rsum"],
            name="d8_reduce_sum",
            keepdims=1,
        ),
        helper.make_node(
            "Mul",
            inputs=["d8_rsum", "d8_scale"],
            outputs=["d8_out"],
            name="d8_mul",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "d8_e2e_fp16_accum_overflow",
        [helper.make_tensor_value_info("d8_in", TensorProto.FLOAT, [1, 8, 40])],
        [helper.make_tensor_value_info("d8_out", TensorProto.FLOAT, [1, 8, 1])],
        initializer=[
            numpy_helper.from_array(axes, name="d8_axes"),
            numpy_helper.from_array(scale, name="d8_scale"),
        ],
    )
    spec = OracleSpec(
        defect_id="D8_E2E_FP16_ACCUM_OVERFLOW",
        target_signature="E_E2E_NUMERIC_MISMATCH_FP16_ACCUM",
        gate=GatePolicy(),
        predicate_params={
            "reduce_ops": ["ReduceSum", "Softmax"],
            "min_reduce_dim": 33,
            "seed": 0,
            "abs_tol": 0.01,
            "drift_factor": 0.25,
        },
    )
    return _finalize_model(graph), spec


def build_defect_core(defect_id: str, seed: int = 0) -> tuple[onnx.ModelProto, OracleSpec]:
    """Construct the minimal ground-truth ModelProto (1 <= V* <= 5) and OracleSpec for D1..D8."""
    builders = {
        "D1_CONV_ODD_TILE": _build_d1,
        "D2_FUSION_SINK_ESCAPE": _build_d2,
        "D3_ASYM_BROADCAST_3OP": _build_d3,
        "D4_DYNAMIC_RESHAPE_VAL": _build_d4,
        "D5_SPLIT_NONZERO_SLOT": _build_d5,
        "D6_QDQ_SCALE_DRIFT": _build_d6,
        "D7_SUBGRAPH_CAPTURE_CRASH": _build_d7,
        "D8_E2E_FP16_ACCUM_OVERFLOW": _build_d8,
    }
    if defect_id not in builders:
        raise ValueError(f"Unknown defect_id {defect_id!r}. Expected one of {DEFECT_IDS}")
    return builders[defect_id](seed)
