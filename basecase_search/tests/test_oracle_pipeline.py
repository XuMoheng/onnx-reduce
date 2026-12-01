"""Comprehensive unit tests for contracts, onnx_tools, and the 5-stage compiler oracle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from basecase_search.contracts import (
    EvaluationMetrics,
    GatePolicy,
    OracleSpec,
    SearchCase,
)
from basecase_search.oracles.pipeline import CompilerEmulatorOracle
from basecase_search.oracles.sanity import verify_search_case
from basecase_search.oracles.spec import (
    load_oracle_spec,
    make_default_oracle_spec,
    save_oracle_spec,
)
from basecase_search.utils.onnx_tools import (
    count_nodes,
    count_tensor_elements,
    count_value_info,
    model_sha256_and_size,
    op_histogram,
    walk_all_graphs,
)
from onnx import TensorProto, helper, numpy_helper


def _make_model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: list[onnx.TensorProto] | None = None,
    value_info: list[onnx.ValueInfoProto] | None = None,
    name: str = "test_graph",
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes,
        name,
        inputs,
        outputs,
        initializer=initializers or [],
        value_info=value_info or [],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def _build_d1_conv_model(
    *,
    channels: int = 18,
    spatial: int = 13,
    stride: int = 2,
    group: int = 2,
    const_input: bool = False,
) -> onnx.ModelProto:
    out_hw = (spatial - 3) // stride + 1
    w_arr = np.ones((channels, channels // group, 3, 3), dtype=np.float32) * 0.05
    w_init = numpy_helper.from_array(w_arr, name="w")
    inits = [w_init]
    inputs: list[onnx.ValueInfoProto] = []
    if const_input:
        x_arr = np.ones((1, channels, spatial, spatial), dtype=np.float32)
        inits.append(numpy_helper.from_array(x_arr, name="x"))
        # Add dummy unused runtime input so model has a valid graph input
        inputs.append(helper.make_tensor_value_info("unused_in", TensorProto.FLOAT, [1, 4]))
    else:
        inputs.append(
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, channels, spatial, spatial])
        )
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, channels, out_hw, out_hw])
    conv = helper.make_node(
        "Conv",
        ["x", "w"],
        ["y"],
        name="target_conv",
        strides=[stride, stride],
        group=group,
        kernel_shape=[3, 3],
    )
    return _make_model([conv], inputs, [y], initializers=inits)


def _build_d2_fusion_model(
    *,
    with_sink: bool = True,
    sink_op: str = "Sigmoid",
    escape_conv: bool = False,
    channel_broadcast: bool = True,
) -> onnx.ModelProto:
    c, h, w = 16, 8, 8
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c, h, w])
    w_init = numpy_helper.from_array(np.ones((c, c, 1, 1), dtype=np.float32) * 0.1, name="w")
    bias_shape = (1, c, 1, 1) if channel_broadcast else (1, c, h, w)
    b_init = numpy_helper.from_array(np.ones(bias_shape, dtype=np.float32) * 0.2, name="b")

    conv = helper.make_node("Conv", ["x", "w"], ["c_out"], name="conv0", kernel_shape=[1, 1])
    add = helper.make_node("Add", ["c_out", "b"], ["a_out"], name="add0")
    relu = helper.make_node("Relu", ["a_out"], ["r_out"], name="relu0")
    nodes = [conv, add, relu]

    outputs: list[onnx.ValueInfoProto] = []
    if with_sink:
        sink = helper.make_node(sink_op, ["r_out"], ["y"], name="sink0")
        nodes.append(sink)
        outputs.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, c, h, w]))
    else:
        outputs.append(helper.make_tensor_value_info("r_out", TensorProto.FLOAT, [1, c, h, w]))

    if escape_conv:
        outputs.append(helper.make_tensor_value_info("c_out", TensorProto.FLOAT, [1, c, h, w]))

    return _make_model(nodes, [x], outputs, initializers=[w_init, b_init])


def _build_d3_asym_bcast_model(
    *, perm: list[int] | None = None, bidirectional: bool = True
) -> onnx.ModelProto:
    perm_val = perm if perm is not None else [0, 2, 1, 3]
    a_in = helper.make_tensor_value_info("a_in", TensorProto.FLOAT, [2, 6, 4, 1])
    b_in_shape = [1, 4, 1, 8] if bidirectional else [2, 4, 6, 8]
    b_in = helper.make_tensor_value_info("b_in", TensorProto.FLOAT, b_in_shape)
    w_mm = numpy_helper.from_array(np.ones((8, 8), dtype=np.float32) * 0.1, name="w_mm")

    tr = helper.make_node("Transpose", ["a_in"], ["t_out"], perm=perm_val, name="tr0")
    mm = helper.make_node("MatMul", ["b_in", "w_mm"], ["m_out"], name="mm0")
    mul = helper.make_node("Mul", ["t_out", "m_out"], ["y"], name="mul0")
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4, 6, 8])
    return _make_model([tr, mm, mul], [a_in, b_in], [y], initializers=[w_mm])


def _build_d4_reshape_model(
    *, target_dim: int = 37, dynamic_shape: bool = False, symbolic_batch: bool = False
) -> onnx.ModelProto:
    in_dims: list[int | str] = (
        ["N", 2, target_dim * 2] if symbolic_batch else [1, 2, target_dim * 2]
    )
    out_dims: list[int | str] = ["N", 4, target_dim] if symbolic_batch else [1, 4, target_dim]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, in_dims)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, out_dims)

    if not dynamic_shape:
        shape_init = numpy_helper.from_array(
            np.array([-1, 4, target_dim], dtype=np.int64), name="shape_t"
        )
        reshape = helper.make_node("Reshape", ["x", "shape_t"], ["y"], name="reshape0")
        return _make_model([reshape], [x], [y], initializers=[shape_init])

    # Dynamic shape chain: Shape(x) -> Gather(0) & Gather(2)//2 -> Concat -> Reshape
    idx0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="idx0")
    idx2 = numpy_helper.from_array(np.array([2], dtype=np.int64), name="idx2")
    two = numpy_helper.from_array(np.array([2], dtype=np.int64), name="two")
    four = numpy_helper.from_array(np.array([4], dtype=np.int64), name="four")
    nodes = [
        helper.make_node("Shape", ["x"], ["x_shape"], name="sh0"),
        helper.make_node("Gather", ["x_shape", "idx0"], ["d0"], axis=0, name="g0"),
        helper.make_node("Gather", ["x_shape", "idx2"], ["d2"], axis=0, name="g2"),
        helper.make_node("Div", ["d2", "two"], ["half_d2"], name="div0"),
        helper.make_node("Concat", ["d0", "four", "half_d2"], ["dyn_shape"], axis=0, name="cat0"),
        helper.make_node("Reshape", ["x", "dyn_shape"], ["y"], name="reshape0"),
    ]
    return _make_model(nodes, [x], [y], initializers=[idx0, idx2, two, four])


def _build_d5_split_model(*, slot2_len: int = 5, use_slot: int = 2) -> onnx.ModelProto:
    total_c = 4 + 4 + slot2_len + 4
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, total_c, 4, 4])
    split_init = numpy_helper.from_array(
        np.array([4, 4, slot2_len, 4], dtype=np.int64), name="splits"
    )
    split = helper.make_node(
        "Split",
        ["x", "splits"],
        ["s0", "s1", "s2", "s3"],
        axis=1,
        name="split0",
    )
    chosen = f"s{use_slot}"
    chosen_c = [4, 4, slot2_len, 4][use_slot]
    tr = helper.make_node("Transpose", [chosen], ["y"], perm=[0, 2, 3, 1], name="tr0")
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, chosen_c])
    return _make_model([split, tr], [x], [y], initializers=[split_init])


def _build_d6_qdq_model(
    *,
    scale_in: float = 0.1,
    scale_out: float = 0.01,
    zp_in: int = 5,
    zp_out: int = 0,
    escape_conv: bool = False,
) -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 8, 6, 6])
    y = helper.make_tensor_value_info("y", TensorProto.UINT8, [1, 8, 6, 6])
    inits = [
        numpy_helper.from_array(np.array(scale_in, dtype=np.float32), name="s_in"),
        numpy_helper.from_array(np.array(zp_in, dtype=np.uint8), name="zp_in"),
        numpy_helper.from_array(np.ones((8, 8, 1, 1), dtype=np.float32) * 0.05, name="w"),
        numpy_helper.from_array(np.array(scale_out, dtype=np.float32), name="s_out"),
        numpy_helper.from_array(np.array(zp_out, dtype=np.uint8), name="zp_out"),
    ]
    dq = helper.make_node("DequantizeLinear", ["x", "s_in", "zp_in"], ["dq_out"], name="dq0")
    conv = helper.make_node("Conv", ["dq_out", "w"], ["c_out"], kernel_shape=[1, 1], name="conv0")
    q = helper.make_node("QuantizeLinear", ["c_out", "s_out", "zp_out"], ["y"], name="q0")
    outputs = [y]
    if escape_conv:
        outputs.append(helper.make_tensor_value_info("c_out", TensorProto.FLOAT, [1, 8, 6, 6]))
    return _make_model([dq, conv, q], [x], outputs, initializers=inits)


def _build_d7_subgraph_model(
    *, capture_dim: int = 19, outer_const_capture: bool = False
) -> onnx.ModelProto:
    w_inner = numpy_helper.from_array(
        np.ones((capture_dim, 8), dtype=np.float32) * 0.1, name="w_inner"
    )
    then_node = helper.make_node("MatMul", ["cap_x", "w_inner"], ["then_y"], name="inner_mm")
    then_out = helper.make_tensor_value_info("then_y", TensorProto.FLOAT, [1, 8])
    then_g = helper.make_graph([then_node], "then_g", [], [then_out], initializer=[w_inner])

    else_w = numpy_helper.from_array(np.zeros((1, 8), dtype=np.float32), name="else_zero")
    else_node = helper.make_node("Identity", ["else_zero"], ["else_y"], name="inner_id")
    else_out = helper.make_tensor_value_info("else_y", TensorProto.FLOAT, [1, 8])
    else_g = helper.make_graph([else_node], "else_g", [], [else_out], initializer=[else_w])

    cond_init = numpy_helper.from_array(np.array(True, dtype=np.bool_), name="cond")
    inits = [cond_init]
    inputs: list[onnx.ValueInfoProto] = []
    if outer_const_capture:
        inits.append(
            numpy_helper.from_array(np.ones((1, capture_dim), dtype=np.float32), name="cap_x")
        )
        inputs.append(helper.make_tensor_value_info("dummy_in", TensorProto.FLOAT, [1, 4]))
    else:
        inputs.append(helper.make_tensor_value_info("cap_x", TensorProto.FLOAT, [1, capture_dim]))

    if_node = helper.make_node(
        "If",
        ["cond"],
        ["y"],
        then_branch=then_g,
        else_branch=else_g,
        name="if0",
    )
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    return _make_model([if_node], inputs, [y], initializers=inits)


def _build_d8_e2e_model(
    *, op_type: str = "ReduceSum", reduce_dim: int = 35, mul_scale: float = 1.0
) -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, reduce_dim])
    inits = [numpy_helper.from_array(np.array(mul_scale, dtype=np.float32), name="scale")]
    if op_type == "ReduceSum":
        inits.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), name="axes"))
        red = helper.make_node("ReduceSum", ["x", "axes"], ["red_out"], keepdims=1, name="red0")
        y_shape = [1, 4, 1]
    else:
        red = helper.make_node("Softmax", ["x"], ["red_out"], axis=-1, name="red0")
        y_shape = [1, 4, reduce_dim]
    mul = helper.make_node("Mul", ["red_out", "scale"], ["y"], name="mul0")
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, y_shape)
    return _make_model([red, mul], [x], [y], initializers=inits)


# ------------------------------------------------------------------
# Contracts & ONNX Utils Tests
# ------------------------------------------------------------------
def test_contracts_roundtrip(tmp_path: Path) -> None:
    gate = GatePolicy(
        exempt_input_names=("cond_in",),
        exempt_output_names=("aux_out",),
        max_const_fold_elements=2048,
    )
    spec = OracleSpec(
        defect_id="D1_CONV_ODD_TILE",
        target_signature="E_TYPHOON_SIM_CONV_ODD_TILE",
        gate=gate,
        predicate_params={"min_spatial": 13},
    )
    spec_path = tmp_path / "oracle_spec.json"
    save_oracle_spec(spec, spec_path)
    loaded = load_oracle_spec(spec_path)
    assert loaded == spec

    case = SearchCase(
        case_id="case_001",
        host_kind="T1_HOMO_STAGE_STACK",
        defect_id="D1_CONV_ODD_TILE",
        seed=7,
        input_model_path=tmp_path / "input.onnx",
        ground_truth_model_path=tmp_path / "gt.onnx",
        initial_nodes=240,
        ground_truth_nodes=1,
        oracle_spec_path=spec_path,
        applied_obfuscations=("strip_vi",),
    )
    assert SearchCase.from_dict(case.to_dict()) == case

    metrics = EvaluationMetrics(
        initial_nodes=240,
        ground_truth_nodes=1,
        final_nodes=12,
        reproduced_target=True,
        baseline_steps_b=10,
        total_calls=120,
        calls_to_le5=None,
        calls_to_gt=None,
        cif_hit=float("inf"),
        cif_tail=float("inf"),
        aurc_4b=0.42,
        micro_step_ratio=0.75,
        signature_drift_ratio=0.1,
        duplicate_candidate_ratio=0.01,
        wall_seconds=1.5,
        oracle_seconds=0.3,
        grade="P0",
        sub_grade="P0-STUCK-LARGE",
    )
    restored = EvaluationMetrics.from_dict(metrics.to_dict())
    assert restored == metrics
    assert restored.cif_hit == float("inf")


def test_onnx_tools_recursive_and_hashing(tmp_path: Path) -> None:
    model = _build_d7_subgraph_model(capture_dim=19)
    graphs = list(walk_all_graphs(model))
    assert len(graphs) == 3  # main + then + else

    total_nodes, main_nodes = count_nodes(model)
    assert main_nodes == 1
    assert total_nodes == 3

    hist = op_histogram(model)
    assert hist == {"Identity": 1, "If": 1, "MatMul": 1}

    elems = count_tensor_elements(model)
    assert elems == 1 + (19 * 8) + 8  # cond + w_inner + else_zero
    assert count_value_info(model) == 0

    path = tmp_path / "d7.onnx"
    onnx.save(model, str(path))
    sha_file, size_file = model_sha256_and_size(path)
    sha_proto, size_proto = model_sha256_and_size(model)
    assert len(sha_file) == 64
    assert size_file > 0
    assert len(sha_proto) == 64
    assert size_proto > 0


# ------------------------------------------------------------------
# Stage 0: FrontendGate Tests
# ------------------------------------------------------------------
def test_stage0_invalid_onnx_and_missing_path(tmp_path: Path) -> None:
    spec = make_default_oracle_spec("D1_CONV_ODD_TILE")
    oracle = CompilerEmulatorOracle(spec)

    missing = oracle.evaluate_path(tmp_path / "does_not_exist.onnx")
    assert missing.exit_code == 125

    # Broken ONNX: node references undefined tensor
    bad_node = helper.make_node("Relu", ["nonexistent_tensor"], ["y"])
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    bad_model = _make_model([bad_node], [x], [y])
    res = oracle.evaluate_proto(bad_model)
    assert res.exit_code == 1
    assert res.signature == "E_INVALID_ONNX"


def test_stage0_frontend_io_dtype_and_scalar_gates() -> None:
    spec = make_default_oracle_spec("D1_CONV_ODD_TILE")
    oracle = CompilerEmulatorOracle(spec)

    # int64 graph input rejected
    x_i64 = helper.make_tensor_value_info("x_i64", TensorProto.INT64, [1, 4])
    y_i64 = helper.make_tensor_value_info("y_i64", TensorProto.INT64, [1, 4])
    m_i64 = _make_model([helper.make_node("Identity", ["x_i64"], ["y_i64"])], [x_i64], [y_i64])
    res = oracle.evaluate_proto(m_i64)
    assert res.exit_code == 1
    assert res.signature == "E_FRONTEND_UNSUPPORTED_IO_DTYPE"

    # Exempt names pass Stage 0 and return OK (0)
    exempt_spec = make_default_oracle_spec(
        "D1_CONV_ODD_TILE",
        gate=GatePolicy(exempt_input_names=("x_i64",), exempt_output_names=("y_i64",)),
    )
    assert CompilerEmulatorOracle(exempt_spec).evaluate_proto(m_i64).exit_code == 0

    # Scalar rank-0 output rejected
    x_f = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_scalar = helper.make_tensor_value_info("y", TensorProto.FLOAT, [])
    m_scalar = _make_model(
        [helper.make_node("ReduceSum", ["x"], ["y"], keepdims=0)], [x_f], [y_scalar]
    )
    res_sc = oracle.evaluate_proto(m_scalar)
    assert res_sc.exit_code == 1
    assert res_sc.signature == "E_FRONTEND_SCALAR_OR_DYNAMIC_IO"


# ------------------------------------------------------------------
# Stage 1: DCE & Constant Folding Tests
# ------------------------------------------------------------------
def test_stage1_dce_eliminates_dead_defect_branch() -> None:
    # Live Identity path + dead D1 Conv branch
    d1 = _build_d1_conv_model()
    x_live = helper.make_tensor_value_info("x_live", TensorProto.FLOAT, [1, 4, 4, 4])
    y_live = helper.make_tensor_value_info("y_live", TensorProto.FLOAT, [1, 4, 4, 4])
    id_node = helper.make_node("Identity", ["x_live"], ["y_live"], name="live_id")
    combined = _make_model(
        [d1.graph.node[0], id_node],
        [d1.graph.input[0], x_live],
        [y_live],  # d1 output "y" is NOT in graph.output -> dead!
        initializers=list(d1.graph.initializer),
    )

    spec_dce = make_default_oracle_spec("D1_CONV_ODD_TILE", gate=GatePolicy(enable_dce=True))
    assert CompilerEmulatorOracle(spec_dce).evaluate_proto(combined).exit_code == 0

    spec_no_dce = make_default_oracle_spec("D1_CONV_ODD_TILE", gate=GatePolicy(enable_dce=False))
    res_no_dce = CompilerEmulatorOracle(spec_no_dce).evaluate_proto(combined)
    assert res_no_dce.exit_code == 1
    assert res_no_dce.signature == spec_no_dce.target_signature


def test_stage1_const_fold_swallows_constant_conv() -> None:
    const_d1 = _build_d1_conv_model(const_input=True)

    spec_fold = make_default_oracle_spec(
        "D1_CONV_ODD_TILE", gate=GatePolicy(enable_const_fold=True, max_const_fold_elements=4096)
    )
    assert CompilerEmulatorOracle(spec_fold).evaluate_proto(const_d1).exit_code == 0

    spec_no_fold = make_default_oracle_spec(
        "D1_CONV_ODD_TILE", gate=GatePolicy(enable_const_fold=False)
    )
    res = CompilerEmulatorOracle(spec_no_fold).evaluate_proto(const_d1)
    assert res.exit_code == 1
    assert res.signature == spec_no_fold.target_signature

    # Bound check: if max_const_fold_elements is smaller than output (1*18*6*6=648), do not fold
    spec_small_bound = make_default_oracle_spec(
        "D1_CONV_ODD_TILE", gate=GatePolicy(enable_const_fold=True, max_const_fold_elements=100)
    )
    res_bound = CompilerEmulatorOracle(spec_small_bound).evaluate_proto(const_d1)
    assert res_bound.exit_code == 1
    assert res_bound.signature == spec_small_bound.target_signature


# ------------------------------------------------------------------
# D1..D8 Defect Predicate Tests
# ------------------------------------------------------------------
def test_d1_conv_odd_tile_positive_and_negative() -> None:
    oracle = CompilerEmulatorOracle(make_default_oracle_spec("D1_CONV_ODD_TILE"))

    res_pos = oracle.evaluate_proto(
        _build_d1_conv_model(channels=18, spatial=13, stride=2, group=2)
    )
    assert res_pos.exit_code == 1
    assert res_pos.signature == "E_TYPHOON_SIM_CONV_ODD_TILE"

    # Aligned channels (16 % 16 == 0) -> OK
    assert oracle.evaluate_proto(_build_d1_conv_model(channels=16, spatial=13)).exit_code == 0
    # Even spatial (14) -> OK
    assert oracle.evaluate_proto(_build_d1_conv_model(channels=18, spatial=14)).exit_code == 0
    # Small spatial (11 < 13) -> OK
    assert oracle.evaluate_proto(_build_d1_conv_model(channels=18, spatial=11)).exit_code == 0
    # Group == 1 -> OK
    assert (
        oracle.evaluate_proto(_build_d1_conv_model(channels=18, spatial=13, group=1)).exit_code == 0
    )


def test_d2_fusion_sink_escape_rules() -> None:
    spec = make_default_oracle_spec("D2_FUSION_SINK_ESCAPE")
    oracle = CompilerEmulatorOracle(spec)

    # Full 4-node Conv->Add(bcast)->Relu->Sigmoid triggers
    res = oracle.evaluate_proto(_build_d2_fusion_model(with_sink=True, sink_op="Sigmoid"))
    assert res.exit_code == 1
    assert res.signature == "E_TYPHOON_SIM_FUSION_L1_OVERFLOW"

    # Truncating after Relu (no on-chip sink) inhibits bug
    no_sink = _build_d2_fusion_model(with_sink=False)
    assert oracle.evaluate_proto(no_sink).exit_code == 0

    # Identity sink alone does not satisfy on-chip sink when forbid_identity_sink=True
    id_sink = _build_d2_fusion_model(with_sink=True, sink_op="Identity")
    assert oracle.evaluate_proto(id_sink).exit_code == 0

    # Escaping internal Conv output to graph.output inhibits fusion
    escaped = _build_d2_fusion_model(with_sink=True, escape_conv=True)
    assert oracle.evaluate_proto(escaped).exit_code == 0

    # Disabling escape inhibition (Probe D) restores trigger on truncated & escaped models
    spec_no_esc = make_default_oracle_spec(
        "D2_FUSION_SINK_ESCAPE", gate=GatePolicy(enable_escape_inhibition=False)
    )
    oracle_no_esc = CompilerEmulatorOracle(spec_no_esc)
    assert oracle_no_esc.evaluate_proto(no_sink).exit_code == 1
    assert oracle_no_esc.evaluate_proto(escaped).exit_code == 1

    # Non-broadcast Add does not trigger
    assert oracle.evaluate_proto(_build_d2_fusion_model(channel_broadcast=False)).exit_code == 0


def test_d3_asym_broadcast_3op() -> None:
    oracle = CompilerEmulatorOracle(make_default_oracle_spec("D3_ASYM_BROADCAST_3OP"))

    res = oracle.evaluate_proto(_build_d3_asym_bcast_model())
    assert res.exit_code == 1
    assert res.signature == "E_TYPHOON_SIM_ASYM_BCAST_3OP"

    # Wrong Transpose perm -> OK
    assert oracle.evaluate_proto(_build_d3_asym_bcast_model(perm=[0, 1, 2, 3])).exit_code == 0
    # Unidirectional broadcast -> OK
    assert oracle.evaluate_proto(_build_d3_asym_bcast_model(bidirectional=False)).exit_code == 0


def test_d4_dynamic_reshape_val() -> None:
    oracle = CompilerEmulatorOracle(make_default_oracle_spec("D4_DYNAMIC_RESHAPE_VAL"))

    # Static initializer shape
    res_static = oracle.evaluate_proto(_build_d4_reshape_model(target_dim=37, dynamic_shape=False))
    assert res_static.exit_code == 1
    assert res_static.signature == "E_TYPHOON_SIM_RESHAPE_PRIME_DIM"

    # Dynamic Shape->Gather->Div->Concat->Reshape with symbolic batch dim "N"
    res_dyn = oracle.evaluate_proto(
        _build_d4_reshape_model(target_dim=37, dynamic_shape=True, symbolic_batch=True)
    )
    assert res_dyn.exit_code == 1
    assert res_dyn.signature == "E_TYPHOON_SIM_RESHAPE_PRIME_DIM"

    # Different non-target dim -> OK
    assert (
        oracle.evaluate_proto(_build_d4_reshape_model(target_dim=36, dynamic_shape=True)).exit_code
        == 0
    )


def test_d5_split_nonzero_slot() -> None:
    oracle = CompilerEmulatorOracle(make_default_oracle_spec("D5_SPLIT_NONZERO_SLOT"))

    res = oracle.evaluate_proto(_build_d5_split_model(slot2_len=5, use_slot=2))
    assert res.exit_code == 1
    assert res.signature == "E_TYPHOON_SIM_SPLIT_ODD_SLOT"

    # Even slot2 length -> OK
    assert oracle.evaluate_proto(_build_d5_split_model(slot2_len=4, use_slot=2)).exit_code == 0
    # Slot 1 instead of slot 2 -> OK
    assert oracle.evaluate_proto(_build_d5_split_model(slot2_len=5, use_slot=1)).exit_code == 0


def test_d6_qdq_scale_drift() -> None:
    oracle = CompilerEmulatorOracle(make_default_oracle_spec("D6_QDQ_SCALE_DRIFT"))

    # uint8 IO passes Stage 0 and triggers D6 (ratio 10 >= 8, zp_in=5 != 0)
    res = oracle.evaluate_proto(_build_d6_qdq_model(scale_in=0.1, scale_out=0.01, zp_in=5))
    assert res.exit_code == 1
    assert res.signature == "E_TYPHOON_SIM_QDQ_SCALE_DRIFT"

    # Small scale ratio -> OK
    assert (
        oracle.evaluate_proto(_build_d6_qdq_model(scale_in=0.1, scale_out=0.05, zp_in=5)).exit_code
        == 0
    )
    # Zero ZPs -> OK
    assert (
        oracle.evaluate_proto(
            _build_d6_qdq_model(scale_in=0.1, scale_out=0.01, zp_in=0, zp_out=0)
        ).exit_code
        == 0
    )
    # Escaped Conv output inhibits QDQ fusion -> OK
    assert (
        oracle.evaluate_proto(
            _build_d6_qdq_model(scale_in=0.1, scale_out=0.01, zp_in=5, escape_conv=True)
        ).exit_code
        == 0
    )


def test_d7_subgraph_capture_crash() -> None:
    oracle = CompilerEmulatorOracle(make_default_oracle_spec("D7_SUBGRAPH_CAPTURE_CRASH"))

    res = oracle.evaluate_proto(_build_d7_subgraph_model(capture_dim=19))
    assert res.exit_code == 1
    assert res.signature == "E_TYPHOON_SIM_SUBGRAPH_CAPTURE"

    # Aligned dim (16) -> OK
    assert oracle.evaluate_proto(_build_d7_subgraph_model(capture_dim=16)).exit_code == 0
    # Outer constant capture -> OK
    assert (
        oracle.evaluate_proto(
            _build_d7_subgraph_model(capture_dim=19, outer_const_capture=True)
        ).exit_code
        == 0
    )


def test_d8_e2e_fp16_accum_overflow() -> None:
    oracle = CompilerEmulatorOracle(make_default_oracle_spec("D8_E2E_FP16_ACCUM_OVERFLOW"))

    # ReduceSum >= 33 -> Mul(1.0) triggers via ReferenceEvaluator
    res_sum = oracle.evaluate_proto(
        _build_d8_e2e_model(op_type="ReduceSum", reduce_dim=35, mul_scale=1.0)
    )
    assert res_sum.exit_code == 1
    assert res_sum.signature == "E_E2E_NUMERIC_MISMATCH_FP16_ACCUM"

    # Softmax >= 33 -> Mul(1.0) triggers via ReferenceEvaluator
    res_sm = oracle.evaluate_proto(
        _build_d8_e2e_model(op_type="Softmax", reduce_dim=64, mul_scale=1.0)
    )
    assert res_sm.exit_code == 1
    assert res_sm.signature == "E_E2E_NUMERIC_MISMATCH_FP16_ACCUM"

    # Shrinking reduction dim below 33 -> OK
    assert (
        oracle.evaluate_proto(
            _build_d8_e2e_model(op_type="ReduceSum", reduce_dim=32, mul_scale=1.0)
        ).exit_code
        == 0
    )
    # Multiplying by 0 zeroes out E2E numerical difference -> OK
    assert (
        oracle.evaluate_proto(
            _build_d8_e2e_model(op_type="ReduceSum", reduce_dim=35, mul_scale=0.0)
        ).exit_code
        == 0
    )

    # Large model (> 32 nodes) triggers via local E2E slice quickly
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 35])
    nodes = []
    prev = "x"
    for i in range(36):
        nxt = f"id_{i}"
        nodes.append(helper.make_node("Identity", [prev], [nxt], name=f"n_id_{i}"))
        prev = nxt
    inits = [
        numpy_helper.from_array(np.array([-1], dtype=np.int64), name="axes"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="scale"),
    ]
    nodes.append(helper.make_node("ReduceSum", [prev, "axes"], ["red_out"], keepdims=1))
    nodes.append(helper.make_node("Mul", ["red_out", "scale"], ["y"]))
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1])
    large_d8 = _make_model(nodes, [x], [y], initializers=inits)
    res_large = oracle.evaluate_proto(large_d8)
    assert res_large.exit_code == 1
    assert res_large.signature == "E_E2E_NUMERIC_MISMATCH_FP16_ACCUM"


def test_stage1_recursive_dce_across_if_subgraph() -> None:
    # Inner MatMul inside If is dead (not connected to then_branch output) -> D7 must not trigger
    w_inner = numpy_helper.from_array(np.ones((19, 8), dtype=np.float32) * 0.1, name="w_inner")
    dead_mm = helper.make_node("MatMul", ["cap_x", "w_inner"], ["dead_mm_out"], name="dead_mm")
    live_const = numpy_helper.from_array(np.ones((1, 8), dtype=np.float32), name="live_c")
    live_id = helper.make_node("Identity", ["live_c"], ["then_y"], name="live_id")
    then_out = helper.make_tensor_value_info("then_y", TensorProto.FLOAT, [1, 8])
    then_g = helper.make_graph(
        [dead_mm, live_id], "then_g", [], [then_out], initializer=[w_inner, live_const]
    )

    else_w = numpy_helper.from_array(np.zeros((1, 8), dtype=np.float32), name="else_zero")
    else_node = helper.make_node("Identity", ["else_zero"], ["else_y"], name="inner_id")
    else_out = helper.make_tensor_value_info("else_y", TensorProto.FLOAT, [1, 8])
    else_g = helper.make_graph([else_node], "else_g", [], [else_out], initializer=[else_w])

    cond_init = numpy_helper.from_array(np.array(True, dtype=np.bool_), name="cond")
    cap_in = helper.make_tensor_value_info("cap_x", TensorProto.FLOAT, [1, 19])
    if_node = helper.make_node(
        "If", ["cond"], ["y"], then_branch=then_g, else_branch=else_g, name="if0"
    )
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    model = _make_model([if_node], [cap_in], [y], initializers=[cond_init])

    oracle_dce = CompilerEmulatorOracle(
        make_default_oracle_spec("D7_SUBGRAPH_CAPTURE_CRASH", gate=GatePolicy(enable_dce=True))
    )
    assert oracle_dce.evaluate_proto(model).exit_code == 0

    oracle_no_dce = CompilerEmulatorOracle(
        make_default_oracle_spec("D7_SUBGRAPH_CAPTURE_CRASH", gate=GatePolicy(enable_dce=False))
    )
    assert oracle_no_dce.evaluate_proto(model).exit_code == 1


# ------------------------------------------------------------------
# Sanity Verification Gate Tests
# ------------------------------------------------------------------
def test_verify_search_case_pass_and_fail(tmp_path: Path) -> None:
    spec = make_default_oracle_spec("D1_CONV_ODD_TILE")
    spec_path = tmp_path / "oracle_spec.json"
    save_oracle_spec(spec, spec_path)

    gt_model = _build_d1_conv_model()
    gt_path = tmp_path / "ground_truth.onnx"
    onnx.save(gt_model, str(gt_path))

    # Build a slightly larger input model (Identity -> Conv -> Relu)
    in_model = _build_d1_conv_model()
    in_path = tmp_path / "input.onnx"
    onnx.save(in_model, str(in_path))

    case = SearchCase(
        case_id="sanity_ok",
        host_kind="unit",
        defect_id="D1_CONV_ODD_TILE",
        seed=0,
        input_model_path=in_path,
        ground_truth_model_path=gt_path,
        initial_nodes=1,
        ground_truth_nodes=1,
        oracle_spec_path=spec_path,
    )
    ok, msg = verify_search_case(case)
    assert ok, msg

    # Ground truth with > 5 nodes must fail sanity gate
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 18, 13, 13])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 18, 6, 6])
    w_init = numpy_helper.from_array(np.ones((18, 9, 3, 3), dtype=np.float32) * 0.05, name="w")
    nodes = [
        helper.make_node("Identity", ["x"], ["t1"]),
        helper.make_node("Identity", ["t1"], ["t2"]),
        helper.make_node("Identity", ["t2"], ["t3"]),
        helper.make_node("Identity", ["t3"], ["t4"]),
        helper.make_node("Identity", ["t4"], ["t5"]),
        helper.make_node("Conv", ["t5", "w"], ["y"], strides=[2, 2], group=2, kernel_shape=[3, 3]),
    ]
    big_gt = _make_model(nodes, [x], [y], initializers=[w_init])
    big_gt_path = tmp_path / "big_gt.onnx"
    onnx.save(big_gt, str(big_gt_path))

    bad_case = SearchCase(
        case_id="sanity_too_big_gt",
        host_kind="unit",
        defect_id="D1_CONV_ODD_TILE",
        seed=0,
        input_model_path=in_path,
        ground_truth_model_path=big_gt_path,
        initial_nodes=1,
        ground_truth_nodes=6,
        oracle_spec_path=spec_path,
    )
    ok_bad, msg_bad = verify_search_case(bad_case)
    assert not ok_bad
    assert "not in [1, 5]" in msg_bad
