"""5-stage simulated hardware compiler pipeline oracle (Stage 0 -> Stage 4)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference
from onnx.reference import ReferenceEvaluator

from basecase_search.contracts import GatePolicy, OracleSpec
from basecase_search.oracles.spec import DEFAULT_PREDICATE_PARAMS

_FORBIDDEN_IO_DTYPES: frozenset[int] = frozenset(
    {
        TensorProto.INT64,
        TensorProto.UINT64,
        TensorProto.BOOL,
        TensorProto.STRING,
        TensorProto.COMPLEX64,
        TensorProto.COMPLEX128,
    }
)

_CONTROL_FLOW_OPS: frozenset[str] = frozenset({"If", "Loop", "Scan"})

_ONNX_TO_NP_DTYPE: dict[int, np.dtype[Any]] = {
    TensorProto.FLOAT: np.dtype(np.float32),
    TensorProto.FLOAT16: np.dtype(np.float16),
    TensorProto.DOUBLE: np.dtype(np.float64),
    TensorProto.INT64: np.dtype(np.int64),
    TensorProto.INT32: np.dtype(np.int32),
    TensorProto.INT16: np.dtype(np.int16),
    TensorProto.INT8: np.dtype(np.int8),
    TensorProto.UINT8: np.dtype(np.uint8),
    TensorProto.UINT16: np.dtype(np.uint16),
    TensorProto.UINT32: np.dtype(np.uint32),
    TensorProto.UINT64: np.dtype(np.uint64),
    TensorProto.BOOL: np.dtype(np.bool_),
}

ShapeTuple = tuple[int | str | None, ...]


@dataclass(frozen=True)
class OracleResult:
    """Outcome of running the simulated compiler oracle on one candidate model."""

    exit_code: int
    signature: str | None
    stdout: str
    stderr: str


@dataclass(frozen=True)
class _TensorMeta:
    shape: ShapeTuple | None
    elem_type: int | None


@dataclass(frozen=True)
class _FusedConvAddRelu:
    conv: onnx.NodeProto
    add: onnx.NodeProto
    relu: onnx.NodeProto
    conv_out: str
    bias_input: str
    add_out: str
    relu_out: str
    internal_escaped: bool
    has_onchip_sink_any: bool
    has_onchip_sink_non_identity: bool


@dataclass(frozen=True)
class _FusedQDQConv:
    dq: onnx.NodeProto
    conv: onnx.NodeProto
    q: onnx.NodeProto
    dq_out: str
    conv_out: str
    internal_escaped: bool


@dataclass
class _GraphIR:
    graph: onnx.GraphProto
    tensor_meta: dict[str, _TensorMeta]
    live_nodes: list[onnx.NodeProto]
    runtime_nodes: list[onnx.NodeProto]
    folded_node_ids: set[int]
    const_names: set[str]
    resolved_const_values: dict[str, np.ndarray]
    partial_shape_values: dict[str, list[int | None]]
    producer: dict[str, onnx.NodeProto]
    consumers: dict[str, list[onnx.NodeProto]]
    subgraphs: dict[tuple[int, str], _GraphIR] = field(default_factory=dict)
    fused_conv_add_relu: list[_FusedConvAddRelu] = field(default_factory=list)
    fused_qdq_conv: list[_FusedQDQConv] = field(default_factory=list)


def _ok_result() -> OracleResult:
    return OracleResult(exit_code=0, signature=None, stdout="typhoon-sim: OK\n", stderr="")


def _fail_result(signature: str, detail: str = "") -> OracleResult:
    out = f"onnx-reduce-target: {signature}\n"
    if detail:
        out += f"{detail}\n"
    return OracleResult(exit_code=1, signature=signature, stdout=out, stderr="")


def _error_result(detail: str) -> OracleResult:
    return OracleResult(
        exit_code=125, signature=None, stdout="", stderr=f"oracle-error: {detail}\n"
    )


def _extract_vi_meta(vi: onnx.ValueInfoProto) -> _TensorMeta:
    if not vi.type.HasField("tensor_type"):
        return _TensorMeta(shape=None, elem_type=None)
    tt = vi.type.tensor_type
    elem_type = tt.elem_type if tt.elem_type != TensorProto.UNDEFINED else None
    if not tt.HasField("shape"):
        return _TensorMeta(shape=None, elem_type=elem_type)
    dims: list[int | str | None] = []
    for dim in tt.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param") and dim.dim_param:
            dims.append(dim.dim_param)
        else:
            dims.append(None)
    return _TensorMeta(shape=tuple(dims), elem_type=elem_type)


def _is_scalar_or_unknown_output(vi: onnx.ValueInfoProto) -> bool:
    if not vi.type.HasField("tensor_type"):
        return True
    tt = vi.type.tensor_type
    if not tt.HasField("shape"):
        return True
    dims = tt.shape.dim
    if len(dims) == 0:
        return True
    return all(dim.dim_value <= 0 and not dim.dim_param for dim in dims)


def _get_int_attr(node: onnx.NodeProto, name: str, default: int) -> int:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.INT:
            return int(attr.i)
    return default


def _get_ints_attr(
    node: onnx.NodeProto, name: str, default: tuple[int, ...] = ()
) -> tuple[int, ...]:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.INTS:
            return tuple(int(x) for x in attr.ints)
    return default


def _extract_constant_node_array(
    node: onnx.NodeProto, max_elements: int | None = None
) -> tuple[np.ndarray | None, _TensorMeta]:
    for attr in node.attribute:
        if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
            dims = tuple(int(d) for d in attr.t.dims)
            numel = int(math.prod(dims)) if dims else 1
            meta = _TensorMeta(shape=dims, elem_type=int(attr.t.data_type))
            if max_elements is not None and numel > max_elements:
                return None, meta
            return numpy_helper.to_array(attr.t), meta
        if attr.name == "value_int" and attr.type == onnx.AttributeProto.INT:
            arr = np.array(int(attr.i), dtype=np.int64)
            return arr, _TensorMeta(shape=(), elem_type=TensorProto.INT64)
        if attr.name == "value_ints" and attr.type == onnx.AttributeProto.INTS:
            arr = np.array([int(x) for x in attr.ints], dtype=np.int64)
            return arr, _TensorMeta(shape=arr.shape, elem_type=TensorProto.INT64)
        if attr.name == "value_float" and attr.type == onnx.AttributeProto.FLOAT:
            arr = np.array(float(attr.f), dtype=np.float32)
            return arr, _TensorMeta(shape=(), elem_type=TensorProto.FLOAT)
        if attr.name == "value_floats" and attr.type == onnx.AttributeProto.FLOATS:
            arr = np.array([float(x) for x in attr.floats], dtype=np.float32)
            return arr, _TensorMeta(shape=arr.shape, elem_type=TensorProto.FLOAT)
    return None, _TensorMeta(shape=None, elem_type=None)


def _tensor_num_elements(shape: ShapeTuple | None) -> int | None:
    if shape is None:
        return None
    if len(shape) == 0:
        return 1
    prod = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            return None
        prod *= dim
    return prod


def _concrete_shape(shape: ShapeTuple | None) -> tuple[int, ...] | None:
    if shape is None:
        return None
    result: list[int] = []
    for dim in shape:
        if not isinstance(dim, int) or dim <= 0:
            return None
        result.append(dim)
    return tuple(result)


def _try_eval_fast_const_op(
    node: onnx.NodeProto,
    inputs: list[np.ndarray],
    opset_version: int,
) -> list[np.ndarray] | None:
    """Fast pure-NumPy evaluator for common shape and elementwise constant ops."""
    op = node.op_type
    try:
        if op == "Identity":
            return [inputs[0].copy()]
        if op == "Cast":
            to_type = _get_int_attr(node, "to", TensorProto.FLOAT)
            np_dtype = _ONNX_TO_NP_DTYPE.get(to_type)
            if np_dtype is not None:
                return [inputs[0].astype(np_dtype)]
        if op == "Gather":
            axis = _get_int_attr(node, "axis", 0)
            return [np.take(inputs[0], inputs[1].astype(np.int64), axis=axis)]
        if op == "Unsqueeze":
            axes = (
                tuple(int(x) for x in inputs[1].reshape(-1))
                if len(inputs) > 1
                else _get_ints_attr(node, "axes")
            )
            arr = inputs[0]
            out_rank = arr.ndim + len(axes)
            norm_axes = sorted(a if a >= 0 else a + out_rank for a in axes)
            for ax in norm_axes:
                arr = np.expand_dims(arr, axis=ax)
            return [arr]
        if op == "Squeeze":
            axes = (
                tuple(int(x) for x in inputs[1].reshape(-1))
                if len(inputs) > 1
                else _get_ints_attr(node, "axes")
            )
            if axes:
                return [np.squeeze(inputs[0], axis=axes)]
            return [np.squeeze(inputs[0])]
        if op == "Concat":
            axis = _get_int_attr(node, "axis", 0)
            return [np.concatenate(inputs, axis=axis)]
        if op == "Reshape":
            target = [int(x) for x in inputs[1].reshape(-1)]
            allowzero = _get_int_attr(node, "allowzero", 0)
            if allowzero == 0:
                in_shape = inputs[0].shape
                for idx, val in enumerate(target):
                    if val == 0 and idx < len(in_shape):
                        target[idx] = int(in_shape[idx])
            return [np.reshape(inputs[0], target)]
        if op == "Add":
            return [np.add(inputs[0], inputs[1])]
        if op == "Sub":
            return [np.subtract(inputs[0], inputs[1])]
        if op == "Mul":
            return [np.multiply(inputs[0], inputs[1])]
        if op == "Div":
            if np.issubdtype(inputs[0].dtype, np.integer) and np.issubdtype(
                inputs[1].dtype, np.integer
            ):
                return [np.trunc(inputs[0] / inputs[1]).astype(inputs[0].dtype)]
            return [np.divide(inputs[0], inputs[1])]
        if op == "Floor":
            return [np.floor(inputs[0])]
        if op == "Slice" and len(inputs) >= 3:
            data = inputs[0]
            starts = [int(x) for x in inputs[1].reshape(-1)]
            ends = [int(x) for x in inputs[2].reshape(-1)]
            axes = (
                [int(x) for x in inputs[3].reshape(-1)]
                if len(inputs) >= 4
                else list(range(len(starts)))
            )
            steps = (
                [int(x) for x in inputs[4].reshape(-1)] if len(inputs) >= 5 else [1] * len(starts)
            )
            slices: list[slice] = [slice(None)] * data.ndim
            for ax, st, en, sp in zip(axes, starts, ends, steps, strict=False):
                norm_ax = ax if ax >= 0 else ax + data.ndim
                slices[norm_ax] = slice(st, en, sp)
            return [data[tuple(slices)]]
        if op == "Equal":
            return [np.equal(inputs[0], inputs[1])]
        if op == "Where":
            return [np.where(inputs[0], inputs[1], inputs[2])]
        if op == "Neg":
            return [np.negative(inputs[0])]
    except Exception:
        return None

    # Fallback to ReferenceEvaluator for arbitrary small ONNX ops
    try:
        in_vis = []
        feed: dict[str, np.ndarray] = {}
        node_copy = copy.deepcopy(node)
        for idx, (inp_name, arr) in enumerate(zip(node.input, inputs, strict=False)):
            if not inp_name:
                continue
            safe_name = f"in_{idx}"
            node_copy.input[idx] = safe_name
            dtype_proto = helper.np_dtype_to_tensor_dtype(arr.dtype)
            in_vis.append(helper.make_tensor_value_info(safe_name, dtype_proto, list(arr.shape)))
            feed[safe_name] = arr
        out_vis = []
        for idx, out_name in enumerate(node.output):
            if not out_name:
                continue
            safe_out = f"out_{idx}"
            node_copy.output[idx] = safe_out
            out_vis.append(helper.make_tensor_value_info(safe_out, TensorProto.UNDEFINED, None))
        mini_graph = helper.make_graph([node_copy], "const_fold_node", in_vis, out_vis)
        mini_model = helper.make_model(
            mini_graph, opset_imports=[helper.make_opsetid("", opset_version)]
        )
        evaluator = ReferenceEvaluator(mini_model)
        outputs = evaluator.run(None, feed)
        return [np.asarray(o) for o in outputs]
    except Exception:
        return None


def _propagate_partial_shape_op(
    node: onnx.NodeProto,
    partial_shapes: dict[str, list[int | None]],
    resolved_const: dict[str, np.ndarray],
) -> list[int | None] | None:
    """Propagate 1D partially-known int64 shape vectors through common dynamic shape ops."""
    op = node.op_type

    def _as_vec(name: str) -> list[int | None] | None:
        if name in resolved_const:
            arr = resolved_const[name]
            if arr.ndim <= 1 and np.issubdtype(arr.dtype, np.integer):
                return [int(x) for x in arr.reshape(-1)]
        if name in partial_shapes:
            return list(partial_shapes[name])
        return None

    try:
        if op == "Identity":
            return _as_vec(node.input[0])
        if op == "Cast":
            to_type = _get_int_attr(node, "to", TensorProto.UNDEFINED)
            if to_type not in {
                TensorProto.INT64,
                TensorProto.INT32,
                TensorProto.INT16,
                TensorProto.INT8,
                TensorProto.UINT8,
                TensorProto.UINT16,
                TensorProto.UINT32,
                TensorProto.UINT64,
            }:
                return None
            return _as_vec(node.input[0])
        if op == "Unsqueeze":
            return _as_vec(node.input[0])
        if op == "Squeeze":
            return _as_vec(node.input[0])
        if op == "Gather":
            vec = _as_vec(node.input[0])
            idx_arr = resolved_const.get(node.input[1])
            if vec is None or idx_arr is None:
                return None
            out: list[int | None] = []
            for raw_idx in idx_arr.reshape(-1):
                idx = int(raw_idx)
                if idx < 0:
                    idx += len(vec)
                if 0 <= idx < len(vec):
                    out.append(vec[idx])
                else:
                    out.append(None)
            return out
        if op == "Concat":
            out_cat: list[int | None] = []
            for inp in node.input:
                vec = _as_vec(inp)
                if vec is None:
                    return None
                out_cat.extend(vec)
            return out_cat
        if op == "Slice" and len(node.input) >= 3:
            vec = _as_vec(node.input[0])
            st = resolved_const.get(node.input[1])
            en = resolved_const.get(node.input[2])
            if vec is None or st is None or en is None:
                return None
            start = int(st.reshape(-1)[0])
            end = int(en.reshape(-1)[0])
            step = (
                int(resolved_const[node.input[4]].reshape(-1)[0])
                if len(node.input) >= 5 and node.input[4] in resolved_const
                else 1
            )
            return vec[start:end:step]
        if op in {"Add", "Sub", "Mul", "Div"} and len(node.input) == 2:
            v0 = _as_vec(node.input[0])
            v1 = _as_vec(node.input[1])
            if v0 is None or v1 is None:
                return None
            max_len = max(len(v0), len(v1))
            if len(v0) == 1:
                v0 = v0 * max_len
            if len(v1) == 1:
                v1 = v1 * max_len
            if len(v0) != len(v1):
                return None
            res: list[int | None] = []
            for a, b in zip(v0, v1, strict=True):
                if a is None or b is None:
                    res.append(None)
                elif op == "Add":
                    res.append(a + b)
                elif op == "Sub":
                    res.append(a - b)
                elif op == "Mul":
                    res.append(a * b)
                elif op == "Div" and b != 0:
                    res.append(int(a / b))
                else:
                    res.append(None)
            return res
    except Exception:
        return None
    return None


def _resolve_reshape_output_shape(
    input_shape: ShapeTuple | None,
    target_vec: list[int | None],
    allowzero: int,
) -> ShapeTuple:
    resolved: list[int | str | None] = []
    neg_one_idx: int | None = None
    for idx, val in enumerate(target_vec):
        if val is None:
            resolved.append(None)
        elif val == 0 and allowzero == 0:
            if input_shape is not None and idx < len(input_shape):
                resolved.append(input_shape[idx])
            else:
                resolved.append(None)
        elif val == -1:
            neg_one_idx = idx
            resolved.append(None)
        else:
            resolved.append(int(val))

    if neg_one_idx is not None and input_shape is not None:
        total_in = _tensor_num_elements(input_shape)
        if total_in is not None:
            known_prod = 1
            all_other_known = True
            for idx, dim in enumerate(resolved):
                if idx == neg_one_idx:
                    continue
                if isinstance(dim, int) and dim > 0:
                    known_prod *= dim
                else:
                    all_other_known = False
                    break
            if all_other_known and known_prod > 0 and total_in % known_prod == 0:
                resolved[neg_one_idx] = total_in // known_prod
    return tuple(resolved)


class CompilerEmulatorOracle:
    """Deterministic 5-stage hardware compiler emulator oracle."""

    def __init__(self, spec: OracleSpec) -> None:
        self.spec = spec

    def evaluate_path(self, model_path: Path) -> OracleResult:
        """Load an ONNX model from disk and evaluate all 5 compiler stages."""
        path = Path(model_path)
        if not path.is_file():
            return _error_result(f"model path does not exist: {path}")
        try:
            model = onnx.load(str(path))
        except Exception as exc:
            return _error_result(f"failed to load ONNX model {path}: {exc}")
        return self.evaluate_proto(model)

    def evaluate_proto(self, model: onnx.ModelProto) -> OracleResult:
        """Evaluate an in-memory ONNX ModelProto through Stages 0..4."""
        gate = self.spec.gate

        # ---------------- Stage 0: FrontendGate ----------------
        stage0_err, inferred_model = self._run_stage0_frontend_gate(model, gate)
        if stage0_err is not None:
            return stage0_err

        opset_version = 18
        for imp in inferred_model.opset_import:
            if imp.domain in ("", "ai.onnx"):
                opset_version = int(imp.version)
                break

        # ---------------- Stage 1: Recursive DCE & Bounded ConstFold ----------------
        root_ir = self._run_stage1_dce_and_const_fold(
            graph=inferred_model.graph,
            gate=gate,
            opset_version=opset_version,
            outer_meta={},
            outer_const_names=set(),
            outer_const_values={},
            outer_partial_shapes={},
        )

        # ---------------- Stage 2: Fusion & Boundary-Escape Analysis ----------------
        self._run_stage2_fusion_and_escape(root_ir, gate)

        # ---------------- Stage 3 / Stage 4: Defect Predicates ----------------
        defect_id = self.spec.defect_id
        params = dict(DEFAULT_PREDICATE_PARAMS.get(defect_id, {}))
        params.update(self.spec.predicate_params)

        if defect_id == "D1_CONV_ODD_TILE":
            return self._check_d1_conv_odd_tile(root_ir, params)
        if defect_id == "D2_FUSION_SINK_ESCAPE":
            return self._check_d2_fusion_sink_escape(root_ir, gate, params)
        if defect_id == "D3_ASYM_BROADCAST_3OP":
            return self._check_d3_asym_broadcast_3op(root_ir, params)
        if defect_id == "D4_DYNAMIC_RESHAPE_VAL":
            return self._check_d4_dynamic_reshape_val(root_ir, params)
        if defect_id == "D5_SPLIT_NONZERO_SLOT":
            return self._check_d5_split_nonzero_slot(root_ir, params)
        if defect_id == "D6_QDQ_SCALE_DRIFT":
            return self._check_d6_qdq_scale_drift(root_ir, gate, params)
        if defect_id == "D7_SUBGRAPH_CAPTURE_CRASH":
            return self._check_d7_subgraph_capture_crash(root_ir, params)
        if defect_id == "D8_E2E_FP16_ACCUM_OVERFLOW":
            return self._check_d8_e2e_fp16_accum_overflow(
                inferred_model, root_ir, opset_version, params
            )
        return _error_result(f"unknown defect_id: {defect_id!r}")

    # ------------------------------------------------------------------
    # Stage 0
    # ------------------------------------------------------------------
    def _run_stage0_frontend_gate(
        self, model: onnx.ModelProto, gate: GatePolicy
    ) -> tuple[OracleResult | None, onnx.ModelProto]:
        try:
            onnx.checker.check_model(model)
        except Exception as exc:
            return _fail_result("E_INVALID_ONNX", str(exc)), model

        initializer_names = {init.name for init in model.graph.initializer}
        exempt_inputs = set(gate.exempt_input_names)
        exempt_outputs = set(gate.exempt_output_names)

        if gate.forbid_non_float_quant_io:
            for vi in model.graph.input:
                if vi.name in initializer_names or vi.name in exempt_inputs:
                    continue
                if vi.type.HasField("tensor_type"):
                    elem_type = vi.type.tensor_type.elem_type
                    if elem_type in _FORBIDDEN_IO_DTYPES:
                        return (
                            _fail_result(
                                "E_FRONTEND_UNSUPPORTED_IO_DTYPE",
                                f"unsupported graph input dtype: {vi.name} ({elem_type})",
                            ),
                            model,
                        )
            for vi in model.graph.output:
                if vi.name in exempt_outputs:
                    continue
                if vi.type.HasField("tensor_type"):
                    elem_type = vi.type.tensor_type.elem_type
                    if elem_type in _FORBIDDEN_IO_DTYPES:
                        return (
                            _fail_result(
                                "E_FRONTEND_UNSUPPORTED_IO_DTYPE",
                                f"unsupported graph output dtype: {vi.name} ({elem_type})",
                            ),
                            model,
                        )

        if gate.forbid_scalar_or_unknown_io:
            for vi in model.graph.output:
                if vi.name in exempt_outputs:
                    continue
                if _is_scalar_or_unknown_output(vi):
                    return (
                        _fail_result(
                            "E_FRONTEND_SCALAR_OR_DYNAMIC_IO",
                            f"scalar or missing-shape graph output: {vi.name}",
                        ),
                        model,
                    )

        inferred = model
        try:
            inferred = shape_inference.infer_shapes(model, check_type=True, strict_mode=False)
        except Exception:
            try:
                inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
            except Exception:
                inferred = model

        return None, inferred

    # ------------------------------------------------------------------
    # Stage 1
    # ------------------------------------------------------------------
    def _collect_live_indices_and_captures(
        self, graph: onnx.GraphProto, enable_dce: bool
    ) -> tuple[set[int], set[str], dict[tuple[int, str], set[int]]]:
        """Recursively compute live node indices and outer-scope implicit captures."""
        local_defined: set[str] = (
            {vi.name for vi in graph.input if vi.name}
            | {init.name for init in graph.initializer if init.name}
            | {out for node in graph.node for out in node.output if out}
        )
        producer_idx: dict[str, int] = {}
        for idx, node in enumerate(graph.node):
            for out in node.output:
                if out:
                    producer_idx[out] = idx

        sub_live_map: dict[tuple[int, str], set[int]] = {}
        node_captures: dict[int, set[str]] = {}

        if not enable_dce:
            live_indices = set(range(len(graph.node)))
            captures: set[str] = set()
            for idx, node in enumerate(graph.node):
                for inp in node.input:
                    if inp and inp not in local_defined:
                        captures.add(inp)
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        sub_live, sub_caps, _ = self._collect_live_indices_and_captures(
                            attr.g, enable_dce=False
                        )
                        sub_live_map[(idx, attr.name)] = sub_live
                        for cap in sub_caps:
                            if cap not in local_defined:
                                captures.add(cap)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for sub_idx, sub_g in enumerate(attr.graphs):
                            sub_live, sub_caps, _ = self._collect_live_indices_and_captures(
                                sub_g, enable_dce=False
                            )
                            sub_live_map[(idx, f"{attr.name}[{sub_idx}]")] = sub_live
                            for cap in sub_caps:
                                if cap not in local_defined:
                                    captures.add(cap)
            return live_indices, captures, sub_live_map

        needed: set[str] = {out.name for out in graph.output if out.name}
        live_indices = set()
        queue: list[str] = list(needed)
        visited_names: set[str] = set(needed)

        while queue:
            name = queue.pop()
            idx = producer_idx.get(name)
            if idx is None or idx in live_indices:
                continue
            live_indices.add(idx)
            node = graph.node[idx]
            for inp in node.input:
                if inp and inp not in visited_names:
                    visited_names.add(inp)
                    queue.append(inp)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    sub_live, sub_caps, _ = self._collect_live_indices_and_captures(
                        attr.g, enable_dce=True
                    )
                    sub_live_map[(idx, attr.name)] = sub_live
                    node_captures.setdefault(idx, set()).update(sub_caps)
                    for cap in sub_caps:
                        if cap and cap not in visited_names:
                            visited_names.add(cap)
                            queue.append(cap)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub_idx, sub_g in enumerate(attr.graphs):
                        sub_live, sub_caps, _ = self._collect_live_indices_and_captures(
                            sub_g, enable_dce=True
                        )
                        sub_live_map[(idx, f"{attr.name}[{sub_idx}]")] = sub_live
                        node_captures.setdefault(idx, set()).update(sub_caps)
                        for cap in sub_caps:
                            if cap and cap not in visited_names:
                                visited_names.add(cap)
                                queue.append(cap)

        # Any name required by live nodes (or their subgraphs) not defined locally is an outer capture
        captures = set()
        for out in graph.output:
            if out.name and out.name not in local_defined:
                captures.add(out.name)
        for idx in live_indices:
            node = graph.node[idx]
            for inp in node.input:
                if inp and inp not in local_defined:
                    captures.add(inp)
            for cap in node_captures.get(idx, ()):
                if cap and cap not in local_defined:
                    captures.add(cap)

        return live_indices, captures, sub_live_map

    def _run_stage1_dce_and_const_fold(
        self,
        graph: onnx.GraphProto,
        gate: GatePolicy,
        opset_version: int,
        outer_meta: dict[str, _TensorMeta],
        outer_const_names: set[str],
        outer_const_values: dict[str, np.ndarray],
        outer_partial_shapes: dict[str, list[int | None]],
    ) -> _GraphIR:
        tensor_meta: dict[str, _TensorMeta] = dict(outer_meta)
        for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
            if vi.name:
                meta = _extract_vi_meta(vi)
                if vi.name not in tensor_meta or meta.shape is not None:
                    tensor_meta[vi.name] = meta

        const_names: set[str] = set(outer_const_names)
        resolved_const_values: dict[str, np.ndarray] = dict(outer_const_values)
        partial_shape_values: dict[str, list[int | None]] = dict(outer_partial_shapes)

        for init in graph.initializer:
            dims = tuple(int(d) for d in init.dims)
            numel = int(math.prod(dims)) if dims else 1
            tensor_meta[init.name] = _TensorMeta(shape=dims, elem_type=int(init.data_type))
            const_names.add(init.name)
            if numel <= max(gate.max_const_fold_elements, 64):
                resolved_const_values[init.name] = numpy_helper.to_array(init)

        live_indices, _, _ = self._collect_live_indices_and_captures(
            graph, enable_dce=gate.enable_dce
        )
        live_nodes = [node for idx, node in enumerate(graph.node) if idx in live_indices]

        folded_node_ids: set[int] = set()
        runtime_nodes: list[onnx.NodeProto] = []
        subgraphs: dict[tuple[int, str], _GraphIR] = {}

        # Track whether a node's outputs can be resolved purely from constants/shapes
        # (even when enable_const_fold=False, for metadata parameter lookup).
        meta_const_names: set[str] = set(const_names)

        for idx, node in enumerate(graph.node):
            if idx not in live_indices:
                continue

            if node.op_type == "Constant":
                arr, meta = _extract_constant_node_array(
                    node, max_elements=max(gate.max_const_fold_elements, 64)
                )
                if node.output and node.output[0]:
                    out_name = node.output[0]
                    if meta.shape is not None:
                        tensor_meta[out_name] = meta
                    const_names.add(out_name)
                    meta_const_names.add(out_name)
                    if arr is not None:
                        resolved_const_values[out_name] = arr
                if gate.enable_const_fold:
                    folded_node_ids.add(id(node))
                else:
                    runtime_nodes.append(node)
                continue

            if node.op_type in _CONTROL_FLOW_OPS:
                runtime_nodes.append(node)
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        subgraphs[(id(node), attr.name)] = self._run_stage1_dce_and_const_fold(
                            graph=attr.g,
                            gate=gate,
                            opset_version=opset_version,
                            outer_meta=tensor_meta,
                            outer_const_names=const_names,
                            outer_const_values=resolved_const_values,
                            outer_partial_shapes=partial_shape_values,
                        )
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for sub_idx, sub_g in enumerate(attr.graphs):
                            subgraphs[(id(node), f"{attr.name}[{sub_idx}]")] = (
                                self._run_stage1_dce_and_const_fold(
                                    graph=sub_g,
                                    gate=gate,
                                    opset_version=opset_version,
                                    outer_meta=tensor_meta,
                                    outer_const_names=const_names,
                                    outer_const_values=resolved_const_values,
                                    outer_partial_shapes=partial_shape_values,
                                )
                            )
                continue

            # Special handling for Shape(X): reads metadata of X rather than runtime data
            if node.op_type == "Shape" and node.input and node.output:
                in_meta = tensor_meta.get(node.input[0])
                out_name = node.output[0]
                if in_meta is not None and in_meta.shape is not None:
                    start = _get_int_attr(node, "start", 0)
                    end = _get_int_attr(node, "end", len(in_meta.shape))
                    sliced = in_meta.shape[start:end]
                    pvec: list[int | None] = [
                        int(d) if isinstance(d, int) and d > 0 else None for d in sliced
                    ]
                    partial_shape_values[out_name] = pvec
                    tensor_meta[out_name] = _TensorMeta(
                        shape=(len(pvec),), elem_type=TensorProto.INT64
                    )
                    if all(d is not None for d in pvec):
                        arr = np.array([int(d) for d in pvec if d is not None], dtype=np.int64)
                        resolved_const_values[out_name] = arr
                        meta_const_names.add(out_name)
                        if gate.enable_const_fold and arr.size <= gate.max_const_fold_elements:
                            const_names.add(out_name)
                            folded_node_ids.add(id(node))
                            continue
                runtime_nodes.append(node)
                continue

            non_empty_inputs = [inp for inp in node.input if inp]
            all_meta_const = bool(non_empty_inputs) and all(
                inp in meta_const_names for inp in non_empty_inputs
            )
            all_fold_const = bool(non_empty_inputs) and all(
                inp in const_names for inp in non_empty_inputs
            )

            # Propagate partial 1D shape chains (e.g., Shape->Gather->Add->Concat) when symbolic
            has_partial_input = any(
                inp in partial_shape_values and inp not in resolved_const_values
                for inp in non_empty_inputs
            )
            if has_partial_input and node.output and node.output[0]:
                pvec_out = _propagate_partial_shape_op(
                    node, partial_shape_values, resolved_const_values
                )
                if pvec_out is not None:
                    out_name = node.output[0]
                    partial_shape_values[out_name] = pvec_out
                    if all(d is not None for d in pvec_out):
                        arr = np.array([int(d) for d in pvec_out if d is not None], dtype=np.int64)
                        resolved_const_values[out_name] = arr
                        meta_const_names.add(out_name)
                        if gate.enable_const_fold and arr.size <= gate.max_const_fold_elements:
                            const_names.add(out_name)
                            folded_node_ids.add(id(node))
                            continue

            # Evaluate pure constant expressions if bounded
            if all_meta_const:
                out_elems_known = [
                    _tensor_num_elements(tensor_meta[o].shape)
                    for o in node.output
                    if o and o in tensor_meta
                ]
                within_budget = True
                if any(e is not None and e > gate.max_const_fold_elements for e in out_elems_known):
                    within_budget = False

                evaluated: list[np.ndarray] | None = None
                if within_budget and all(inp in resolved_const_values for inp in non_empty_inputs):
                    in_arrays = [resolved_const_values[inp] for inp in non_empty_inputs]
                    if all(a.size <= gate.max_const_fold_elements for a in in_arrays):
                        evaluated = _try_eval_fast_const_op(node, in_arrays, opset_version)
                        if evaluated is not None and any(
                            arr.size > gate.max_const_fold_elements for arr in evaluated
                        ):
                            within_budget = False
                            evaluated = None

                if evaluated is not None:
                    for out_name, arr in zip(node.output, evaluated, strict=False):
                        if not out_name:
                            continue
                        resolved_const_values[out_name] = arr
                        meta_const_names.add(out_name)
                        try:
                            elem_type = int(helper.np_dtype_to_tensor_dtype(arr.dtype))
                        except Exception:
                            elem_type = None
                        tensor_meta[out_name] = _TensorMeta(
                            shape=tuple(int(d) for d in arr.shape),
                            elem_type=elem_type,
                        )

                if gate.enable_const_fold and all_fold_const and within_budget:
                    folded_node_ids.add(id(node))
                    for out_name in node.output:
                        if out_name:
                            const_names.add(out_name)
                            meta_const_names.add(out_name)
                    continue

            # Keep node in runtime IR; if Reshape has resolved target shape, enrich output TensorMeta
            if node.op_type == "Reshape" and len(node.input) >= 2 and node.output:
                out_name = node.output[0]
                in_meta = tensor_meta.get(node.input[0])
                shape_in = node.input[1]
                target_vec: list[int | None] | None = None
                if shape_in in resolved_const_values:
                    target_vec = [int(x) for x in resolved_const_values[shape_in].reshape(-1)]
                elif shape_in in partial_shape_values:
                    target_vec = partial_shape_values[shape_in]
                if target_vec is not None:
                    allowzero = _get_int_attr(node, "allowzero", 0)
                    resolved_shape = _resolve_reshape_output_shape(
                        in_meta.shape if in_meta is not None else None,
                        target_vec,
                        allowzero,
                    )
                    elem_type = (
                        in_meta.elem_type
                        if in_meta is not None
                        else (tensor_meta[out_name].elem_type if out_name in tensor_meta else None)
                    )
                    tensor_meta[out_name] = _TensorMeta(shape=resolved_shape, elem_type=elem_type)

            runtime_nodes.append(node)

        producer: dict[str, onnx.NodeProto] = {}
        consumers: dict[str, list[onnx.NodeProto]] = {}
        for node in runtime_nodes:
            for out in node.output:
                if out:
                    producer[out] = node
            for inp in node.input:
                if inp:
                    consumers.setdefault(inp, []).append(node)

        return _GraphIR(
            graph=graph,
            tensor_meta=tensor_meta,
            live_nodes=live_nodes,
            runtime_nodes=runtime_nodes,
            folded_node_ids=folded_node_ids,
            const_names=const_names,
            resolved_const_values=resolved_const_values,
            partial_shape_values=partial_shape_values,
            producer=producer,
            consumers=consumers,
            subgraphs=subgraphs,
        )

    # ------------------------------------------------------------------
    # Stage 2
    # ------------------------------------------------------------------
    def _run_stage2_fusion_and_escape(self, ir: _GraphIR, gate: GatePolicy) -> None:
        graph_outputs = {out.name for out in ir.graph.output if out.name}

        def _escapes(tensor_name: str, expected_consumer: onnx.NodeProto) -> bool:
            if tensor_name in graph_outputs:
                return True
            cons = ir.consumers.get(tensor_name, ())
            return any(c is not expected_consumer for c in cons)

        for node in ir.runtime_nodes:
            # Pattern 1: Conv -> Add -> Relu
            if node.op_type == "Relu" and node.input and node.output:
                add_out = node.input[0]
                add_node = ir.producer.get(add_out)
                if add_node is not None and add_node.op_type == "Add" and len(add_node.input) == 2:
                    conv_node: onnx.NodeProto | None = None
                    conv_out = ""
                    bias_input = ""
                    p0 = ir.producer.get(add_node.input[0])
                    p1 = ir.producer.get(add_node.input[1])
                    if p0 is not None and p0.op_type == "Conv":
                        conv_node = p0
                        conv_out = add_node.input[0]
                        bias_input = add_node.input[1]
                    elif p1 is not None and p1.op_type == "Conv":
                        conv_node = p1
                        conv_out = add_node.input[1]
                        bias_input = add_node.input[0]
                    if conv_node is not None:
                        internal_escaped = _escapes(conv_out, add_node) or _escapes(add_out, node)
                        relu_out = node.output[0]
                        downstream = ir.consumers.get(relu_out, [])
                        ir.fused_conv_add_relu.append(
                            _FusedConvAddRelu(
                                conv=conv_node,
                                add=add_node,
                                relu=node,
                                conv_out=conv_out,
                                bias_input=bias_input,
                                add_out=add_out,
                                relu_out=relu_out,
                                internal_escaped=internal_escaped,
                                has_onchip_sink_any=len(downstream) > 0,
                                has_onchip_sink_non_identity=any(
                                    c.op_type != "Identity" for c in downstream
                                ),
                            )
                        )

            # Pattern 2: DequantizeLinear -> Conv -> QuantizeLinear
            if node.op_type == "QuantizeLinear" and node.input:
                conv_out = node.input[0]
                conv_node = ir.producer.get(conv_out)
                if conv_node is not None and conv_node.op_type == "Conv" and conv_node.input:
                    dq_out = conv_node.input[0]
                    dq_node = ir.producer.get(dq_out)
                    if dq_node is not None and dq_node.op_type == "DequantizeLinear":
                        internal_escaped = _escapes(dq_out, conv_node) or _escapes(conv_out, node)
                        ir.fused_qdq_conv.append(
                            _FusedQDQConv(
                                dq=dq_node,
                                conv=conv_node,
                                q=node,
                                dq_out=dq_out,
                                conv_out=conv_out,
                                internal_escaped=internal_escaped,
                            )
                        )

        for sub_ir in ir.subgraphs.values():
            self._run_stage2_fusion_and_escape(sub_ir, gate)

    def _iter_all_irs(self, root_ir: _GraphIR) -> list[_GraphIR]:
        result = [root_ir]
        for sub in root_ir.subgraphs.values():
            result.extend(self._iter_all_irs(sub))
        return result

    # ------------------------------------------------------------------
    # Stage 3 Predicates (D1..D7)
    # ------------------------------------------------------------------
    def _check_d1_conv_odd_tile(self, root_ir: _GraphIR, params: dict[str, Any]) -> OracleResult:
        stride = int(params.get("stride", 2))
        min_group = int(params.get("min_group", 2))
        min_spatial = int(params.get("min_spatial", 13))
        require_square = bool(params.get("require_square", True))
        require_odd_spatial = bool(params.get("require_odd_spatial", True))
        channel_align = int(params.get("channel_align", 16))

        for ir in self._iter_all_irs(root_ir):
            for node in ir.runtime_nodes:
                if node.op_type != "Conv" or not node.input:
                    continue
                group = _get_int_attr(node, "group", 1)
                if group < min_group:
                    continue
                strides = _get_ints_attr(node, "strides")
                if len(strides) < 2 or strides[0] != stride or strides[1] != stride:
                    continue
                meta = ir.tensor_meta.get(node.input[0])
                if meta is None or meta.shape is None or len(meta.shape) != 4:
                    continue
                _, c_dim, h_dim, w_dim = meta.shape
                if not (
                    isinstance(c_dim, int) and isinstance(h_dim, int) and isinstance(w_dim, int)
                ):
                    continue
                if h_dim < min_spatial or w_dim < min_spatial:
                    continue
                if require_square and h_dim != w_dim:
                    continue
                if require_odd_spatial and (h_dim % 2 == 0 or w_dim % 2 == 0):
                    continue
                if channel_align > 1 and c_dim % channel_align == 0:
                    continue
                return _fail_result(
                    self.spec.target_signature,
                    f"D1 matched Conv {node.name or node.output[0]} C={c_dim} H={h_dim} W={w_dim}",
                )
        return _ok_result()

    def _check_d2_fusion_sink_escape(
        self, root_ir: _GraphIR, gate: GatePolicy, params: dict[str, Any]
    ) -> OracleResult:
        require_onchip_sink = bool(params.get("require_onchip_sink", True))
        forbid_identity_sink = bool(params.get("forbid_identity_sink", True))
        min_channels = int(params.get("min_channels", 8))
        min_spatial = int(params.get("min_spatial", 4))

        for ir in self._iter_all_irs(root_ir):
            for block in ir.fused_conv_add_relu:
                if gate.enable_escape_inhibition:
                    if block.internal_escaped:
                        continue
                    if require_onchip_sink:
                        has_sink = (
                            block.has_onchip_sink_non_identity
                            if forbid_identity_sink
                            else block.has_onchip_sink_any
                        )
                        if not has_sink:
                            continue
                conv_meta = ir.tensor_meta.get(block.conv_out)
                bias_meta = ir.tensor_meta.get(block.bias_input)
                if conv_meta is None or bias_meta is None:
                    continue
                if conv_meta.shape is None or len(conv_meta.shape) != 4:
                    continue
                if bias_meta.shape is None or not (1 <= len(bias_meta.shape) <= 4):
                    continue
                _, c_dim, h_dim, w_dim = conv_meta.shape
                if not (
                    isinstance(c_dim, int) and isinstance(h_dim, int) and isinstance(w_dim, int)
                ):
                    continue
                if c_dim < min_channels or h_dim < min_spatial or w_dim < min_spatial:
                    continue
                bias_concrete = _concrete_shape(bias_meta.shape)
                if bias_concrete is None:
                    continue
                padded = (1,) * (4 - len(bias_concrete)) + bias_concrete
                _, bc, bh, bw = padded
                if bc == c_dim and bh == 1 and bw == 1:
                    return _fail_result(
                        self.spec.target_signature,
                        f"D2 matched Conv->Add->Relu at {block.relu.name or block.relu_out}",
                    )
        return _ok_result()

    def _check_d3_asym_broadcast_3op(
        self, root_ir: _GraphIR, params: dict[str, Any]
    ) -> OracleResult:
        binary_ops = {str(x) for x in params.get("binary_ops", ["Mul", "Add"])}
        target_perm = tuple(int(x) for x in params.get("transpose_perm", [0, 2, 1, 3]))
        min_bcast_dim = int(params.get("min_bcast_dim", 4))

        for ir in self._iter_all_irs(root_ir):
            for node in ir.runtime_nodes:
                if node.op_type not in binary_ops or len(node.input) != 2:
                    continue
                p0 = ir.producer.get(node.input[0])
                p1 = ir.producer.get(node.input[1])
                if p0 is None or p1 is None:
                    continue
                pair = (p0, p1)
                has_transpose = any(
                    p.op_type == "Transpose" and _get_ints_attr(p, "perm") == target_perm
                    for p in pair
                )
                has_matmul = any(p.op_type == "MatMul" for p in pair)
                if not (has_transpose and has_matmul):
                    continue
                m0 = ir.tensor_meta.get(node.input[0])
                m1 = ir.tensor_meta.get(node.input[1])
                if m0 is None or m1 is None:
                    continue
                s0 = _concrete_shape(m0.shape)
                s1 = _concrete_shape(m1.shape)
                if s0 is None or s1 is None or len(s0) != 4 or len(s1) != 4:
                    continue
                if not all(a == b or a == 1 or b == 1 for a, b in zip(s0, s1, strict=True)):
                    continue
                a_over_b = any(a >= min_bcast_dim and b == 1 for a, b in zip(s0, s1, strict=True))
                b_over_a = any(b >= min_bcast_dim and a == 1 for a, b in zip(s0, s1, strict=True))
                if a_over_b and b_over_a:
                    return _fail_result(
                        self.spec.target_signature,
                        f"D3 matched {node.op_type} with shapes {s0} vs {s1}",
                    )
        return _ok_result()

    def _check_d4_dynamic_reshape_val(
        self, root_ir: _GraphIR, params: dict[str, Any]
    ) -> OracleResult:
        target_prime_dim = int(params.get("target_prime_dim", 37))
        min_rank = int(params.get("min_rank", 2))
        require_dim_change = bool(params.get("require_dim_change", True))

        for ir in self._iter_all_irs(root_ir):
            for node in ir.runtime_nodes:
                if node.op_type != "Reshape" or len(node.input) < 2 or not node.output:
                    continue
                in_meta = ir.tensor_meta.get(node.input[0])
                out_meta = ir.tensor_meta.get(node.output[0])
                out_shape = out_meta.shape if out_meta is not None else None
                if out_shape is None or len(out_shape) < min_rank:
                    continue
                has_prime = any(isinstance(d, int) and d == target_prime_dim for d in out_shape)
                if not has_prime:
                    continue
                if require_dim_change and in_meta is not None and in_meta.shape is not None:
                    if any(isinstance(d, int) and d == target_prime_dim for d in in_meta.shape):
                        continue
                return _fail_result(
                    self.spec.target_signature,
                    f"D4 matched Reshape {node.name or node.output[0]} out_shape={out_shape}",
                )
        return _ok_result()

    def _check_d5_split_nonzero_slot(
        self, root_ir: _GraphIR, params: dict[str, Any]
    ) -> OracleResult:
        target_slot = int(params.get("target_slot", 2))
        consumer_ops = {str(x) for x in params.get("consumer_ops", ["Transpose", "Cast"])}
        require_odd_length = bool(params.get("require_odd_length", True))
        min_slot_dim = int(params.get("min_slot_dim", 3))

        for ir in self._iter_all_irs(root_ir):
            for node in ir.runtime_nodes:
                if node.op_type != "Split" or len(node.output) <= target_slot:
                    continue
                slot_out = node.output[target_slot]
                if not slot_out:
                    continue
                slot_consumers = ir.consumers.get(slot_out, [])
                if not any(c.op_type in consumer_ops for c in slot_consumers):
                    continue

                axis = _get_int_attr(node, "axis", 0)
                slot_len: int | None = None
                slot_meta = ir.tensor_meta.get(slot_out)
                if slot_meta is not None and slot_meta.shape is not None and len(slot_meta.shape):
                    norm_ax = axis if axis >= 0 else axis + len(slot_meta.shape)
                    if 0 <= norm_ax < len(slot_meta.shape):
                        dim_val = slot_meta.shape[norm_ax]
                        if isinstance(dim_val, int) and dim_val > 0:
                            slot_len = dim_val
                if slot_len is None:
                    if len(node.input) >= 2 and node.input[1] in ir.resolved_const_values:
                        sp_arr = ir.resolved_const_values[node.input[1]].reshape(-1)
                        if target_slot < sp_arr.size:
                            slot_len = int(sp_arr[target_slot])
                    else:
                        sp_attr = _get_ints_attr(node, "split")
                        if target_slot < len(sp_attr):
                            slot_len = int(sp_attr[target_slot])

                if slot_len is None or slot_len < min_slot_dim:
                    continue
                if require_odd_length and slot_len % 2 == 0:
                    continue
                return _fail_result(
                    self.spec.target_signature,
                    f"D5 matched Split {node.name or slot_out} slot={target_slot} len={slot_len}",
                )
        return _ok_result()

    def _check_d6_qdq_scale_drift(
        self, root_ir: _GraphIR, gate: GatePolicy, params: dict[str, Any]
    ) -> OracleResult:
        min_scale_ratio = float(params.get("min_scale_ratio", 8.0))
        require_nonzero_zp = bool(params.get("require_nonzero_zp", True))

        for ir in self._iter_all_irs(root_ir):
            for block in ir.fused_qdq_conv:
                if gate.enable_escape_inhibition and block.internal_escaped:
                    continue
                if len(block.dq.input) < 2 or len(block.q.input) < 2:
                    continue
                s_in_arr = ir.resolved_const_values.get(block.dq.input[1])
                s_out_arr = ir.resolved_const_values.get(block.q.input[1])
                if s_in_arr is None or s_out_arr is None:
                    continue
                s_in = float(np.mean(np.abs(s_in_arr.astype(np.float64))))
                s_out = float(np.mean(np.abs(s_out_arr.astype(np.float64))))
                if s_in <= 0.0 or s_out <= 0.0:
                    continue
                ratio = max(s_in / s_out, s_out / s_in)
                if ratio < min_scale_ratio:
                    continue
                if require_nonzero_zp:
                    zp_in = (
                        ir.resolved_const_values.get(block.dq.input[2])
                        if len(block.dq.input) >= 3 and block.dq.input[2]
                        else None
                    )
                    zp_out = (
                        ir.resolved_const_values.get(block.q.input[2])
                        if len(block.q.input) >= 3 and block.q.input[2]
                        else None
                    )
                    has_nz_zp = (zp_in is not None and bool(np.any(zp_in != 0))) or (
                        zp_out is not None and bool(np.any(zp_out != 0))
                    )
                    if not has_nz_zp:
                        continue
                return _fail_result(
                    self.spec.target_signature,
                    f"D6 matched QDQ Conv ratio={ratio:.2f}",
                )
        return _ok_result()

    def _check_d7_subgraph_capture_crash(
        self, root_ir: _GraphIR, params: dict[str, Any]
    ) -> OracleResult:
        inner_op = str(params.get("inner_op", "MatMul"))
        min_dim = int(params.get("min_dim", 17))
        align = int(params.get("align", 16))

        for ir in self._iter_all_irs(root_ir):
            for node in ir.runtime_nodes:
                if node.op_type != "If":
                    continue
                for branch_name in ("then_branch", "else_branch"):
                    sub_ir = ir.subgraphs.get((id(node), branch_name))
                    if sub_ir is None:
                        continue
                    sub_g = sub_ir.graph
                    local_defined: set[str] = (
                        {vi.name for vi in sub_g.input if vi.name}
                        | {init.name for init in sub_g.initializer if init.name}
                        | {o for n in sub_g.node for o in n.output if o}
                    )
                    for inner in sub_ir.runtime_nodes:
                        if inner.op_type != inner_op:
                            continue
                        for inp in inner.input:
                            if not inp or inp in local_defined:
                                continue
                            # Must be a non-constant outer runtime tensor
                            if inp in ir.const_names:
                                continue
                            meta = ir.tensor_meta.get(inp)
                            if meta is None or meta.shape is None or len(meta.shape) < 2:
                                continue
                            if any(
                                isinstance(d, int)
                                and d >= min_dim
                                and (align <= 1 or d % align != 0)
                                for d in meta.shape
                            ):
                                return _fail_result(
                                    self.spec.target_signature,
                                    f"D7 matched If/{branch_name} {inner_op} capture={inp}",
                                )
        return _ok_result()

    # ------------------------------------------------------------------
    # Stage 4: E2E Deterministic Numeric Verification (D8)
    # ------------------------------------------------------------------
    def _find_d8_sites(
        self, root_ir: _GraphIR, params: dict[str, Any]
    ) -> list[tuple[onnx.NodeProto, onnx.NodeProto]]:
        reduce_ops = {str(x) for x in params.get("reduce_ops", ["ReduceSum", "Softmax"])}
        min_reduce_dim = int(params.get("min_reduce_dim", 33))
        sites: list[tuple[onnx.NodeProto, onnx.NodeProto]] = []

        for mul_node in root_ir.runtime_nodes:
            if mul_node.op_type != "Mul" or len(mul_node.input) != 2:
                continue
            for inp in mul_node.input:
                red_node = root_ir.producer.get(inp)
                if red_node is None or red_node.op_type not in reduce_ops or not red_node.input:
                    continue
                in_meta = root_ir.tensor_meta.get(red_node.input[0])
                if in_meta is None or in_meta.shape is None or not in_meta.shape:
                    continue
                rank = len(in_meta.shape)
                axes: list[int]
                if red_node.op_type == "Softmax":
                    axes = [_get_int_attr(red_node, "axis", -1)]
                else:
                    if (
                        len(red_node.input) >= 2
                        and red_node.input[1] in root_ir.resolved_const_values
                    ):
                        axes = [
                            int(x)
                            for x in root_ir.resolved_const_values[red_node.input[1]].reshape(-1)
                        ]
                    else:
                        attr_axes = _get_ints_attr(red_node, "axes")
                        axes = list(attr_axes) if attr_axes else list(range(rank))
                reduced_len = 1
                valid_dim = False
                for ax in axes:
                    norm_ax = ax if ax >= 0 else ax + rank
                    if 0 <= norm_ax < rank:
                        dim_val = in_meta.shape[norm_ax]
                        if isinstance(dim_val, int) and dim_val > 0:
                            reduced_len *= dim_val
                            valid_dim = True
                if valid_dim and reduced_len >= min_reduce_dim:
                    sites.append((red_node, mul_node))
        return sites

    def _build_deterministic_inputs(
        self,
        graph: onnx.GraphProto,
        seed: int,
        default_sym_dim: int = 4,
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        init_names = {init.name for init in graph.initializer}
        feeds: dict[str, np.ndarray] = {}
        for vi in graph.input:
            if vi.name in init_names:
                continue
            meta = _extract_vi_meta(vi)
            shape_list: list[int] = []
            if meta.shape is not None:
                for dim in meta.shape:
                    if isinstance(dim, int) and dim > 0:
                        shape_list.append(dim)
                    else:
                        shape_list.append(default_sym_dim)
            else:
                shape_list = [1, default_sym_dim]
            dtype = _ONNX_TO_NP_DTYPE.get(meta.elem_type or TensorProto.FLOAT, np.dtype(np.float32))
            if np.issubdtype(dtype, np.floating):
                feeds[vi.name] = rng.uniform(0.5, 1.5, size=tuple(shape_list)).astype(dtype)
            elif dtype == np.dtype(np.bool_):
                feeds[vi.name] = rng.integers(0, 2, size=tuple(shape_list)).astype(np.bool_)
            else:
                feeds[vi.name] = rng.integers(1, 5, size=tuple(shape_list)).astype(dtype)
        return feeds

    def _build_perturbed_model(
        self,
        base_model: onnx.ModelProto,
        red_outputs: set[str],
        drift_factor: float,
        tensor_meta: dict[str, _TensorMeta],
    ) -> onnx.ModelProto:
        perturbed = copy.deepcopy(base_model)
        new_nodes: list[onnx.NodeProto] = []
        for idx, node in enumerate(perturbed.graph.node):
            matched_outs = [o for o in node.output if o in red_outputs]
            if not matched_outs:
                new_nodes.append(node)
                continue
            rewritten = copy.deepcopy(node)
            post_nodes: list[onnx.NodeProto] = []
            for out_idx, out_name in enumerate(rewritten.output):
                if out_name not in red_outputs:
                    continue
                meta = tensor_meta.get(out_name)
                np_dtype = _ONNX_TO_NP_DTYPE.get(
                    meta.elem_type
                    if meta is not None and meta.elem_type is not None
                    else TensorProto.FLOAT,
                    np.dtype(np.float32),
                )
                if not np.issubdtype(np_dtype, np.floating):
                    np_dtype = np.dtype(np.float32)
                pre_name = f"{out_name}__pre_fp16_drift_{idx}_{out_idx}"
                scaled_name = f"{out_name}__scaled_fp16_drift_{idx}_{out_idx}"
                scale_init = f"__fp16_drift_scale_{idx}_{out_idx}"
                bias_init = f"__fp16_drift_bias_{idx}_{out_idx}"
                rewritten.output[out_idx] = pre_name
                perturbed.graph.initializer.append(
                    numpy_helper.from_array(
                        np.array(1.0 + drift_factor, dtype=np_dtype), name=scale_init
                    )
                )
                perturbed.graph.initializer.append(
                    numpy_helper.from_array(np.array(drift_factor, dtype=np_dtype), name=bias_init)
                )
                post_nodes.append(helper.make_node("Mul", [pre_name, scale_init], [scaled_name]))
                post_nodes.append(helper.make_node("Add", [scaled_name, bias_init], [out_name]))
            new_nodes.append(rewritten)
            new_nodes.extend(post_nodes)
        del perturbed.graph.node[:]
        perturbed.graph.node.extend(new_nodes)
        return perturbed

    def _build_local_d8_submodel(
        self,
        root_ir: _GraphIR,
        red_node: onnx.NodeProto,
        mul_node: onnx.NodeProto,
        opset_version: int,
    ) -> onnx.ModelProto:
        init_map = {init.name: init for init in root_ir.graph.initializer}
        needed_names = [n for n in list(red_node.input) + list(mul_node.input) if n]
        red_out = red_node.output[0]
        local_inits: list[onnx.TensorProto] = []
        local_inputs: list[onnx.ValueInfoProto] = []
        seen: set[str] = set()
        for name in needed_names:
            if name == red_out or name in seen:
                continue
            seen.add(name)
            if name in init_map:
                local_inits.append(copy.deepcopy(init_map[name]))
            elif name in root_ir.resolved_const_values:
                local_inits.append(
                    numpy_helper.from_array(root_ir.resolved_const_values[name], name=name)
                )
            else:
                meta = root_ir.tensor_meta.get(name)
                elem_type = (
                    meta.elem_type
                    if meta is not None and meta.elem_type is not None
                    else TensorProto.FLOAT
                )
                dims: list[int | str] = []
                if meta is not None and meta.shape is not None:
                    for dim in meta.shape:
                        if isinstance(dim, int) and dim > 0:
                            dims.append(dim)
                        else:
                            dims.append(4)
                else:
                    dims = [1, 4]
                local_inputs.append(helper.make_tensor_value_info(name, elem_type, dims))

        out_name = mul_node.output[0]
        out_meta = root_ir.tensor_meta.get(out_name)
        out_type = (
            out_meta.elem_type
            if out_meta is not None and out_meta.elem_type is not None
            else TensorProto.FLOAT
        )
        out_vi = helper.make_tensor_value_info(out_name, out_type, None)
        graph = helper.make_graph(
            [copy.deepcopy(red_node), copy.deepcopy(mul_node)],
            "d8_e2e_slice",
            local_inputs,
            [out_vi],
            initializer=local_inits,
        )
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset_version)])

    def _check_d8_e2e_fp16_accum_overflow(
        self,
        inferred_model: onnx.ModelProto,
        root_ir: _GraphIR,
        opset_version: int,
        params: dict[str, Any],
    ) -> OracleResult:
        sites = self._find_d8_sites(root_ir, params)
        if not sites:
            return _ok_result()

        seed = int(params.get("seed", 0))
        abs_tol = float(params.get("abs_tol", 0.01))
        drift_factor = float(params.get("drift_factor", 0.25))
        max_full_nodes = int(params.get("max_full_e2e_nodes", 32))

        if len(inferred_model.graph.node) <= max_full_nodes:
            eval_models: list[tuple[onnx.ModelProto, set[str]]] = [
                (inferred_model, {red.output[0] for red, _ in sites if red.output})
            ]
        else:
            eval_models = [
                (
                    self._build_local_d8_submodel(root_ir, red, mul, opset_version),
                    {red.output[0]},
                )
                for red, mul in sites
                if red.output
            ]

        for candidate_model, red_outs in eval_models:
            try:
                feeds = self._build_deterministic_inputs(candidate_model.graph, seed=seed)
                ref_eval = ReferenceEvaluator(candidate_model)
                ref_outputs = ref_eval.run(None, feeds)

                perturbed_model = self._build_perturbed_model(
                    candidate_model,
                    red_outs,
                    drift_factor=drift_factor,
                    tensor_meta=root_ir.tensor_meta,
                )
                sim_eval = ReferenceEvaluator(perturbed_model)
                sim_outputs = sim_eval.run(None, feeds)

                max_diff = 0.0
                for r_arr, s_arr in zip(ref_outputs, sim_outputs, strict=False):
                    r_np = np.asarray(r_arr, dtype=np.float64)
                    s_np = np.asarray(s_arr, dtype=np.float64)
                    if r_np.size == 0 or s_np.size == 0:
                        continue
                    if not (np.all(np.isfinite(r_np)) and np.all(np.isfinite(s_np))):
                        return _fail_result(
                            self.spec.target_signature,
                            "D8 numeric overflow (NaN/Inf) in FP16 accum simulation",
                        )
                    diff = float(np.max(np.abs(r_np - s_np)))
                    if diff > max_diff:
                        max_diff = diff
                if max_diff > abs_tol:
                    return _fail_result(
                        self.spec.target_signature,
                        f"D8 E2E numeric mismatch max_abs_diff={max_diff:.6f} > {abs_tol}",
                    )
            except Exception:
                continue

        return _ok_result()
