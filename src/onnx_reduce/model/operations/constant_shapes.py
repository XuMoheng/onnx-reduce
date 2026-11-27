"""Evaluate small, constant-only shape expressions at extraction boundaries.

No data inputs, overridable defaults, local functions or arbitrary operators
are executed. Limits apply before decoding tensors and before allocating a
ConstantOfShape result; vector elementwise operations cannot grow the rank.
"""

import math

import numpy as np
import onnx
from onnx import numpy_helper

_MAX_ELEMENTS = 1024
_MAX_NODES = 128
_MAX_DEPTH = 64
_TYPES = {onnx.TensorProto.INT32, onnx.TensorProto.INT64, onnx.TensorProto.BOOL}
_OPS = {
    "Identity",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Equal",
    "Where",
    "ConstantOfShape",
    "Concat",
    "Gather",
    "Slice",
    "Unsqueeze",
    "Squeeze",
    "Cast",
    "Range",
    "Shape",
}


def _static_shape(info) -> np.ndarray | None:
    if info is None or not info.type.HasField("tensor_type"):
        return None
    tensor = info.type.tensor_type
    if not tensor.HasField("shape"):
        return None
    dims = tensor.shape.dim
    if len(dims) > _MAX_ELEMENTS or any(not d.HasField("dim_value") for d in dims):
        return None
    return np.array([d.dim_value for d in dims], dtype=np.int64)


def constant_shapes(model, names, *, allow_scalars: bool = False):
    """Return known bounded constant tensors; unsupported expressions remain unknown."""
    graph = model._snapshot.graph
    view = model._extraction_view
    inputs = {value.name for value in graph.input}
    functions = {(f.domain, f.name) for f in model._snapshot.functions}
    memo = {}
    remaining = _MAX_NODES

    def small_tensor(tensor):
        if (
            tensor.data_type not in _TYPES
            or len(tensor.dims) > 1
            or math.prod(tensor.dims) > _MAX_ELEMENTS
            or tensor.data_location == onnx.TensorProto.EXTERNAL
        ):
            return None
        return numpy_helper.to_array(tensor)

    def evaluate(name, active):
        nonlocal remaining
        if name in memo:
            return memo[name]
        if name in inputs or name in active or len(active) >= _MAX_DEPTH or remaining <= 0:
            return None
        remaining -= 1
        # Record failed evaluations too, including malformed constant data.
        memo[name] = None
        try:
            if name in view.weights:
                link = view.links.get(name)
                if link is not None and link.producer is not None:
                    producer = graph.node[link.producer]
                    if (producer.domain, producer.op_type) in functions:
                        return None
                result = small_tensor(view.weights[name])
            else:
                link = view.links.get(name)
                if link is None or link.producer is None:
                    return None
                node = graph.node[link.producer]
                if (
                    node.domain not in {"", "ai.onnx"}
                    or node.op_type not in _OPS
                    or (node.domain, node.op_type) in functions
                    or len(node.output) != 1
                ):
                    return None
                if node.op_type == "Shape":
                    if len(node.input) != 1 or not node.input[0]:
                        return None
                    shape_vec = _static_shape(view.infos.get(node.input[0]))
                    if shape_vec is None:
                        return None
                    attrs = {
                        a.name: a.i for a in node.attribute if a.type == onnx.AttributeProto.INT
                    }
                    start = attrs.get("start")
                    end = attrs.get("end")
                    result = shape_vec[slice(start, end)]
                else:
                    values = [evaluate(value, active | {name}) for value in node.input if value]
                    if (
                        len(values) != len([v for v in node.input if v])
                        or not values
                        or any(value is None for value in values)
                    ):
                        return None
                    if node.op_type == "ConstantOfShape":
                        shape = values[0]
                        if (
                            shape.dtype != np.int64
                            or shape.ndim != 1
                            or shape.size > 1
                            or any(d < 0 or d > _MAX_ELEMENTS for d in shape)
                        ):
                            return None
                        for attr in node.attribute:
                            if attr.name == "value" and small_tensor(attr.t) is None:
                                return None
                    elif node.op_type == "Concat":
                        if sum(v.size for v in values) > _MAX_ELEMENTS:
                            return None
                    elif node.op_type == "Range":
                        if len(values) != 3 or any(
                            v.ndim != 0 or v.dtype.kind not in "i" for v in values
                        ):
                            return None
                        start_v, limit_v, delta_v = (int(v.item()) for v in values)
                        if delta_v == 0:
                            return None
                        count = max(0, math.ceil((limit_v - start_v) / delta_v))
                        if count > _MAX_ELEMENTS:
                            return None
                    # A one-node GraphProto preserves the source opset (NodeProto
                    # evaluation alone uses the latest opset in ONNX's evaluator).
                    from onnx.reference import ReferenceEvaluator

                    non_empty_inputs = [v for v in node.input if v]
                    fragment = onnx.helper.make_graph(
                        [node],
                        "constant-shape",
                        [],
                        [onnx.helper.make_empty_tensor_value_info(name)],
                    )
                    result = ReferenceEvaluator(
                        fragment,
                        opsets={item.domain: item.version for item in model._snapshot.opset_import},
                    ).run(None, dict(zip(non_empty_inputs, values, strict=True)))[0]
            if (
                isinstance(result, np.ndarray)
                and result.dtype.kind in "ib"
                and result.ndim <= 1
                and result.size <= _MAX_ELEMENTS
            ):
                memo[name] = result
        except Exception:
            # Evaluation is an optional candidate opportunity, never a reason
            # to abort reduction or invent a value for a dynamic expression.
            pass
        return memo[name]

    tensors = {}
    for name in names:
        result = evaluate(name, set())
        if result is None:
            continue
        if result.dtype == np.int64 and result.ndim == 1:
            tensors[name] = numpy_helper.from_array(result, name)
        elif allow_scalars and result.dtype.kind in "ib" and result.ndim <= 1:
            tensors[name] = numpy_helper.from_array(result, name)
    return tensors
