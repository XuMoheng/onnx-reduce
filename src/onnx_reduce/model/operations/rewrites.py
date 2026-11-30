"""Main-graph rewrites that preserve connections instead of promoting inputs.

These are reducer transformations, not semantics-preserving optimizations.
The engine must check validity, cost and the target failure for every candidate.
"""

import math

import numpy as np
import onnx
from onnx import numpy_helper

from onnx_reduce.edits import DropNodeAttribute
from onnx_reduce.model.operations.graphs import graph_at, references
from onnx_reduce.types import EditApplicationError


def opset_versions(proto) -> dict[str, int]:
    return {
        ("" if item.domain == "ai.onnx" else item.domain): item.version
        for item in proto.opset_import
    }


def function_keys(proto) -> set[tuple[str, str]]:
    return {(f.domain, f.name) for f in proto.functions}


def optional_attributes(proto, node, *, versions=None, functions=None):
    # Do not guess the contract of custom/local functions or unknown opsets.
    domain = "" if node.domain == "ai.onnx" else node.domain
    if domain not in {"", "ai.onnx.ml", "ai.onnx.training"}:
        return ()
    if versions is None:
        versions = opset_versions(proto)
    if domain not in versions:
        return ()
    if functions is None:
        if any(f.domain == node.domain and f.name == node.op_type for f in proto.functions):
            return ()
    elif (node.domain, node.op_type) in functions:
        return ()
    try:
        schema = onnx.defs.get_schema(node.op_type, versions[domain], domain)
    except onnx.defs.SchemaError:
        return ()
    return tuple(
        attr.name
        for attr in node.attribute
        if attr.name in schema.attributes
        and not schema.attributes[attr.name].required
        and not attr.ref_attr_name
        and attr.type not in {onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS}
    )


def _replace_captures(graph, old, new):
    # A nested local definition shadows the outer value throughout its scope.
    local = {v.name for v in graph.input}
    local.update(v.name for v in graph.initializer)
    local.update(v.values.name for v in graph.sparse_initializer)
    local.update(name for node in graph.node for name in node.output if name)
    if old in local:
        return
    # Rebinding a capture to a shadowed source would silently change its scope.
    if new in local:
        raise EditApplicationError("bypass source is shadowed inside a subgraph")
    _replace_uses(graph, old, new)


def _replace_uses(graph, old, new):
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == old:
                node.input[index] = new
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _replace_captures(attr.g, old, new)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    _replace_captures(child, old, new)
    for output in graph.output:
        if output.name == old:
            output.name = new
    # The removed value's inferred type may differ from its replacement.
    retained = [v for v in graph.value_info if v.name != old]
    del graph.value_info[:]
    graph.value_info.extend(retained)


def _constant_tensor(graph, name, *, functions):
    for tensor in graph.initializer:
        if tensor.name == name:
            return None if tensor.data_location == onnx.TensorProto.EXTERNAL else tensor
    for node in graph.node:
        if (
            node.domain in {"", "ai.onnx"}
            and node.op_type == "Constant"
            and (node.domain, node.op_type) not in functions
            and len(node.output) == 1
            and node.output[0] == name
        ):
            for attr in node.attribute:
                if (
                    attr.name == "value"
                    and attr.type == onnx.AttributeProto.TENSOR
                    and attr.t.data_location != onnx.TensorProto.EXTERNAL
                ):
                    return attr.t
    return None


def _concrete_input_dims(info):
    if not info.HasField("type") or not info.type.HasField("tensor_type"):
        return None
    tensor = info.type.tensor_type
    if not tensor.HasField("shape"):
        return None
    dims = []
    for dim in tensor.shape.dim:
        if not dim.HasField("dim_value") or dim.dim_value < 0:
            return None
        dims.append(dim.dim_value)
    return tuple(dims)


def _single_use_source(graph, src, consumer_index):
    if any(value.name == src for value in graph.output):
        return False
    uses = 0
    for idx, node in enumerate(graph.node):
        for name in node.input:
            if name == src:
                uses += 1
                if uses > 1 or idx != consumer_index:
                    return False
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH and src in references(attr.g):
                return False
            if attr.type == onnx.AttributeProto.GRAPHS and any(
                src in references(child) for child in attr.graphs
            ):
                return False
    return uses == 1


def reshape_alias_target(proto, graph, index, *, functions=None):
    """Return concrete target shape if ``graph.node[index]`` is a foldable alias Reshape."""
    if not 0 <= index < len(graph.node):
        return None
    if functions is None:
        functions = function_keys(proto)
    node = graph.node[index]
    if (
        node.domain not in {"", "ai.onnx"}
        or node.op_type != "Reshape"
        or (node.domain, node.op_type) in functions
        or len(node.input) < 2
        or len(node.output) != 1
        or not node.input[0]
        or not node.input[1]
        or not node.output[0]
        or node.input[0] == node.output[0]
    ):
        return None
    src, shape_name = node.input[0], node.input[1]
    if not _single_use_source(graph, src, index):
        return None
    input_map = {value.name: value for value in graph.input if value.name}
    if shape_name in input_map:
        return None
    shape_tensor = _constant_tensor(graph, shape_name, functions=functions)
    if (
        shape_tensor is None
        or shape_tensor.data_type not in {onnx.TensorProto.INT64, onnx.TensorProto.INT32}
        or len(shape_tensor.dims) != 1
    ):
        return None
    src_input = input_map.get(src)
    src_tensor = _constant_tensor(graph, src, functions=functions)
    if src_input is not None:
        src_dims = _concrete_input_dims(src_input)
        if src_dims is None:
            return None
        if src_tensor is not None and tuple(src_tensor.dims) != src_dims:
            return None
        if any(
            t.name == src and t.data_location == onnx.TensorProto.EXTERNAL
            for t in graph.initializer
        ):
            return None
    elif src_tensor is not None:
        src_dims = tuple(src_tensor.dims)
    else:
        return None
    allowzero = next(
        (
            a.i
            for a in node.attribute
            if a.name == "allowzero" and a.type == onnx.AttributeProto.INT
        ),
        0,
    )
    raw = numpy_helper.to_array(shape_tensor)
    resolved = []
    unknown = None
    for i, dim in enumerate(int(d) for d in raw):
        if dim == -1:
            if unknown is not None:
                return None
            unknown = i
            resolved.append(1)
        elif dim == 0 and not allowzero:
            if i >= len(src_dims):
                return None
            resolved.append(src_dims[i])
        elif dim >= 0:
            resolved.append(dim)
        else:
            return None
    src_total = math.prod(src_dims)
    if unknown is not None:
        known = math.prod(resolved)
        if known == 0 or src_total % known != 0:
            return None
        resolved[unknown] = src_total // known
    target = tuple(resolved)
    if math.prod(target) != src_total or target == src_dims:
        return None
    return target


def _reshape_tensor_proto(tensor, target_dims):
    data = numpy_helper.to_array(tensor).reshape(target_dims)
    replacement = numpy_helper.from_array(np.ascontiguousarray(data), tensor.name)
    replacement.doc_string = tensor.doc_string
    replacement.metadata_props.extend(tensor.metadata_props)
    tensor.CopyFrom(replacement)


def _apply_reshape_alias(proto, graph, index):
    functions = function_keys(proto)
    target = reshape_alias_target(proto, graph, index, functions=functions)
    if target is None:
        raise EditApplicationError("node is not a foldable input or constant alias Reshape")
    node = graph.node[index]
    src, old = node.input[0], node.output[0]
    for value in graph.input:
        if value.name == src:
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            for extent in target:
                shape.dim.add().dim_value = extent
            break
    src_tensor = _constant_tensor(graph, src, functions=functions)
    if src_tensor is not None:
        _reshape_tensor_proto(src_tensor, target)
    kept_vi = [v for v in graph.value_info if v.name != src]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    del graph.node[index]
    _replace_uses(graph, old, src)


def apply_rewrite(proto, edit):
    graph = graph_at(proto, edit.graph_path)
    if not 0 <= edit.index < len(graph.node):
        raise EditApplicationError("rewrite node index out of range")
    node = graph.node[edit.index]
    if isinstance(edit, DropNodeAttribute):
        if edit.name not in optional_attributes(proto, node):
            raise EditApplicationError("attribute is not schema-optional")
        retained = [attr for attr in node.attribute if attr.name != edit.name]
        del node.attribute[:]
        node.attribute.extend(retained)
        return
    if edit.redeclare_shape:
        if edit.input_index != 0:
            raise EditApplicationError("alias Reshape folding requires data input index 0")
        _apply_reshape_alias(proto, graph, edit.index)
        return
    if len(node.output) != 1 or not node.output[0]:
        raise EditApplicationError("bypass requires one named output")
    if not 0 <= edit.input_index < len(node.input) or not node.input[edit.input_index]:
        raise EditApplicationError("bypass requires a named input")
    old, new = node.output[0], node.input[edit.input_index]
    if old == new:
        raise EditApplicationError("bypass input and output must differ")
    outputs = {value.name for value in graph.output}
    if old in outputs and new in outputs:
        raise EditApplicationError("bypass would duplicate a graph output")
    del graph.node[edit.index]
    _replace_uses(graph, old, new)
