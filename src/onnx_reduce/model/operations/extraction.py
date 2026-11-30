"""Extract a live fragment without cloning discarded nodes and tensor payloads."""

import math
import os

import numpy as np
import onnx
from onnx import numpy_helper

from onnx_reduce.model.queries import node_proto_inputs
from onnx_reduce.types import EditApplicationError

_MAX_PROMOTED_CONSTANT_ELEMENTS = 64
_MAX_FROZEN_BOUNDARY_BYTES = 16 * 1024 * 1024
_MAX_REF_EVAL_NODES = 128
_MAX_REF_EVAL_ELEMENTS = 262_144
_PROMOTABLE_NP_DTYPES = {
    onnx.TensorProto.FLOAT: np.float32,
    onnx.TensorProto.FLOAT16: np.float16,
    onnx.TensorProto.DOUBLE: np.float64,
    onnx.TensorProto.INT8: np.int8,
    onnx.TensorProto.UINT8: np.uint8,
    onnx.TensorProto.INT16: np.int16,
    onnx.TensorProto.UINT16: np.uint16,
    onnx.TensorProto.INT32: np.int32,
    onnx.TensorProto.UINT32: np.uint32,
    onnx.TensorProto.INT64: np.int64,
    onnx.TensorProto.UINT64: np.uint64,
    onnx.TensorProto.BOOL: np.bool_,
}


def _shape_input_names(node):
    if node.domain not in {"", "ai.onnx"}:
        return ()
    if node.op_type in {"Expand", "Reshape", "Tile"} and len(node.input) > 1 and node.input[1]:
        return (node.input[1],)
    if node.op_type == "ConstantOfShape" and node.input and node.input[0]:
        return (node.input[0],)
    if node.op_type == "Slice" and len(node.input) >= 3:
        return tuple(name for name in node.input[1:5] if name)
    if node.op_type in {"Pad", "Resize"} and len(node.input) > 1:
        return tuple(name for name in node.input[1:4] if name)
    if (
        node.op_type in {"Unsqueeze", "Squeeze", "Gather", "GatherElements", "GatherND"}
        and len(node.input) > 1
        and node.input[1]
    ):
        return (node.input[1],)
    if node.op_type == "Clip" and len(node.input) > 1:
        return tuple(name for name in node.input[1:3] if name)
    return ()


def _concrete_spec(info: onnx.ValueInfoProto | None, *, max_elements: int | None = None):
    if info is None or not info.HasField("type") or not info.type.HasField("tensor_type"):
        return None
    tensor = info.type.tensor_type
    np_dtype = _PROMOTABLE_NP_DTYPES.get(tensor.elem_type)
    if np_dtype is None or not tensor.HasField("shape"):
        return None
    dims = []
    for dim in tensor.shape.dim:
        if not dim.HasField("dim_value") or dim.dim_value < 0:
            return None
        dims.append(dim.dim_value)
    if max_elements is not None and math.prod(dims) > max_elements:
        return None
    return np_dtype, tuple(dims)


def _small_concrete_spec(info: onnx.ValueInfoProto | None):
    return _concrete_spec(info, max_elements=_MAX_PROMOTED_CONSTANT_ELEMENTS)


def _has_constant_only_retained_op(source_graph, retained_nodes, live_source_inputs):
    """P5 guard: reject boundary freezes that turn a live-fed retained node constant-only."""
    source_live = {v.name for v in source_graph.input if v.name}
    for node in source_graph.node:
        if any(name in source_live for name in node_proto_inputs(node) if name):
            source_live.update(out for out in node.output if out)
    live_values = set(live_source_inputs)
    for node in retained_nodes:
        inps = tuple(name for name in node_proto_inputs(node) if name)
        if inps and any(name in source_live for name in inps):
            if not any(name in live_values for name in inps):
                return True
            live_values.update(out for out in node.output if out)
    return False


_FREEZE_INPUTS_ENV = "ONNX_REDUCE_FREEZE_INPUTS"


def _load_reference_inputs():
    path = os.environ.get(_FREEZE_INPUTS_ENV)
    if not path:
        return {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {key: np.array(archive[key], copy=True) for key in archive.files}
    except Exception:
        return {}


def _deterministic_input_array(np_dtype, dims, seed, *, name=None, reference_inputs=None):
    if reference_inputs and name in reference_inputs:
        ref = reference_inputs[name]
        if isinstance(ref, np.ndarray) and ref.size == math.prod(dims):
            return np.ascontiguousarray(ref.reshape(dims).astype(np_dtype, copy=False))
    rng = np.random.default_rng(seed)
    if np.issubdtype(np_dtype, np.floating):
        return (rng.standard_normal(dims) * 0.5).astype(np_dtype)
    if np_dtype is np.bool_:
        return rng.integers(0, 2, size=dims, dtype=np.bool_)
    return np.zeros(dims, dtype=np_dtype)


def _freeze_boundary_tensors(model, freeze_names, infos, inferred):
    """Evaluate upstream ancestor cone once per model version and cache frozen initializers."""
    source = model._snapshot
    view = model._extraction_view
    cache = model.__dict__.setdefault("_frozen_boundary_cache", {})
    for name in freeze_names:
        if name in cache and cache[name] is None:
            raise EditApplicationError("boundary tensor could not be evaluated for freezing")
    missing = [name for name in freeze_names if name not in cache]
    if missing:
        known_bytes = 0
        known_elements = 0
        for name in missing:
            spec = _concrete_spec(inferred.get(name)) or _concrete_spec(infos.get(name))
            if spec is not None:
                np_dtype, dims = spec
                elems = math.prod(dims)
                known_elements += elems
                known_bytes += elems * np.dtype(np_dtype).itemsize
        if known_bytes > _MAX_FROZEN_BOUNDARY_BYTES:
            for name in missing:
                cache[name] = None
            raise EditApplicationError("boundary tensors exceed frozen byte limit")

        ancestor_set: set[int] = set()
        stack = list(missing)
        while stack:
            value_name = stack.pop()
            link = view.links.get(value_name)
            if link is None or link.producer is None or link.producer in ancestor_set:
                continue
            ancestor_set.add(link.producer)
            stack.extend(view.dependencies[link.producer])
        ancestor_indices = tuple(sorted(ancestor_set))
        functions = {(f.domain, f.name) for f in source.functions}
        if not ancestor_indices or any(
            source.graph.node[i].domain not in {"", "ai.onnx"}
            or (source.graph.node[i].domain, source.graph.node[i].op_type) in functions
            or any(
                a.type in {onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS}
                for a in source.graph.node[i].attribute
            )
            for i in ancestor_indices
        ):
            for name in missing:
                cache[name] = None
            raise EditApplicationError("upstream cone is not supported for boundary freezing")

        prefix_nodes = [source.graph.node[i] for i in ancestor_indices]
        prefix_produced = {n for node in prefix_nodes for n in node.output if n}
        prefix_needed = dict.fromkeys(
            n for i in ancestor_indices for n in view.dependencies[i] if n
        )
        prefix_external = {n for n in prefix_needed if n not in prefix_produced}
        prefix_graph = _copy_except(
            source.graph,
            {
                "node",
                "input",
                "output",
                "value_info",
                "initializer",
                "sparse_initializer",
                "quantization_annotation",
            },
        )
        prefix_graph.node.extend(prefix_nodes)
        prefix_inputs = []
        for name in prefix_needed:
            if name not in prefix_external:
                continue
            if name in view.weights:
                tensor = prefix_graph.initializer.add()
                tensor.CopyFrom(view.weights[name])
                tensor.name = name
            elif name in view.sparse_weights:
                prefix_graph.sparse_initializer.append(view.sparse_weights[name])
            else:
                prefix_inputs.append(name)

        source_input_order = {v.name: idx for idx, v in enumerate(source.graph.input) if v.name}
        reference_inputs = _load_reference_inputs()
        feeds = {}
        for name in prefix_inputs:
            info = view.infos.get(name)
            spec = _concrete_spec(info)
            if spec is None:
                for item in missing:
                    cache[item] = None
                raise EditApplicationError("boundary freeze requires concrete static graph inputs")
            entry = onnx.ValueInfoProto(name=name)
            entry.type.CopyFrom(info.type)
            prefix_graph.input.append(entry)
            np_dtype, dims = spec
            seed = source_input_order.get(name, 0) + 1
            feeds[name] = _deterministic_input_array(
                np_dtype, dims, seed, name=name, reference_inputs=reference_inputs
            )
        for name in missing:
            out_info = inferred.get(name) or infos.get(name)
            entry = onnx.ValueInfoProto(name=name)
            if out_info is not None and out_info.HasField("type"):
                entry.type.CopyFrom(out_info.type)
            prefix_graph.output.append(entry)

        prefix_proto = _copy_except(source, {"graph"})
        prefix_proto.graph.CopyFrom(prefix_graph)
        try:
            try:
                import onnxruntime as ort
            except ImportError:
                ort = None

            if ort is not None:
                sess_opts = ort.SessionOptions()
                sess_opts.log_severity_level = 4
                session = ort.InferenceSession(
                    prefix_proto.SerializeToString(),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                arrays = session.run(missing, feeds)
            else:
                if (
                    len(prefix_nodes) > _MAX_REF_EVAL_NODES
                    or sum(arr.size for arr in feeds.values()) > _MAX_REF_EVAL_ELEMENTS
                    or known_elements > _MAX_REF_EVAL_ELEMENTS
                ):
                    raise EditApplicationError("upstream cone exceeds reference evaluator limits")
                from onnx.reference import ReferenceEvaluator

                arrays = ReferenceEvaluator(prefix_proto).run(missing, feeds)

            for name, value in zip(missing, arrays, strict=True):
                if not isinstance(value, np.ndarray) or value.nbytes > _MAX_FROZEN_BOUNDARY_BYTES:
                    raise EditApplicationError("evaluated boundary tensor is invalid or too large")
                arr = np.ascontiguousarray(value)
                cache[name] = (numpy_helper.from_array(arr, name), arr.nbytes)
        except Exception as exc:
            for name in missing:
                cache[name] = None
            if isinstance(exc, EditApplicationError):
                raise
            raise EditApplicationError(f"boundary freeze evaluation failed: {exc}") from exc

    total_bytes = sum(cache[name][1] for name in freeze_names)
    if total_bytes > _MAX_FROZEN_BOUNDARY_BYTES:
        raise EditApplicationError("frozen boundary tensors exceed byte limit")
    return {name: cache[name][0] for name in freeze_names}


def _copy_except(message, excluded):
    result = type(message)()
    for field, value in message.ListFields():
        if field.name in excluded:
            continue
        if field.is_repeated:
            getattr(result, field.name).extend(value)
        elif field.message_type is not None:
            getattr(result, field.name).CopyFrom(value)
        else:
            setattr(result, field.name, value)
    return result


def _interface_mapping(current, original, *, allow_unused=False):
    if len(current) > len(original) or (not allow_unused and len(current) != len(original)):
        raise EditApplicationError("fragment cannot preserve the original interface arity")
    remaining = {value.name: value for value in original}
    mapping = {}
    # Bind retained names first; positional matching would swap a retained
    # boolean condition with a new float capture on control-flow fragments.
    for value in current:
        if value.name in remaining and value.type == remaining[value.name].type:
            mapping[value.name] = value.name
            del remaining[value.name]
    for value in current:
        if value.name in mapping:
            continue
        match = next((name for name, old in remaining.items() if old.type == value.type), None)
        if match is None:
            raise EditApplicationError(
                "fragment cannot preserve original interface types and shapes"
            )
        mapping[value.name] = match
        del remaining[match]
    return mapping


def _rename_scope(graph, mapping, *, root=False):
    defined = {v.name for v in graph.input}
    defined.update(t.name for t in graph.initializer)
    defined.update(t.values.name for t in graph.sparse_initializer)
    defined.update(name for node in graph.node for name in node.output if name)
    if root:
        if any(new in defined and new not in mapping for new in mapping.values()):
            raise EditApplicationError("interface alias collides with a retained definition")
    else:
        from onnx_reduce.model.operations.graphs import references

        used = references(graph)
        mapping = {old: new for old, new in mapping.items() if old not in defined and old in used}
        if any(new in defined for new in mapping.values()):
            raise EditApplicationError("interface alias would shadow a subgraph capture")
    for node in graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = mapping.get(name, name)
        if root:
            for i, name in enumerate(node.output):
                node.output[i] = mapping.get(name, name)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _rename_scope(attr.g, mapping)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    _rename_scope(child, mapping)
    for info in (*graph.input, *graph.output, *graph.value_info):
        info.name = mapping.get(info.name, info.name)
    for annotation in graph.quantization_annotation:
        annotation.tensor_name = mapping.get(annotation.tensor_name, annotation.tensor_name)
        for entry in annotation.quant_parameter_tensor_names:
            entry.value = mapping.get(entry.value, entry.value)


def _preserve_interface(graph, original):
    original_inputs = {value.name for value in original.input}
    passthrough_sources = (
        original_inputs
        | {t.name for t in original.initializer}
        | {t.values.name for t in original.sparse_initializer}
    )
    passthrough_outputs = {v.name for v in original.output if v.name in passthrough_sources}
    produced_original_outputs = [v for v in original.output if v.name not in passthrough_outputs]
    produced_current_outputs = [v for v in graph.output if v.name not in passthrough_outputs]
    if not produced_original_outputs and produced_current_outputs:
        raise EditApplicationError("interface output would redefine an original graph input")
    inputs = _interface_mapping(graph.input, original.input, allow_unused=True)
    outputs = _interface_mapping(produced_current_outputs, produced_original_outputs)
    mapping = dict(inputs)
    for old, new in outputs.items():
        if old in mapping and mapping[old] != new:
            raise EditApplicationError("conflicting input/output aliases")
        mapping[old] = new
    if len(set(mapping.values())) != len(mapping):
        raise EditApplicationError("interface aliases merge different values")
    mapping = {old: new for old, new in mapping.items() if old != new}
    _rename_scope(graph, mapping, root=True)
    if any(
        name in original_inputs or name in passthrough_outputs
        for node in graph.node
        for name in node.output
        if name
    ):
        raise EditApplicationError("interface output would redefine an original graph input")
    # Keep the exact original ordering, types and annotations, including unused
    # inputs that a fixed-interface test may still supply.
    del graph.input[:]
    graph.input.extend(original.input)
    del graph.output[:]
    graph.output.extend(original.output)
    needed_defaults = {value.name for value in graph.input} | passthrough_outputs
    defaults = {t.name: t for t in original.initializer}
    retained = {t.name for t in graph.initializer}
    for name in needed_defaults:
        if name in defaults and name not in retained:
            graph.initializer.append(defaults[name])
    sparse_defaults = {t.values.name: t for t in original.sparse_initializer}
    sparse_retained = {t.values.name for t in graph.sparse_initializer}
    for name in needed_defaults:
        if name in sparse_defaults and name not in sparse_retained:
            graph.sparse_initializer.append(sparse_defaults[name])


def extract_nodes(model, edit):
    """Expose live fragment outputs and retain only its inputs and weights.

    Dropping the old graph outputs is part of the same checked edit. Otherwise
    a retained fault carrier can become dead code when its tail is deleted.
    """
    source = model._snapshot
    indices = tuple(sorted(set(edit.indices)))
    if not indices or any(i < 0 or i >= len(source.graph.node) for i in indices):
        raise EditApplicationError("extraction requires nonempty, in-range node indices")
    view = model._extraction_view
    selected = set(indices)
    nodes = [source.graph.node[i] for i in indices]
    produced = {name for node in nodes for name in node.output if name}
    needed = dict.fromkeys(name for i in indices for name in view.dependencies[i])
    external = {name for name in needed if name not in produced}
    outputs = [
        name
        for node in nodes
        for name in node.output
        if name
        and (
            view.links[name].is_graph_output
            or not view.links[name].consumers
            or any(i not in selected for i in view.links[name].consumers)
        )
    ]
    if edit.outputs is not None:
        if (
            not edit.outputs
            or len(set(edit.outputs)) != len(edit.outputs)
            or any(name not in produced for name in edit.outputs)
        ):
            raise EditApplicationError("fragment outputs must be unique retained node outputs")
        outputs = list(edit.outputs)
    if not outputs:
        raise EditApplicationError("extracted fragment has no named live outputs")
    graph = _copy_except(
        source.graph,
        {
            "node",
            "input",
            "output",
            "value_info",
            "initializer",
            "sparse_initializer",
            "quantization_annotation",
        },
    )
    graph.node.extend(nodes)
    weights = view.weights
    materialized = {}
    if edit.materialize_shapes:
        from onnx_reduce.model.operations.constant_shapes import constant_shapes

        shape_names = dict.fromkeys(
            name
            for node in nodes
            for name in _shape_input_names(node)
            if name in external and name not in weights
        )
        allow_scalars = any(
            node.op_type not in {"Expand", "Reshape", "Tile", "ConstantOfShape"} for node in nodes
        )
        materialized = constant_shapes(model, shape_names, allow_scalars=allow_scalars)
        if not materialized:
            raise EditApplicationError("fragment has no bounded constant shape boundary")
        weights = {**weights, **materialized}
    for name in needed:
        if name not in external:
            continue
        if name in weights:
            tensor = graph.initializer.add()
            tensor.CopyFrom(weights[name])
            tensor.name = name
        elif name in view.sparse_weights:
            graph.sparse_initializer.append(view.sparse_weights[name])
    input_names = [
        name
        for name in needed
        if name in external and name not in weights and name not in view.sparse_weights
    ]
    boundary = tuple(dict.fromkeys((*input_names, *outputs)))
    infos: dict[str, onnx.ValueInfoProto] = {}
    missing: list[str] = []
    for name in boundary:
        info = view.infos.get(name)
        if info is not None:
            infos[name] = info
            has_type = info.HasField("type")
            if not has_type or (
                info.type.HasField("tensor_type")
                and (
                    not info.type.tensor_type.elem_type
                    or not info.type.tensor_type.HasField("shape")
                )
            ):
                missing.append(name)
        else:
            missing.append(name)
    inferred = model._infer_value_infos(missing) if missing else {}
    if edit.promote_constants and edit.freeze_boundary:
        raise EditApplicationError("freeze_boundary cannot be combined with promote_constants")
    promoted_constants: dict[str, onnx.TensorProto] = {}
    if edit.promote_constants:
        for name in input_names:
            source_info = infos.get(name)
            inferred_info = inferred.get(name)
            spec = _small_concrete_spec(inferred_info) or _small_concrete_spec(source_info)
            if spec is not None:
                np_dtype, dims = spec
                promoted_constants[name] = numpy_helper.from_array(
                    np.zeros(dims, dtype=np_dtype), name
                )
        if not promoted_constants:
            raise EditApplicationError(
                "fragment has no small concrete boundary inputs to promote as constants"
            )
        for tensor in promoted_constants.values():
            graph.initializer.append(tensor)
        input_names = [name for name in input_names if name not in promoted_constants]
    elif edit.freeze_boundary:
        source_inputs = {v.name for v in source.graph.input if v.name}
        live_source_inputs = [name for name in input_names if name in source_inputs]
        freeze_names = [name for name in input_names if name not in source_inputs]
        if not freeze_names:
            raise EditApplicationError("fragment has no upstream boundary tensors to freeze")
        if source_inputs and not live_source_inputs:
            raise EditApplicationError("boundary freeze requires at least one live graph input")
        if _has_constant_only_retained_op(source.graph, nodes, live_source_inputs):
            raise EditApplicationError("boundary freeze would make retained operator constant-only")
        frozen = _freeze_boundary_tensors(model, freeze_names, infos, inferred)
        for tensor in frozen.values():
            entry = graph.initializer.add()
            entry.CopyFrom(tensor)
        input_names = live_source_inputs
    for names, destination in ((input_names, graph.input), (outputs, graph.output)):
        for name in names:
            source_info = infos.get(name)
            inferred_info = inferred.get(name)
            entry = onnx.ValueInfoProto(name=name)
            if inferred_info is not None and inferred_info.HasField("type"):
                entry.type.CopyFrom(inferred_info.type)
            elif source_info is not None and source_info.HasField("type"):
                entry.type.CopyFrom(source_info.type)
            if source_info is not None and source_info.doc_string:
                entry.doc_string = source_info.doc_string
            destination.append(entry)
    defined = produced | external
    graph.value_info.extend(
        v for v in source.graph.value_info if v.name in defined and v.name not in boundary
    )
    # Keep annotations only when their referenced resources remain in scope.
    graph.quantization_annotation.extend(
        annotation
        for annotation in source.graph.quantization_annotation
        if annotation.tensor_name in defined
        and all(item.value in defined for item in annotation.quant_parameter_tensor_names)
    )
    if edit.preserve_interface:
        _preserve_interface(graph, source.graph)
    proto = _copy_except(source, {"graph"})
    proto.graph.CopyFrom(graph)
    if materialized:
        try:
            proto = onnx.shape_inference.infer_shapes(proto)
        except Exception:
            # The normal configured validator still decides candidate validity.
            pass
    return proto, tuple(model.node_ids[i] for i in indices)
