"""Apply ordered edits directly to cloned ModelProtos while preserving node lineage."""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from typing import TYPE_CHECKING

import onnx

from onnx_reduce.edits import (
    BypassNode,
    Candidate,
    CleanupGraph,
    DeleteNodes,
    DeleteSubgraphNodes,
    DropInitializers,
    DropInputs,
    DropNodeAttribute,
    DropOutputs,
    ExtractNodes,
    ResizeOperator,
    ShrinkDimension,
)
from onnx_reduce.model.operations.extraction import _copy_except
from onnx_reduce.model.queries import node_proto_inputs, unused_graph_resources
from onnx_reduce.performance import count, measure, measured
from onnx_reduce.types import EditApplicationError

if TYPE_CHECKING:
    from onnx_reduce.model.adapter import OnnxModel


def _value_info_needs_inference(info: onnx.ValueInfoProto | None) -> bool:
    if info is None or not info.HasField("type"):
        return True
    if info.type.HasField("tensor_type"):
        tensor = info.type.tensor_type
        return not tensor.elem_type or not tensor.HasField("shape")
    return False


def _build_value_info(
    name: str,
    source: onnx.ValueInfoProto | None,
    inferred: onnx.ValueInfoProto | None,
) -> onnx.ValueInfoProto:
    info = onnx.ValueInfoProto(name=name)
    if inferred is not None and inferred.HasField("type"):
        info.type.CopyFrom(inferred.type)
    elif source is not None and source.HasField("type"):
        info.type.CopyFrom(source.type)
    if source is not None and source.doc_string:
        info.doc_string = source.doc_string
    return info


def _graph_infos(graph: onnx.GraphProto) -> dict[str, onnx.ValueInfoProto]:
    infos = {
        v.name: onnx.helper.make_tensor_value_info(v.name, v.data_type, list(v.dims))
        for v in graph.initializer
        if v.name
    }
    infos.update({v.name: v for v in (*graph.input, *graph.value_info, *graph.output) if v.name})
    return infos


def _is_graph_ordered(graph: onnx.GraphProto) -> bool:
    available = {v.name for v in graph.input if v.name}
    available.update(t.name for t in graph.initializer if t.name)
    available.update(t.values.name for t in graph.sparse_initializer if t.values.name)
    for node in graph.node:
        for name in node_proto_inputs(node):
            if name not in available:
                return False
        available.update(name for name in node.output if name)
    return True


def _toposort_graph(graph: onnx.GraphProto, ids: tuple[int, ...]) -> tuple[int, ...]:
    """Kahn topological sort preserving original relative order; keeps ids aligned."""
    nodes = list(graph.node)
    count_nodes = len(nodes)
    if count_nodes <= 1:
        return ids
    producers = {name: i for i, node in enumerate(nodes) for name in node.output if name}
    indegree = [0] * count_nodes
    dependents: list[list[int]] = [[] for _ in range(count_nodes)]
    for i, node in enumerate(nodes):
        deps = {producers[name] for name in node_proto_inputs(node) if name in producers}
        deps.discard(i)
        indegree[i] = len(deps)
        for dep in deps:
            dependents[dep].append(i)
    ready = [i for i in range(count_nodes) if indegree[i] == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        current = heapq.heappop(ready)
        order.append(current)
        for nxt in dependents[current]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != count_nodes:
        # Cyclic graph: preserve original order and let checker reject it.
        return ids
    reordered_nodes = [nodes[i] for i in order]
    del graph.node[:]
    graph.node.extend(reordered_nodes)
    return tuple(ids[i] for i in order)


def _delete_nodes_proto(
    proto: onnx.ModelProto,
    indices: Iterable[int],
    ids: tuple[int, ...],
    *,
    inference_source: OnnxModel,
) -> tuple[int, ...]:
    """Delete main-graph nodes and promote still-used boundary outputs to graph inputs."""
    graph = proto.graph
    node_count = len(graph.node)
    selected: list[int] = []
    seen: set[int] = set()
    for index in indices:
        if index < 0 or index >= node_count:
            raise EditApplicationError(f"node index {index} is out of range")
        if index not in seen:
            seen.add(index)
            selected.append(index)
    if not selected:
        return ids

    referenced = {
        name
        for i, node in enumerate(graph.node)
        if i not in seen
        for name in node_proto_inputs(node)
    }
    outputs = {v.name for v in graph.output if v.name}
    existing_inputs = {v.name for v in graph.input if v.name}
    removed = {name for i in selected for name in graph.node[i].output if name}
    promoted: list[str] = []
    promoted_set: set[str] = set()
    for i in selected:
        for name in graph.node[i].output:
            if name and (name in referenced or name in outputs) and name not in promoted_set:
                promoted_set.add(name)
                promoted.append(name)

    infos = _graph_infos(graph)
    missing = [name for name in promoted if _value_info_needs_inference(infos.get(name))]
    inferred = inference_source._infer_value_infos(missing) if missing else {}

    for name in promoted:
        info = _build_value_info(name, infos.get(name), inferred.get(name))
        if name not in existing_inputs:
            graph.input.append(info)
            existing_inputs.add(name)
        if name in outputs:
            for out in graph.output:
                if out.name == name:
                    out.CopyFrom(info)

    kept_vi = [v for v in graph.value_info if v.name not in removed]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    for index in sorted(seen, reverse=True):
        del graph.node[index]
    ids = tuple(node_id for i, node_id in enumerate(ids) if i not in seen)
    if _is_graph_ordered(graph):
        count("sort_skips")
    else:
        ids = _toposort_graph(graph, ids)
    return ids


def _drop_outputs_proto(proto: onnx.ModelProto, names: Iterable[str]) -> None:
    graph = proto.graph
    selected = set(names)
    outputs = [value for value in graph.output if value.name not in selected]
    if not outputs:
        raise EditApplicationError("cannot drop every graph output")
    missing = selected.difference(value.name for value in graph.output)
    if missing:
        raise EditApplicationError(f"unknown graph output(s): {', '.join(sorted(missing))}")
    del graph.output[:]
    graph.output.extend(outputs)


def _drop_inputs_proto(proto: onnx.ModelProto, names: Iterable[str]) -> None:
    graph = proto.graph
    selected = set(names)
    if not selected <= set(unused_graph_resources(graph, "input")):
        raise EditApplicationError("can only drop unused graph inputs")
    remaining = [value for value in graph.input if value.name not in selected]
    del graph.input[:]
    graph.input.extend(remaining)


def _drop_initializers_proto(proto: onnx.ModelProto, names: Iterable[str]) -> None:
    graph = proto.graph
    selected = set(names)
    if not selected <= set(unused_graph_resources(graph, "initializer")):
        raise EditApplicationError("can only drop unused initializers")
    remaining = [tensor for tensor in graph.initializer if tensor.name not in selected]
    del graph.initializer[:]
    graph.initializer.extend(remaining)


def _fast_drop_initializers(model: OnnxModel, names: Iterable[str]) -> OnnxModel:
    """Drop unused initializers without copying the discarded weight payloads."""
    from onnx_reduce.model.adapter import OnnxModel

    selected = set(names)
    if not selected <= set(model.unused_initializer_names()):
        raise EditApplicationError("can only drop unused initializers")
    source = model._snapshot
    with measure("clone"):
        graph = _copy_except(source.graph, {"initializer"})
        graph.initializer.extend(t for t in source.graph.initializer if t.name not in selected)
        proto = _copy_except(source, {"graph"})
        proto.graph.CopyFrom(graph)
    return OnnxModel._from_snapshot(proto, model.node_ids)


def _apply_proto_edit(proto: onnx.ModelProto, edit, ids: tuple[int, ...], inference_source):
    if isinstance(edit, DeleteNodes):
        return _delete_nodes_proto(proto, edit.indices, ids, inference_source=inference_source)
    if isinstance(edit, DropOutputs):
        _drop_outputs_proto(proto, edit.names)
        return ids
    if isinstance(edit, DropInputs):
        _drop_inputs_proto(proto, edit.names)
        return ids
    if isinstance(edit, DropInitializers):
        _drop_initializers_proto(proto, edit.names)
        return ids
    if isinstance(edit, ResizeOperator):
        from onnx_reduce.model.operations.local_tensors import resize_operator

        resize_operator(proto, edit)
        return ids
    if isinstance(edit, ShrinkDimension):
        from onnx_reduce.model.operations.tensors import shrink_dimension

        shrink_dimension(proto, edit.old, edit.new)
        return ids
    if isinstance(edit, (DeleteSubgraphNodes, CleanupGraph)):
        from onnx_reduce.model.operations.graphs import apply_graph_edit

        apply_graph_edit(proto, edit)
        return ids
    if isinstance(edit, (BypassNode, DropNodeAttribute)):
        from onnx_reduce.model.operations.rewrites import apply_rewrite

        apply_rewrite(proto, edit)
        if isinstance(edit, BypassNode) and not edit.graph_path:
            ids = ids[: edit.index] + ids[edit.index + 1 :]
        return ids
    raise EditApplicationError(f"unsupported edit: {type(edit).__name__}")


@measured("clone_and_edit")
def apply_candidate(model: OnnxModel, candidate: Candidate) -> OnnxModel:
    """Verify the base and apply edits to a clone; the engine decides acceptance."""

    from onnx_reduce.model.adapter import OnnxModel

    if candidate.base_digest is not None and candidate.base_digest != model.canonical_hash():
        raise EditApplicationError("candidate base digest does not match the model")
    edits = candidate.edits
    if not edits:
        return model.copy()
    if len(edits) == 1 and isinstance(edits[0], ExtractNodes):
        return _extract(model, edits[0])
    if len(edits) == 1 and isinstance(edits[0], DropInitializers):
        return _fast_drop_initializers(model, edits[0].names)

    result: OnnxModel = model
    edit_index = 0
    while edit_index < len(edits):
        edit = edits[edit_index]
        if isinstance(edit, ExtractNodes):
            result = _extract(result, edit)
            edit_index += 1
            continue
        # Coalesce consecutive in-place protobuf edits onto a single copied ModelProto.
        with measure("clone"):
            proto = result.to_proto()
        ids = result.node_ids
        step = 0
        while edit_index < len(edits) and not isinstance(edits[edit_index], ExtractNodes):
            source = result if step == 0 else OnnxModel._from_snapshot(proto, ids)
            ids = _apply_proto_edit(proto, edits[edit_index], ids, source)
            edit_index += 1
            step += 1
        result = OnnxModel._from_snapshot(proto, ids)
    return result


def _extract(model: OnnxModel, edit: ExtractNodes) -> OnnxModel:
    from onnx_reduce.model.adapter import OnnxModel
    from onnx_reduce.model.operations.extraction import extract_nodes

    proto, ids = extract_nodes(model, edit)
    return OnnxModel._from_snapshot(proto, ids)
