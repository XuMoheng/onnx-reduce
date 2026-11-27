"""Read-only ONNX graph queries and connection summaries over ModelProto."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import onnx

from onnx_reduce.types import RegionGraph, RegionValue

if TYPE_CHECKING:
    from onnx_reduce.model.adapter import OnnxModel


@dataclass(frozen=True)
class TensorLinks:
    """Summarize a main-graph value's links."""

    producer: int | None  # Main-graph producer index, or None if there is no producer
    consumers: tuple[int, ...]  # Main-graph consumer indices
    is_graph_input: bool
    is_graph_output: bool
    is_initializer: bool


@dataclass(frozen=True)
class ExtractionView:
    """Boundary lookups shared by every extraction on one immutable base."""

    links: dict[str, TensorLinks]
    dependencies: tuple[tuple[str, ...], ...]
    infos: dict[str, onnx.ValueInfoProto]
    weights: dict[str, onnx.TensorProto]
    sparse_weights: dict[str, onnx.SparseTensorProto]


def graph_captures(graph: onnx.GraphProto) -> set[str]:
    """Return outer value names captured by a nested attribute graph."""
    local = {v.name for v in graph.input if v.name}
    local.update(t.name for t in graph.initializer if t.name)
    local.update(t.values.name for t in graph.sparse_initializer if t.values.name)
    local.update(name for node in graph.node for name in node.output if name)
    refs = {v.name for v in graph.output if v.name}
    for node in graph.node:
        refs.update(name for name in node.input if name)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                refs.update(graph_captures(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    refs.update(graph_captures(child))
    return refs - local


def node_proto_inputs(node: onnx.NodeProto):
    """Yield direct inputs and outer captures of a main-graph NodeProto."""
    for name in node.input:
        if name:
            yield name
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
            yield from graph_captures(attr.g)
        elif attr.type == onnx.AttributeProto.GRAPHS:
            for child in attr.graphs:
                yield from graph_captures(child)


def proto_infos(model: OnnxModel) -> dict[str, onnx.ValueInfoProto]:
    graph = model._snapshot.graph
    infos = {
        v.name: onnx.helper.make_tensor_value_info(v.name, v.data_type, list(v.dims))
        for v in graph.initializer
        if v.name
    }
    infos.update({v.name: v for v in (*graph.input, *graph.value_info, *graph.output) if v.name})
    return infos


def extraction_view(model: OnnxModel) -> ExtractionView:
    graph = model._snapshot.graph
    links = model.tensor_index()
    dependencies: list[list[str]] = [[] for _ in graph.node]
    for name, link in links.items():
        for index in link.consumers:
            dependencies[index].append(name)
    infos = dict(model._proto_infos)
    weights = {tensor.name: tensor for tensor in graph.initializer}
    sparse = {tensor.values.name: tensor for tensor in graph.sparse_initializer}
    for name, tensor in sparse.items():
        infos.setdefault(
            name, onnx.helper.make_tensor_value_info(name, tensor.values.data_type, tensor.dims)
        )
    # Preserve constant input data when cutting its producer from a fragment.
    # Other producer computations are left to separate checked candidates.
    for node in graph.node:
        if node.domain not in {"", "ai.onnx"} or node.op_type != "Constant":
            continue
        if len(node.output) != 1 or not node.output[0]:
            continue
        tensor = next(
            (
                a.t
                for a in node.attribute
                if a.name == "value" and a.type == onnx.AttributeProto.TENSOR
            ),
            None,
        )
        if tensor is not None:
            name = node.output[0]
            weights[name] = tensor
            infos.setdefault(
                name, onnx.helper.make_tensor_value_info(name, tensor.data_type, tensor.dims)
            )
    return ExtractionView(links, tuple(map(tuple, dependencies)), infos, weights, sparse)


def tensor_index(model: OnnxModel) -> dict[str, TensorLinks]:
    """Summarize main-graph value links and roles, including nested outer captures."""

    graph = model._snapshot.graph
    links: dict[str, TensorLinks] = {}
    producers = {name: i for i, node in enumerate(graph.node) for name in node.output if name}
    consumers: dict[str, set[int]] = {}
    names = dict.fromkeys(v.name for v in graph.input if v.name)
    inputs = set(names)
    weights = {v.name for v in graph.initializer if v.name}
    names.update(dict.fromkeys(weights))
    for i, node in enumerate(graph.node):
        deps = tuple(node_proto_inputs(node))
        names.update(dict.fromkeys(name for name in (*node.output, *deps) if name))
        for name in deps:
            consumers.setdefault(name, set()).add(i)
    outputs = {v.name for v in graph.output if v.name}
    names.update(dict.fromkeys(v.name for v in graph.output if v.name))
    for name in names:
        links[name] = TensorLinks(
            producers.get(name),
            tuple(sorted(consumers.get(name, ()))),
            name in inputs,
            name in outputs,
            name in weights,
        )
    return links


def _region_graph(model: OnnxModel) -> RegionGraph:
    graph = model._snapshot.graph
    links = model.tensor_index()
    names: dict[str, None] = {}
    modules = []
    for node_id, node in zip(model.node_ids, graph.node, strict=True):
        props = {p.key: p.value for p in node.metadata_props}
        try:
            path = json.loads(props.get("onnx_reduce.module", ""))
        except (ValueError, TypeError):
            path = None
        if (
            isinstance(path, list)
            and 0 < len(path) <= 64
            and all(isinstance(part, str) and 0 < len(part) <= 512 for part in path)
        ):
            modules.append((node_id, tuple(path)))
        names.update(
            dict.fromkeys(name for name in (*node.output, *node_proto_inputs(node)) if name)
        )
    names.update(dict.fromkeys(v.name for v in graph.output if v.name))

    def complete(name: str) -> bool:
        info = model._proto_infos.get(name)
        return (
            info is not None
            and info.type.HasField("tensor_type")
            and info.type.tensor_type.elem_type != 0
            and info.type.tensor_type.HasField("shape")
        )

    return RegionGraph(
        model.node_ids,
        tuple(modules),
        tuple(
            RegionValue(
                model.node_ids[link.producer] if link.producer is not None else None,
                tuple(model.node_ids[i] for i in link.consumers),
                link.is_graph_output,
                complete(name),
            )
            for name in names
            for link in (links[name],)
        ),
    )


def region_graph(model: OnnxModel) -> RegionGraph:
    """Read-only graph summary; outer captures count as main-graph dependencies."""
    return model._region_graph


def dead_node_indices(model: OnnxModel) -> tuple[int, ...]:
    """Return main-graph node indices outside the backward closure of all outputs."""

    graph = model._snapshot.graph
    producers = {name: i for i, node in enumerate(graph.node) for name in node.output if name}
    pending = [v.name for v in graph.output if v.name]
    live: set[int] = set()
    while pending:
        index = producers.get(pending.pop())
        if index is not None and index not in live:
            live.add(index)
            pending.extend(node_proto_inputs(graph.node[index]))
    return tuple(i for i in range(len(graph.node)) if i not in live)


def unused_graph_resources(graph: onnx.GraphProto, kind: str) -> tuple[str, ...]:
    used = {name for node in graph.node for name in node_proto_inputs(node)}
    used.update(v.name for v in graph.output if v.name)
    return tuple(v.name for v in getattr(graph, kind) if v.name not in used)


def unused_input_names(model: OnnxModel) -> tuple[str, ...]:
    """Find graph inputs with no consumers that are not themselves graph outputs."""

    return unused_graph_resources(model._snapshot.graph, "input")


def unused_initializer_names(model: OnnxModel) -> tuple[str, ...]:
    """Find initializers with no consumers that are not themselves graph outputs."""

    return unused_graph_resources(model._snapshot.graph, "initializer")
