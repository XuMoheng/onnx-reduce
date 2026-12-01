"""Pure ModelProto utilities for graph traversal, counting, and hashing."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import onnx


def _root_graph(model_or_graph: onnx.ModelProto | onnx.GraphProto) -> onnx.GraphProto:
    if isinstance(model_or_graph, onnx.ModelProto):
        return model_or_graph.graph
    return model_or_graph


def walk_all_graphs(
    model: onnx.ModelProto | onnx.GraphProto,
) -> Iterator[onnx.GraphProto]:
    """Yield the main graph and all recursively nested subgraph attributes."""
    stack: list[onnx.GraphProto] = [_root_graph(model)]
    while stack:
        graph = stack.pop()
        yield graph
        nested: list[onnx.GraphProto] = []
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    nested.append(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    nested.extend(attr.graphs)
        for subgraph in reversed(nested):
            stack.append(subgraph)


def count_nodes(model: onnx.ModelProto | onnx.GraphProto) -> tuple[int, int]:
    """Return ``(total_recursive_nodes, main_graph_nodes)``."""
    root = _root_graph(model)
    main_nodes = len(root.node)
    total_nodes = sum(len(graph.node) for graph in walk_all_graphs(root))
    return total_nodes, main_nodes


def _tensor_num_elements(tensor: onnx.TensorProto) -> int:
    if not tensor.dims:
        return 1
    return int(math.prod(int(dim) for dim in tensor.dims))


def count_tensor_elements(model: onnx.ModelProto | onnx.GraphProto) -> int:
    """Count total tensor elements across all initializers and Constant node tensors."""
    total = 0
    for graph in walk_all_graphs(model):
        for init in graph.initializer:
            total += _tensor_num_elements(init)
        for node in graph.node:
            if node.op_type != "Constant":
                continue
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR:
                    total += _tensor_num_elements(attr.t)
                elif attr.type == onnx.AttributeProto.TENSORS:
                    for tensor in attr.tensors:
                        total += _tensor_num_elements(tensor)
                elif attr.type == onnx.AttributeProto.FLOATS:
                    total += len(attr.floats)
                elif attr.type == onnx.AttributeProto.INTS:
                    total += len(attr.ints)
                elif attr.type == onnx.AttributeProto.STRINGS:
                    total += len(attr.strings)
                elif attr.type in (
                    onnx.AttributeProto.FLOAT,
                    onnx.AttributeProto.INT,
                    onnx.AttributeProto.STRING,
                ):
                    total += 1
    return total


def count_value_info(model: onnx.ModelProto | onnx.GraphProto) -> int:
    """Count total ``value_info`` entries across the main graph and all subgraphs."""
    return sum(len(graph.value_info) for graph in walk_all_graphs(model))


def op_histogram(model: onnx.ModelProto | onnx.GraphProto) -> dict[str, int]:
    """Return a sorted histogram of ``op_type`` counts across all recursive graphs."""
    counts: Counter[str] = Counter()
    for graph in walk_all_graphs(model):
        for node in graph.node:
            counts[node.op_type] += 1
    return dict(sorted(counts.items()))


def model_sha256_and_size(
    path_or_proto: Path | str | bytes | onnx.ModelProto,
) -> tuple[str, int]:
    """Return ``(sha256_hex, byte_size)`` for an ONNX file path, raw bytes, or ModelProto."""
    if isinstance(path_or_proto, onnx.ModelProto):
        raw = path_or_proto.SerializeToString(deterministic=True)
    elif isinstance(path_or_proto, bytes):
        raw = path_or_proto
    else:
        raw = Path(path_or_proto).read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)
