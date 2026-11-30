"""ONNX candidate rules: read model queries and produce ordered edit descriptions."""

from collections import Counter
from dataclasses import replace
from itertools import chain

import onnx

from onnx_reduce.edits import (
    BypassNode,
    Candidate,
    CleanupGraph,
    DeleteSubgraphNodes,
    DropNodeAttribute,
    ResizeOperator,
    ShrinkDimension,
)
from onnx_reduce.model.operations.graphs import walk_graphs
from onnx_reduce.model.operations.local_tensors import plan
from onnx_reduce.model.operations.rewrites import (
    function_keys,
    opset_versions,
    optional_attributes,
    reshape_alias_target,
)
from onnx_reduce.model.operations.tensors import tensors
from onnx_reduce.passes.groups import deletion_groups


def supports_rewrites(model):
    return hasattr(model, "candidate_snapshot") or hasattr(model, "rewrite_candidates")


def rewrite_candidates(model, kind):
    """Select rules in the pass layer; adapters only expose a read-only query view."""
    if not hasattr(model, "candidate_snapshot"):
        # Older third-party adapters may supply their own candidate extension.
        if hasattr(model, "rewrite_candidates"):
            yield from model.rewrite_candidates(kind)
        return
    proto = model.candidate_snapshot()
    if kind == "tensors":
        yield from local_tensor_candidates(proto)
        yield from tensor_candidates(proto)
    elif kind == "subgraphs":
        yield from subgraph_candidates(proto)
    else:
        yield from node_candidates(proto, kind)


_MAX_RESHAPE_ALIAS_CANDIDATES = 16
_SINGLE_DATA_INPUT_OPS = frozenset(
    {
        "Clip",
        "ConstantOfShape",
        "Expand",
        "Gather",
        "GatherElements",
        "GatherND",
        "Pad",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceSum",
        "ReduceSumSquare",
        "Reshape",
        "Resize",
        "Slice",
        "Squeeze",
        "Tile",
        "Unsqueeze",
    }
)


def reshape_alias_candidates(proto, *, graph=None, limit=_MAX_RESHAPE_ALIAS_CANDIDATES):
    """Yield bounded input/constant alias Reshape folding candidates."""
    if graph is None:
        graph = proto.graph
    functions = function_keys(proto)
    emitted = 0
    for index, node in enumerate(graph.node):
        if emitted >= limit:
            return
        if (
            node.domain in {"", "ai.onnx"}
            and node.op_type == "Reshape"
            and len(node.output) == 1
            and node.output[0]
            and reshape_alias_target(proto, graph, index, functions=functions) is not None
        ):
            emitted += 1
            yield Candidate((BypassNode(index, 0, redeclare_shape=True), CleanupGraph()))


def _node_candidates_for_graph(
    proto, graph, kind, *, versions=None, functions=None, allow_reshape_alias=False
):
    alias_emitted = 0
    for index, node in enumerate(graph.node):
        if kind == "bypass" and len(node.output) == 1 and node.output[0]:
            if (
                allow_reshape_alias
                and alias_emitted < _MAX_RESHAPE_ALIAS_CANDIDATES
                and node.domain in {"", "ai.onnx"}
                and node.op_type == "Reshape"
                and reshape_alias_target(proto, graph, index, functions=functions) is not None
            ):
                alias_emitted += 1
                yield Candidate((BypassNode(index, 0, redeclare_shape=True), CleanupGraph()))
            single_data = node.domain in {"", "ai.onnx"} and node.op_type in _SINGLE_DATA_INPUT_OPS
            for input_index, name in enumerate(node.input):
                if single_data and input_index > 0:
                    break
                if name and name != node.output[0]:
                    yield Candidate((BypassNode(index, input_index),))
        elif kind == "attributes":
            for name in optional_attributes(proto, node, versions=versions, functions=functions):
                yield Candidate((DropNodeAttribute(index, name),))


def _value_type_key(info):
    if not info.type.HasField("tensor_type"):
        return None
    tensor = info.type.tensor_type
    elem_type = tensor.elem_type or None
    if tensor.HasField("shape"):
        dims = tuple(
            dim.dim_value if dim.HasField("dim_value") else dim.dim_param or None
            for dim in tensor.shape.dim
        )
    else:
        dims = None
    return elem_type, dims


_UNSAFE_UNTYPED_BYPASS_OPS = frozenset(
    {
        "AveragePool",
        "Cast",
        "Concat",
        "Conv",
        "ConvTranspose",
        "Expand",
        "Flatten",
        "Gather",
        "GatherElements",
        "GatherND",
        "Gemm",
        "GlobalAveragePool",
        "GlobalMaxPool",
        "MatMul",
        "MaxPool",
        "Pad",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceSum",
        "ReduceSumSquare",
        "Reshape",
        "Resize",
        "Shape",
        "Slice",
        "Split",
        "Squeeze",
        "Tile",
        "Transpose",
        "Unsqueeze",
    }
)


def bypass_sites(proto, *, graph=None) -> tuple[tuple[int, int], ...]:
    """Select one compatible dataflow bypass input per node for batching."""
    if graph is None:
        graph = proto.graph
    nodes = graph.node
    if not nodes:
        return ()
    types = {}
    for info in chain(graph.input, graph.value_info, graph.output):
        key = _value_type_key(info)
        if key is not None:
            types[info.name] = key
    constants = {tensor.name for tensor in graph.initializer}
    for tensor in graph.initializer:
        types[tensor.name] = (tensor.data_type, tuple(tensor.dims))
    for tensor in graph.sparse_initializer:
        constants.add(tensor.values.name)
        types[tensor.values.name] = (tensor.values.data_type, tuple(tensor.dims))
    for node in nodes:
        if node.domain in {"", "ai.onnx"} and node.op_type == "Constant" and len(node.output) == 1:
            out = node.output[0]
            if out:
                constants.add(out)
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                        types[out] = (attr.t.data_type, tuple(attr.t.dims))
                        break
    outputs = {value.name for value in graph.output}
    sites = []
    for index, node in enumerate(nodes):
        if len(node.output) != 1 or not node.output[0]:
            continue
        out = node.output[0]
        out_type = types.get(out)
        shape_changing = (
            node.domain in {"", "ai.onnx"} and node.op_type in _UNSAFE_UNTYPED_BYPASS_OPS
        )
        choices = []
        for input_index, name in enumerate(node.input):
            if not name or name == out or (out in outputs and name in outputs):
                continue
            inp_type = types.get(name)
            shape_rank = 1
            if out_type is not None and inp_type is not None:
                if (
                    out_type[0] is not None
                    and inp_type[0] is not None
                    and out_type[0] != inp_type[0]
                ):
                    continue
                if out_type[1] is not None and inp_type[1] is not None:
                    if out_type[1] != inp_type[1]:
                        continue
                    shape_rank = 0
                elif shape_changing:
                    continue
            elif shape_changing:
                continue
            choices.append((name in constants, shape_rank, input_index))
        if choices:
            sites.append((index, min(choices)[2]))
    return tuple(sites)


def bypass_batch_candidates(proto, *, sites=None, graph=None, graph_path=()):
    """Coarse-to-fine batched bypasses (size >= 2) paired with graph cleanup."""
    if graph is None:
        graph = proto.graph
    if sites is None:
        sites = bypass_sites(proto, graph=graph)
    if len(sites) < 2:
        return
    nodes = graph.node
    identities = tuple(
        (i, inp)
        for i, inp in sites
        if nodes[i].domain in {"", "ai.onnx"} and nodes[i].op_type == "Identity"
    )
    seen = set()
    if len(identities) >= 2:
        seen.add(identities)
        yield Candidate(
            (*(BypassNode(i, inp, graph_path) for i, inp in reversed(identities)), CleanupGraph())
        )
    if len(sites) >= 4:
        counts = Counter((nodes[i].domain, nodes[i].op_type) for i, _ in sites)
        rare_ops = {op for op, n in counts.items() if n <= 2}
        rare_count = sum(counts[op] for op in rare_ops)
        if 0 < rare_count <= 4 and rare_count < len(sites):
            non_rare = tuple(
                (i, inp) for i, inp in sites if (nodes[i].domain, nodes[i].op_type) not in rare_ops
            )
            if len(non_rare) >= 2 and non_rare not in seen:
                seen.add(non_rare)
                yield Candidate(
                    (
                        *(BypassNode(i, inp, graph_path) for i, inp in reversed(non_rare)),
                        CleanupGraph(),
                    )
                )
            outputs = {v.name for v in graph.output}
            internal_non_rare = tuple(
                (i, inp)
                for i, inp in non_rare
                if not any(out in outputs for out in nodes[i].output)
            )
            if len(internal_non_rare) >= 2 and internal_non_rare not in seen:
                seen.add(internal_non_rare)
                yield Candidate(
                    (
                        *(BypassNode(i, inp, graph_path) for i, inp in reversed(internal_non_rare)),
                        CleanupGraph(),
                    )
                )

    def _emit_batch(chunk):
        return Candidate(
            (*(BypassNode(i, inp, graph_path) for i, inp in reversed(chunk)), CleanupGraph())
        )

    min_chunk = max(2, len(sites) // 8) if len(sites) > 64 else 2
    groups = deletion_groups(sites)
    emitted_groups = 0
    strided_emitted = False
    for chunk in groups:
        if len(chunk) < min_chunk:
            break
        if chunk in seen:
            continue
        seen.add(chunk)
        emitted_groups += 1
        yield _emit_batch(chunk)
        if emitted_groups == 3 and len(sites) >= 16 and not graph_path:
            # Contiguous cuts can all hit a distributed multi-node trigger.
            # After the full batch and first halves, try at most four frequent
            # operator families as noncontiguous batches. Reuse compatible
            # sites; no inference or model edits belong in candidate generation.
            counts = Counter((nodes[i].domain, nodes[i].op_type) for i, _ in sites)
            for family, count in counts.most_common(4):
                if not max(4, len(sites) // 4) <= count < len(sites):
                    continue
                grouped = tuple(
                    (i, inp) for i, inp in sites if (nodes[i].domain, nodes[i].op_type) == family
                )
                if grouped not in seen:
                    seen.add(grouped)
                    yield _emit_batch(grouped)
        if not strided_emitted and emitted_groups >= 3 and len(sites) >= 16:
            strided_emitted = True
            for stride in (5, 3, 2):
                if len(sites) % stride != 0:
                    continue
                for rem in range(stride):
                    strided = tuple(sites[idx] for idx in range(len(sites)) if idx % stride != rem)
                    if len(strided) >= 2 and strided not in seen:
                        seen.add(strided)
                        yield _emit_batch(strided)


def attribute_batch_candidates(proto, *, edits=None):
    """Coarse-to-fine batched optional-attribute drops (size >= 2)."""
    if edits is None:
        edits = tuple(candidate.edits[0] for candidate in node_candidates(proto, "attributes"))
    if len(edits) < 2:
        return
    for chunk in deletion_groups(edits):
        if len(chunk) < 2:
            continue
        yield Candidate(chunk)


def node_candidates(proto, kind):
    versions = opset_versions(proto) if kind == "attributes" else None
    functions = function_keys(proto)
    yield from _node_candidates_for_graph(
        proto,
        proto.graph,
        kind,
        versions=versions,
        functions=functions,
        allow_reshape_alias=(kind == "bypass"),
    )


def subgraph_candidates(proto, *, stage=None):
    versions = opset_versions(proto)
    functions = function_keys(proto)
    for path, graph in walk_graphs(proto):
        if not path:
            continue
        sites = bypass_sites(proto, graph=graph)
        if len(sites) >= 2:
            for candidate in bypass_batch_candidates(
                proto, sites=sites, graph=graph, graph_path=path
            ):
                if stage is None or (len(candidate.edits) - 1 > 1) == (stage == "coarse"):
                    yield candidate
        if stage in {None, "fine"}:
            for kind in ("bypass", "attributes"):
                for candidate in _node_candidates_for_graph(
                    proto, graph, kind, versions=versions, functions=functions
                ):
                    yield Candidate(tuple(replace(e, graph_path=path) for e in candidate.edits))
        for indices in deletion_groups(tuple(range(len(graph.node)))):
            if stage is None or (len(indices) > 1) == (stage == "coarse"):
                yield Candidate((DeleteSubgraphNodes(path, indices),))


def _shape_param_names(graph):
    names = set()
    for node in graph.node:
        if node.domain not in {"", "ai.onnx"}:
            continue
        if (
            node.op_type
            in {
                "Reshape",
                "Expand",
                "Tile",
                "Unsqueeze",
                "Squeeze",
                "ReduceSum",
                "ReduceMean",
                "ReduceMax",
                "ReduceMin",
                "ReduceProd",
                "ReduceL1",
                "ReduceL2",
                "ReduceLogSum",
                "ReduceLogSumExp",
                "ReduceSumSquare",
            }
            and len(node.input) > 1
            and node.input[1]
        ):
            names.add(node.input[1])
        elif node.op_type == "ConstantOfShape" and node.input and node.input[0]:
            names.add(node.input[0])
        elif node.op_type == "Slice" and len(node.input) >= 3:
            names.update(name for name in node.input[1:5] if name)
    return names


def tensor_candidates(proto):
    dimensions = set()
    for _, graph in walk_graphs(proto):
        shape_params = _shape_param_names(graph)
        for tensor in tensors(graph):
            if tensor.name in shape_params:
                continue
            dimensions.update(d for d in tensor.dims if d > 1)
        for value in graph.input:
            dimensions.update(
                d.dim_value
                for d in value.type.tensor_type.shape.dim
                if d.HasField("dim_value") and d.dim_value > 1
            )
    for old in sorted(dimensions, reverse=True):
        for new in sorted({1, old // 2, old - 1}):
            if 0 < new < old:
                yield Candidate((ShrinkDimension(old, new),))


def local_tensor_candidates(proto):
    for path, graph in walk_graphs(proto):
        for index, _ in enumerate(graph.node):
            for kind in ("contract", "conv_input", "conv_output", "reshape"):
                match = plan(graph, index, kind)
                if match is None:
                    continue
                _, old, unit = match
                targets = {unit, (old // 2 // unit) * unit, old - unit}
                for new in sorted(targets):
                    if 0 < new < old and new % unit == 0:
                        yield Candidate((ResizeOperator(index, kind, new, path),))
