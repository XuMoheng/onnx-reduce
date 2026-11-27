"""Bounded, run-local shape and type inference summaries."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import onnx
from onnxscript import ir

from onnx_reduce.performance import count, measured
from onnx_reduce.preparation import current_preparation, metadata_key

if TYPE_CHECKING:
    from onnx_reduce.model.adapter import OnnxModel


def _infer_value_types(model: OnnxModel, values: Iterable[ir.Value]) -> dict[str, ir.Value]:
    """Infer types and shapes for main-graph promotions; return an empty mapping on failure."""

    missing = [value for value in values if value.name]
    if not missing:
        return {}
    caches = current_preparation()
    key = metadata_key("shape", model.canonical_hash()) if caches is not None else None
    summary = caches.shapes.get(key) if caches is not None else None
    if summary is None:
        summary = model._infer_type_summary()
        if caches is not None:
            caches.shapes.put(key, summary)
    # Empty bytes are a cached failure, distinct from a cache miss (None).
    graph = onnx.GraphProto.FromString(summary)
    wanted = {value.name for value in missing}
    return {
        value.name: ir.serde.deserialize_value_info_proto(value, None)
        for value in graph.value_info
        if value.name in wanted
    }


@measured("shape_inference")
def _infer_type_summary(model: OnnxModel) -> bytes:
    """Retain only main-graph names and types, without weights or IR references."""

    try:
        inferred_proto = onnx.shape_inference.infer_shapes(model._payload)
        graph = inferred_proto.graph
        # Match IR import semantics, including main-graph outputs whose types
        # come from graph.output instead of intermediate value_info, without
        # paying for a full ir.from_proto() round-trip of the whole model.
        by_name: dict[str, onnx.ValueInfoProto] = {}
        for info in graph.value_info:
            if info.name:
                by_name[info.name] = info
        for info in graph.output:
            if info.name and (info.HasField("type") or info.name not in by_name):
                by_name[info.name] = info
        for info in graph.input:
            if info.name:
                by_name[info.name] = info
        names = dict.fromkeys(
            name
            for name in (
                *(v.name for v in graph.input),
                *(out for node in graph.node for out in node.output),
            )
            if name
        )
        summary = onnx.GraphProto()
        for name in names:
            info = summary.value_info.add()
            info.name = name
            source = by_name.get(name)
            if source is not None and source.HasField("type"):
                info.type.CopyFrom(source.type)
        return summary.SerializeToString(deterministic=True)
    except Exception:
        count("shape_inference_failures")
        # An untyped promotion will be rejected by the configured checker.
        return b""
