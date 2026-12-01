"""Utility helpers for inspecting and serializing ONNX ModelProto objects."""

from __future__ import annotations

from basecase_search.utils.onnx_tools import (
    count_nodes,
    count_tensor_elements,
    count_value_info,
    model_sha256_and_size,
    op_histogram,
    walk_all_graphs,
)

__all__ = [
    "count_nodes",
    "count_tensor_elements",
    "count_value_info",
    "model_sha256_and_size",
    "op_histogram",
    "walk_all_graphs",
]
