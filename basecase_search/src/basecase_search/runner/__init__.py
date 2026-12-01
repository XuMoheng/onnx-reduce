"""Dual-mode SQLite WAL proxy and ReducerSUT adapters."""

from basecase_search.runner.proxy import (
    build_proxy_command,
    export_trace_jsonl,
    init_proxy_db,
    read_proxy_calls,
)
from basecase_search.runner.sut_onnx_reduce import ONNX_REDUCE_PRESETS, OnnxReduceSUT
from basecase_search.runner.sut_ref_chop import ExternalCommandSUT, IdealBinaryChopRefSUT

__all__ = [
    "ONNX_REDUCE_PRESETS",
    "ExternalCommandSUT",
    "IdealBinaryChopRefSUT",
    "OnnxReduceSUT",
    "build_proxy_command",
    "export_trace_jsonl",
    "init_proxy_db",
    "read_proxy_calls",
]
