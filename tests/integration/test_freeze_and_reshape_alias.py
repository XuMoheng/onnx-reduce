"""Tests for P2 alias Reshape folding, P5 constant-folding guard, P1 boundary freezing, and P3 chain cuts."""

from __future__ import annotations

import sys
import types

import numpy as np
import onnx
import pytest
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator

from onnx_reduce.config import EngineConfig
from onnx_reduce.edits import BypassNode, Candidate, CleanupGraph, ExtractNodes
from onnx_reduce.engine import ReductionEngine
from onnx_reduce.failure_check.contract import FailureCheckResult
from onnx_reduce.model import OnnxModel
from onnx_reduce.passes.candidates import rewrite_candidates
from onnx_reduce.passes.extract import ExtractNodesPass
from onnx_reduce.types import EditApplicationError
from tests.helpers import chain_model, tensor_value


def _attention_layout_model():
    """24-node synthetic model: 8-node upstream + 10-node aux branch + 6-node layout tail."""
    nodes = [
        # Upstream subgraph (indices 0..7) producing `sg` of shape [8, 6, 6] (288 > 64 elements).
        h.make_node("Transpose", ["key"], ["key_t"], perm=[0, 1, 3, 2]),
        h.make_node("Reshape", ["key_t", "key_shape"], ["key_m"]),
        h.make_node("MatMul", ["upstream", "key_m"], ["scores"]),
        h.make_node("Mul", ["probs", "scores"], ["weighted"]),
        h.make_node("ReduceSum", ["weighted", "axes"], ["reduced"], keepdims=1),
        h.make_node("Sub", ["scores", "reduced"], ["centered"]),
        h.make_node("Mul", ["probs", "centered"], ["sg_raw"]),
        h.make_node("Identity", ["sg_raw"], ["sg"]),
        # Unrelated auxiliary branch (indices 8..17).
        h.make_node("Relu", ["aux_in"], ["aux_0"]),
        *(h.make_node("Relu", [f"aux_{i}"], [f"aux_{i + 1}"]) for i in range(8)),
        h.make_node("Relu", ["aux_8"], ["aux_out"]),
        # Downstream layout-sensitive chain (indices 18..23):
        # Reshape(att_q) -> MatMul -> Transpose -> Reshape -> Transpose -> MatMul
        h.make_node("Reshape", ["att_q", "q_shape"], ["q_heads"]),
        h.make_node("MatMul", ["sg", "q_heads"], ["mm1"]),
        h.make_node("Transpose", ["mm1"], ["t1"], perm=[0, 2, 1]),
        h.make_node("Reshape", ["t1", "mid_shape"], ["r1"]),
        h.make_node("Transpose", ["r1"], ["t2"], perm=[0, 2, 1]),
        h.make_node("MatMul", ["t2", "proj_w"], ["y"]),
    ]
    shapes = {
        "key_shape": [8, 4, 6],
        "axes": [2],
        "q_shape": [8, 6, 4],
        "mid_shape": [4, 8, 6],
    }
    inputs = [
        tensor_value("key", T.FLOAT, [2, 4, 6, 4]),
        tensor_value("upstream", T.FLOAT, [8, 6, 4]),
        tensor_value("probs", T.FLOAT, [8, 6, 6]),
        tensor_value("aux_in", T.FLOAT, [2, 2]),
        tensor_value("att_q", T.FLOAT, [2, 4, 6, 4]),
        tensor_value("proj_w", T.FLOAT, [4, 8, 5]),
    ]
    outputs = [
        tensor_value("y", T.FLOAT, [4, 6, 5]),
        tensor_value("aux_out", T.FLOAT, [2, 2]),
    ]
    initializers = [h.make_tensor(k, T.INT64, [len(v)], v) for k, v in shapes.items()]
    proto = h.make_model(
        h.make_graph(nodes, "layout_chain", inputs, outputs, initializers),
        opset_imports=[h.make_opsetid("", 18)],
    )
    return onnx.shape_inference.infer_shapes(proto)


def test_p2_redeclares_single_consumer_input_and_constant_alias_reshapes():
    proto = h.make_model(
        h.make_graph(
            [
                h.make_node("Reshape", ["att_q", "q_shape"], ["q_flat"]),
                h.make_node("Reshape", ["w_init", "w_shape"], ["w_flat"]),
                h.make_node("MatMul", ["q_flat", "w_flat"], ["y"]),
            ],
            "alias_reshape",
            [tensor_value("att_q", T.FLOAT, [2, 4, 6, 4])],
            [tensor_value("y", T.FLOAT, [8, 6, 5])],
            [
                h.make_tensor("q_shape", T.INT64, [3], [-1, 6, 4]),
                numpy_helper.from_array(
                    np.arange(160, dtype=np.float32).reshape(2, 4, 4, 5), "w_init"
                ),
                h.make_tensor("w_shape", T.INT64, [3], [8, 4, 5]),
            ],
        ),
        opset_imports=[h.make_opsetid("", 18)],
    )
    model = OnnxModel.from_proto(proto)
    alias_cands = [
        c
        for c in rewrite_candidates(model, "bypass")
        if getattr(c.edits[0], "redeclare_shape", False)
    ]
    assert len(alias_cands) == 2

    # Fold input Reshape (with -1 dim) and clean up q_shape.
    step1 = model.apply_candidate(
        Candidate((BypassNode(0, 0, redeclare_shape=True), CleanupGraph()))
    )
    assert step1.validate("strict").valid
    assert step1.op_types == ("Reshape", "MatMul")
    q_dims = [d.dim_value for d in step1.to_proto().graph.input[0].type.tensor_type.shape.dim]
    assert q_dims == [8, 6, 4]
    assert "q_shape" not in {t.name for t in step1.to_proto().graph.initializer}

    # Fold initializer Reshape and clean up w_shape.
    step2 = step1.apply_candidate(
        Candidate((BypassNode(0, 0, redeclare_shape=True), CleanupGraph()))
    )
    assert step2.validate("strict").valid
    assert step2.op_types == ("MatMul",)
    w_tensor = next(t for t in step2.to_proto().graph.initializer if t.name == "w_init")
    assert list(w_tensor.dims) == [8, 4, 5]
    assert "w_shape" not in {t.name for t in step2.to_proto().graph.initializer}


def test_p2_skips_interior_and_shared_input_reshapes():
    proto = h.make_model(
        h.make_graph(
            [
                h.make_node("Relu", ["shared_x"], ["side"]),
                h.make_node("Reshape", ["shared_x", "s1"], ["r_shared"]),
                h.make_node("Reshape", ["r_shared", "s2"], ["r_interior"]),
                h.make_node("Add", ["r_interior", "r_interior"], ["y"]),
            ],
            "non_foldable",
            [tensor_value("shared_x", T.FLOAT, [2, 4])],
            [tensor_value("y", T.FLOAT, [4, 2]), tensor_value("side", T.FLOAT, [2, 4])],
            [
                h.make_tensor("s1", T.INT64, [1], [8]),
                h.make_tensor("s2", T.INT64, [2], [4, 2]),
            ],
        ),
        opset_imports=[h.make_opsetid("", 18)],
    )
    model = OnnxModel.from_proto(proto)
    alias_cands = [
        c
        for c in rewrite_candidates(model, "bypass")
        if getattr(c.edits[0], "redeclare_shape", False)
    ]
    assert not alias_cands
    with pytest.raises(EditApplicationError, match="alias Reshape"):
        model.apply_candidate(Candidate((BypassNode(1, 0, redeclare_shape=True),)))
    with pytest.raises(EditApplicationError, match="alias Reshape"):
        model.apply_candidate(Candidate((BypassNode(2, 0, redeclare_shape=True),)))


def test_p5_guard_rejects_zero_live_input_and_constant_only_retained_operator():
    proto = h.make_model(
        h.make_graph(
            [
                h.make_node("Neg", ["x"], ["a"]),
                h.make_node("Relu", ["x"], ["b"]),
                h.make_node("MatMul", ["a", "b"], ["c"]),
                h.make_node("Add", ["c", "live_bias"], ["y"]),
            ],
            "const_fold_guard",
            [
                tensor_value("x", T.FLOAT, [2, 2]),
                tensor_value("live_bias", T.FLOAT, [2, 2]),
            ],
            [tensor_value("y", T.FLOAT, [2, 2])],
        ),
        opset_imports=[h.make_opsetid("", 18)],
    )
    model = OnnxModel.from_proto(onnx.shape_inference.infer_shapes(proto))
    # Keeping only node 2 (MatMul(a, b)) has NO live graph input -> rejected by P5.
    with pytest.raises(EditApplicationError, match="live graph input"):
        model.apply_candidate(Candidate((ExtractNodes((2,), freeze_boundary=True),)))
    # Keeping nodes (2, 3) has live_bias as a live input, but MatMul(a, b) still becomes constant-only -> rejected by P5.
    with pytest.raises(EditApplicationError, match="constant-only"):
        model.apply_candidate(Candidate((ExtractNodes((2, 3), freeze_boundary=True),)))


def test_p1_boundary_freeze_caches_and_prefers_optional_onnxruntime(monkeypatch):
    proto = _attention_layout_model()
    model = OnnxModel.from_proto(proto)
    calls = []

    class FakeSessionOptions:
        log_severity_level = 0

    class FakeSession:
        def __init__(self, payload, sess_options=None, providers=None):
            calls.append(providers)
            self._proto = onnx.load_from_string(payload)

        def run(self, outputs, feeds):
            return ReferenceEvaluator(self._proto).run(outputs, feeds)

    fake_ort = types.SimpleNamespace(
        SessionOptions=FakeSessionOptions,
        InferenceSession=FakeSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    frag1 = model.apply_candidate(
        Candidate((ExtractNodes((18, 19, 20, 21, 22, 23), freeze_boundary=True),))
    )
    assert frag1.validate("strict").valid
    assert frag1.node_count == 6
    assert set(frag1.input_names) == {"att_q", "proj_w"}
    frozen_sg = next(t for t in frag1.to_proto().graph.initializer if t.name == "sg")
    assert list(frozen_sg.dims) == [8, 6, 6]
    assert np.count_nonzero(numpy_helper.to_array(frozen_sg)) > 0
    assert calls == [["CPUExecutionProvider"]]

    # A second freeze cut on the same model version reuses cached `sg` without re-running ORT.
    frag2 = model.apply_candidate(
        Candidate((ExtractNodes((18, 19, 20, 21, 22), freeze_boundary=True),))
    )
    assert frag2.validate("strict").valid
    assert len(calls) == 1


def test_p3_emits_connected_dependency_chain_cuts_on_multi_branch_graph():
    proto = _attention_layout_model()
    model = OnnxModel.from_proto(proto)
    groups = [c.edits[0].indices for c in ExtractNodesPass().generate(model)]
    # P3 reverse-BFS chain cut isolates output `y`'s 14-node cone without the 10-node aux branch.
    y_cone = (0, 1, 2, 3, 4, 5, 6, 7, 18, 19, 20, 21, 22, 23)
    assert y_cone in groups
    # And P1 snaps to the clean 6-node live/frozen downstream seam.
    freeze_groups = [
        c.edits[0].indices for c in ExtractNodesPass().generate(model) if c.edits[0].freeze_boundary
    ]
    assert (18, 19, 20, 21, 22, 23) in freeze_groups
    assert len(freeze_groups) <= ExtractNodesPass._max_freeze_candidates


def test_p1_p2_p3_p5_end_to_end_reduces_layout_chain_to_five_nodes(tmp_path):
    proto = _attention_layout_model()
    model = OnnxModel.from_proto(proto)
    orig_inputs = {v.name for v in proto.graph.input}
    input_seeds = {v.name: idx + 1 for idx, v in enumerate(proto.graph.input)}
    base_feeds = {
        v.name: (
            np.random.default_rng(input_seeds[v.name]).standard_normal(
                [d.dim_value for d in v.type.tensor_type.shape.dim]
            )
            * 0.5
        ).astype(np.float32)
        for v in proto.graph.input
    }
    expected_y = ReferenceEvaluator(proto).run(["y"], base_feeds)[0]

    class LayoutNumericalCheck:
        """Simulates a layout-sensitive numerical bug on the 5-op downstream chain."""

        def run(self, path):
            cand = onnx.load(path)
            g = cand.graph
            input_names = {v.name for v in g.input}
            output_names = {v.name for v in g.output}
            if (
                "y" not in output_names
                or not {"att_q", "proj_w"} <= input_names
                or not input_names <= orig_inputs
            ):
                return FailureCheckResult.NOT_INTERESTING
            # Downstream layout chain MatMul -> Transpose -> Reshape -> Transpose -> MatMul must stay intact.
            ops = [n.op_type for n in g.node]
            required = ["MatMul", "Transpose", "Reshape", "Transpose", "MatMul"]
            pos = 0
            for op in ops:
                if pos < len(required) and op == required[pos]:
                    pos += 1
            if pos < len(required):
                return FailureCheckResult.NOT_INTERESTING
            # Run actual numerical evaluation (allowing view-reshaped inputs like att_q).
            feeds = {}
            for v in g.input:
                dims = tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
                arr = base_feeds[v.name]
                if arr.size != int(np.prod(dims)):
                    return FailureCheckResult.NOT_INTERESTING
                feeds[v.name] = arr.reshape(dims)
            try:
                actual_y = ReferenceEvaluator(cand).run(["y"], feeds)[0]
            except Exception:
                return FailureCheckResult.NOT_INTERESTING
            if actual_y.shape != expected_y.shape or not np.allclose(
                actual_y, expected_y, rtol=1e-4, atol=1e-5
            ):
                return FailureCheckResult.NOT_INTERESTING
            return FailureCheckResult.INTERESTING

    # Tight budget reaches the 5-node witness directly via prioritized P1 freeze + coarse P2 alias Reshape.
    fast_reduced, fast_report = ReductionEngine(
        config=EngineConfig(
            scheduler="staged",
            goal="fast",
            max_candidate_check_calls=25,
        )
    ).run(model, LayoutNumericalCheck(), tmp_path / "fast")
    assert fast_reduced.node_count == 5
    assert fast_report.pass_stats["probe_fragments"].accepted >= 1
    assert fast_report.pass_stats["bypass_nodes"].accepted >= 1

    # Complete mode finishes 6 -> 5 via P2 alias Reshape folding and proves pass_fixed_point.
    reduced, report = ReductionEngine(
        config=EngineConfig(
            scheduler="staged",
            goal="complete",
            combination_limit=16,
            max_candidate_check_calls=150,
        )
    ).run(model, LayoutNumericalCheck(), tmp_path / "complete")

    assert reduced.node_count == 5
    assert reduced.op_types == ("MatMul", "Transpose", "Reshape", "Transpose", "MatMul")
    assert set(reduced.input_names) == {"att_q", "proj_w"}
    q_dims = [
        d.dim_value
        for v in reduced.to_proto().graph.input
        if v.name == "att_q"
        for d in v.type.tensor_type.shape.dim
    ]
    assert q_dims == [8, 6, 4]
    assert reduced.validate("strict").valid
    assert report.stop_reason == "fixed_point"
    assert report.minimality["status"] == "pass_fixed_point"
    assert report.artifact_recheck["outcome"] == "interesting"
    assert report.pass_stats["probe_fragments"].accepted >= 1
    assert report.pass_stats["bypass_nodes"].accepted >= 1


def test_single_input_linear_chain_emits_zero_freeze_or_alias_candidates():
    model = OnnxModel.from_proto(chain_model(30, 15))
    extract_cands = list(ExtractNodesPass().generate(model))
    assert not any(c.edits[0].freeze_boundary for c in extract_cands)
    bypass_cands = list(rewrite_candidates(model, "bypass"))
    assert not any(getattr(c.edits[0], "redeclare_shape", False) for c in bypass_cands)


def test_bypass_skips_non_data_shape_and_axes_parameter_inputs():
    proto = h.make_model(
        h.make_graph(
            [
                h.make_node("Reshape", ["x", "shape_t"], ["r"]),
                h.make_node("ReduceSum", ["r", "axes_t"], ["y"], keepdims=1),
            ],
            "param_inputs",
            [tensor_value("x", T.FLOAT, [2, 3])],
            [tensor_value("y", T.FLOAT, [6, 1])],
            [
                h.make_tensor("shape_t", T.INT64, [2], [6, 1]),
                h.make_tensor("axes_t", T.INT64, [1], [1]),
            ],
        ),
        opset_imports=[h.make_opsetid("", 18)],
    )
    model = OnnxModel.from_proto(proto)
    bypass_edits = [c.edits[0] for c in rewrite_candidates(model, "bypass")]
    assert all(e.input_index == 0 for e in bypass_edits)


def test_freeze_boundary_respects_reference_inputs_env_var(tmp_path, monkeypatch):
    proto = _attention_layout_model()
    ref_path = tmp_path / "ref_inputs.npz"
    ref_arrays = {
        v.name: np.full([d.dim_value for d in v.type.tensor_type.shape.dim], 0.25, dtype=np.float32)
        for v in proto.graph.input
    }
    np.savez(ref_path, **ref_arrays)
    monkeypatch.setenv("ONNX_REDUCE_FREEZE_INPUTS", str(ref_path))

    model = OnnxModel.from_proto(proto)
    frag = model.apply_candidate(
        Candidate((ExtractNodes((18, 19, 20, 21, 22, 23), freeze_boundary=True),))
    )
    expected_sg = ReferenceEvaluator(proto).run(["sg"], ref_arrays)[0]
    frozen_sg = numpy_helper.to_array(
        next(t for t in frag.to_proto().graph.initializer if t.name == "sg")
    )
    np.testing.assert_allclose(frozen_sg, expected_sg, rtol=1e-5, atol=1e-6)


def test_rotation_throttles_high_inconclusive_pass_and_small_graph_scales_limits():
    from onnx_reduce.search.staged import StagedScheduler
    from onnx_reduce.search.types import CandidateFeedback

    class InconclusivePass:
        name = "noisy"

        def generate(self, model):
            for _ in range(32):
                yield Candidate(())

    class ProductivePass:
        name = "good"

        def generate(self, model):
            for _ in range(32):
                yield Candidate(())

    small = OnnxModel.from_proto(chain_model(6, 3))
    scheduler = StagedScheduler([InconclusivePass(), ProductivePass()], small)
    assert scheduler._stage_limit(small, "fine") == 12
    assert scheduler._stage_limit(small, "deep") == 24
    # Explicit override is still honored verbatim.
    scheduler.no_progress_limit = 5
    assert scheduler._stage_limit(small, "fine") == 5
    scheduler.no_progress_limit = StagedScheduler.no_progress_limit

    for _ in range(8):
        attempt = scheduler.next_attempt(small)
        assert attempt.reduction_pass.name == "noisy"
        scheduler.observe(attempt, CandidateFeedback("inconclusive", small.cost()))
    # After 8 inconclusive checks with 0 accepts, noisy pass is throttled from 8 -> 2.
    assert scheduler._rotation.quantum(0, scheduler.pass_quantum) == 2
