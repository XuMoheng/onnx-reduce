"""Distributed trigger chains need noncontiguous coarse bypass candidates."""

import pytest

from benchmarks.operator_families import ConnectedSigmoids, distributed_model
from onnx_reduce.edits import BypassNode
from onnx_reduce.engine import EngineConfig, ReductionEngine
from onnx_reduce.model import OnnxModel
from onnx_reduce.passes.candidates import bypass_batch_candidates


@pytest.mark.parametrize("scheduler", ["legacy", "staged"])
@pytest.mark.parametrize("prefix,filler", [("", "Tanh"), ("renamed/", "Softplus")])
def test_distributed_triggers_reduce_with_sixty_checks(tmp_path, scheduler, prefix, filler):
    source = OnnxModel.from_proto(distributed_model(prefix=prefix, filler=filler))
    result, report = ReductionEngine(
        config=EngineConfig(scheduler=scheduler, max_candidate_check_calls=60)
    ).run(source, ConnectedSigmoids(), tmp_path)
    assert result.node_count == 5
    assert result.op_types == ("Sigmoid",) * 5
    assert report.failure_check_calls <= 62  # Baseline and independent artifact recheck.
    assert report.artifact_recheck["outcome"] == "interesting"
    assert report.artifact_recheck["read_back_validated"]
    assert not report.artifact_recheck["cache_hit"]


def test_family_batch_follows_initial_bisection():
    proto = distributed_model()
    candidates = list(bypass_batch_candidates(proto))
    batches = [tuple(e.index for e in c.edits if isinstance(e, BypassNode)) for c in candidates]
    assert tuple(map(len, batches[:4])) == (66, 33, 33, 61)
    assert set(batches[3]) == {i for i, n in enumerate(proto.graph.node) if n.op_type == "Tanh"}
    model = OnnxModel.from_proto(proto).apply_candidate(candidates[3])
    assert model.validate("strict").valid
    assert model.op_types == ("Sigmoid",) * 5


def test_homogeneous_graph_has_no_family_variants():
    proto = distributed_model(filler="Sigmoid")
    candidates = list(bypass_batch_candidates(proto))
    # Full batch, halves and dyadic chunks (min size 8 for 66 sites), plus
    # the existing stride-3 and stride-2 variants; no proper family subset.
    assert len(candidates) == 20


def test_family_variants_are_bounded_and_do_not_expand_nested_graphs():
    proto = distributed_model(size=64)
    families = ("Tanh", "Relu", "Sigmoid", "Softplus")
    for index, node in enumerate(proto.graph.node):
        node.op_type = families[index % len(families)]

    def batches(path):
        return {
            tuple(e.index for e in c.edits if isinstance(e, BypassNode))
            for c in bypass_batch_candidates(proto, graph_path=path)
        }

    top_level = batches(())
    nested = batches(((0, "then_branch", 0),))
    additions = top_level - nested
    assert len(additions) == 4
    assert all(len(indices) == 16 for indices in additions)
    assert nested <= top_level
