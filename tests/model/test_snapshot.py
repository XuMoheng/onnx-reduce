"""Owned protobuf snapshot invariants, queries, caching and validation."""

import onnx
import pytest
from onnx import helper

from onnx_reduce.edits import (
    BypassNode,
    Candidate,
    CleanupGraph,
    DeleteNodes,
    DeleteSubgraphNodes,
    DropInputs,
    DropOutputs,
)
from onnx_reduce.model import OnnxModel
from onnx_reduce.performance import collect_performance
from onnx_reduce.preparation import preparation_caches
from onnx_reduce.storage import checkpoint_artifact
from onnx_reduce.types import EditApplicationError
from tests.helpers import (
    chain_model,
    control_flow_model,
    custom_domain_model,
    external_data_model,
    qdq_model,
    tensor_value,
)


def typed_chain():
    p = chain_model(7, 3)
    p.graph.value_info.extend(tensor_value(f"v{i}") for i in range(6))
    return p


def metadata_chain():
    p = typed_chain()
    p.graph.value_info[0].metadata_props.add(key="boundary_tag", value="kept?")
    p.graph.node[2].metadata_props.add(key="onnx_reduce.module", value='["a", "b"]')
    return p


@pytest.mark.parametrize(
    "fixture",
    [typed_chain, chain_model, metadata_chain, qdq_model, custom_domain_model, control_flow_model],
)
@pytest.mark.parametrize("indices", [(), (0,), (1,), (2, 0), (0, 0, 1), (0, 1, 2, 3, 4, 5, 6)])
def test_proto_edits_preserve_parent_lineage_and_followup_validity(fixture, indices):
    p = fixture()
    indices = tuple(i for i in indices if i < len(p.graph.node))
    with preparation_caches():
        base = OnnxModel.from_proto(p)
        before = base.canonical_hash()
        model = base.apply_candidate(Candidate((DeleteNodes(indices),)))
        assert len(model.node_ids) == model.node_count == len(p.graph.node) - len(set(indices))
        assert dict(model.id_to_index) == {nid: i for i, nid in enumerate(model.node_ids)}
        assert model.validate("strict").valid
        assert model.region_graph().node_ids == model.node_ids
        if model.node_count:
            follow = model.apply_candidate(Candidate((DeleteNodes((0,)),)))
            assert follow.validate("strict").valid
            assert follow.node_count == model.node_count - 1
        assert before == base.canonical_hash()


def test_public_proto_is_independent_and_copy_preserves_lineage():
    with preparation_caches():
        parent = OnnxModel.from_proto(typed_chain())
        model = parent.apply_candidate(Candidate((DeleteNodes((2,)),)))
        model.cost(), model.region_graph(), model.tensor_index(), model.dead_node_indices()
        model.unused_input_names(), model.unused_initializer_names(), model.validate()
        p = model.to_proto()
        p.graph.ClearField("node")
        assert model.node_count == 6
        assert model.copy().node_ids == model.node_ids


@pytest.mark.parametrize("kind", ["metadata", "optional", "unordered", "sequence", "subgraph"])
def test_special_graph_forms_are_handled_directly(kind):
    p = metadata_chain() if kind == "metadata" else typed_chain()
    if kind == "optional":
        p.graph.node[0].input.append("")
    elif kind == "unordered":
        nodes = list(p.graph.node)
        del p.graph.node[:]
        p.graph.node.extend(reversed(nodes))
    elif kind == "sequence":
        p.graph.input[0].type.CopyFrom(
            helper.make_sequence_type_proto(
                helper.make_tensor_type_proto(onnx.TensorProto.FLOAT, [1])
            )
        )
    elif kind == "subgraph":
        p = control_flow_model()
    with preparation_caches():
        result = OnnxModel.from_proto(p).apply_candidate(Candidate((DeleteNodes((0,)),)))
    assert result.node_count == len(p.graph.node) - 1
    if kind == "unordered":
        # Toposort restores valid topological ordering after deletion.
        assert result.validate("strict").valid


def test_mixed_edits_use_current_state_and_do_not_change_parent():
    p = typed_chain()
    p.graph.input.append(tensor_value("unused"))
    p.graph.output.append(tensor_value("v1"))
    with preparation_caches():
        base = OnnxModel.from_proto(p)
        changed = base.apply_candidate(
            Candidate(
                (
                    DropOutputs(("v1",)),
                    DeleteNodes((0,)),
                    DropInputs(("unused",)),
                    DeleteNodes((0,)),
                )
            )
        )
        assert changed.validate("strict").valid
        assert changed.node_ids == (2, 3, 4, 5, 6)
        assert "unused" not in changed.input_names
        assert base.node_count == 7


def test_external_weights_and_symbolic_shape_roundtrip(tmp_path):
    source = tmp_path / "external.onnx"
    onnx.save_model(
        external_data_model(),
        source,
        save_as_external_data=True,
        location="weights.bin",
        size_threshold=0,
    )
    for p in (OnnxModel.load(source).to_proto(), typed_chain()):
        if len(p.graph.node) == 7:
            for info in (*p.graph.input, *p.graph.output, *p.graph.value_info):
                info.type.tensor_type.shape.dim[0].dim_param = "batch"
        with preparation_caches():
            model = OnnxModel.from_proto(p).apply_candidate(Candidate((DeleteNodes((0,)),)))
            assert model.validate("strict").valid
            assert model.region_graph().node_ids == model.node_ids


def test_inference_failure_keeps_partial_type_and_rejects_strict(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("inference unavailable")

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", fail)
    with preparation_caches():
        model = OnnxModel.from_proto(chain_model()).apply_candidate(Candidate((DeleteNodes((0,)),)))
        assert not model.validate("strict").valid
        assert model.validate("permissive").valid


def test_multi_output_boundaries_and_initializer_input_aliases():
    branching = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Relu", ["x"], ["r"]),
                helper.make_node("Identity", ["r"], ["a"]),
                helper.make_node("Identity", ["r"], ["b"]),
                helper.make_node("Add", ["a", "b"], ["y"]),
            ],
            "branches",
            [tensor_value("x")],
            [tensor_value("y"), tensor_value("b")],
            value_info=[tensor_value("r"), tensor_value("a")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    alias = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Add", ["x", "w"], ["a"]),
                helper.make_node("Relu", ["a"], ["y"]),
            ],
            "alias",
            [tensor_value("x"), tensor_value("w")],
            [tensor_value("y")],
            initializer=[helper.make_tensor("w", onnx.TensorProto.FLOAT, [1], [1.0])],
            value_info=[tensor_value("a")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    for p, indices in ((branching, (2, 0)), (alias, (0,))):
        with preparation_caches():
            model = OnnxModel.from_proto(p).apply_candidate(Candidate((DeleteNodes(indices),)))
            assert model.validate("strict").valid
            assert model.region_graph().node_ids == model.node_ids


@pytest.mark.parametrize("indices", [(-1,), (999,)])
def test_out_of_range_and_stale_base_raise_edit_application_error(indices):
    with preparation_caches():
        model = OnnxModel.from_proto(typed_chain())
        with pytest.raises(EditApplicationError, match=f"node index {indices[0]} is out of range"):
            model.apply_candidate(Candidate((DeleteNodes(indices),)))
        with pytest.raises(EditApplicationError, match="base digest"):
            model.apply_candidate(Candidate((DeleteNodes((0,)),), base_digest="stale"))


@pytest.mark.parametrize("enabled", [True, False])
def test_validation_cache_and_independent_readback(tmp_path, enabled):
    with preparation_caches(enabled), collect_performance(True) as stats:
        model = OnnxModel.from_proto(typed_chain())
        assert model.validate().valid
        assert model.validate().valid
        assert stats.counters["checker_calls"] == (1 if enabled else 2)
        artifact = model.materialize(tmp_path / "model.onnx")
        assert model.validate_artifact(artifact, "strict").valid
        assert stats.counters["checker_calls"] == (2 if enabled else 3)
        artifact.model_path.write_bytes(b"corrupt")
        assert not model.validate_artifact(artifact, "strict").valid


def test_checkpoint_reuse_verifies_private_file_and_repairs_damage(tmp_path):
    model = OnnxModel.from_proto(typed_chain())
    known = {}
    destination = tmp_path / "checkpoint.onnx"
    with collect_performance(True) as stats:
        first = checkpoint_artifact(model, destination, known)
        inode = destination.stat().st_ino
        assert checkpoint_artifact(model, destination, known) == first
        assert destination.stat().st_ino == inode
        assert stats.counters["checkpoint_reuses"] == 1
        destination.write_bytes(b"corrupt")
        checkpoint_artifact(model, destination, known)
        assert destination.read_bytes() == model._payload
        destination.unlink()
        checkpoint_artifact(model, destination, known)
        assert destination.read_bytes() == model._payload
        assert stats.counters["checkpoint_reuse_fallbacks"] == 2


def test_cost_is_cached_and_invalidated_on_intermediate_edits(monkeypatch):
    from onnx_reduce.model import validation
    from onnx_reduce.model.snapshot import invalidate_derived

    calls = 0
    original_cost = validation.cost

    def counted_cost(model):
        nonlocal calls
        calls += 1
        return original_cost(model)

    monkeypatch.setattr(validation, "cost", counted_cost)
    model = OnnxModel.from_proto(typed_chain())
    first = model.cost()
    assert model.cost() == first
    assert calls == 1
    invalidate_derived(model)
    assert model.cost() == first
    assert calls == 2


def test_snapshot_backed_model_handles_subgraph_custom_domains_and_captures():
    branch = helper.make_graph(
        [
            helper.make_node("CustomOp", ["outer", "w"], ["tmp"], domain="acme.custom"),
            helper.make_node("Identity", ["tmp"], ["out"]),
        ],
        "branch",
        [],
        [tensor_value("out")],
    )
    proto = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Neg", ["x"], ["outer"]),
                helper.make_node("If", ["cond"], ["y"], then_branch=branch, else_branch=branch),
            ],
            "nested_custom",
            [tensor_value("x"), tensor_value("cond", onnx.TensorProto.BOOL, ())],
            [tensor_value("y")],
            initializer=[helper.make_tensor("w", onnx.TensorProto.FLOAT, [1], [1.0])],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("acme.custom", 1)],
    )
    model = OnnxModel.from_proto(proto)
    rewritten = model.apply_candidate(Candidate((BypassNode(0, 0), CleanupGraph())))
    assert rewritten.custom_domains() == ("acme.custom",)
    assert rewritten.unused_input_names() == ()
    assert rewritten.unused_initializer_names() == ()
    assert rewritten.dead_node_indices() == ()
    assert rewritten.tensor_index()["x"].consumers == (0,)
    assert rewritten.tensor_index()["w"].consumers == (0,)
    pruned = rewritten.apply_candidate(
        Candidate((DeleteSubgraphNodes(((0, "then_branch", -1),), (1,)),))
    )
    assert pruned.custom_domains() == ("acme.custom",)


def test_custom_domains_and_disabled_validation_cache_avoid_hashing():
    model = OnnxModel.from_proto(typed_chain())
    with preparation_caches(True, "permissive"):
        assert model.custom_domains() == ()
        assert model.validate("permissive").valid
        assert "_payload" not in model.__dict__
        assert "_digest" not in model.__dict__
    model2 = OnnxModel.from_proto(typed_chain())
    with preparation_caches(True, "strict", validation_cache_enabled=False):
        assert model2.validate("strict").valid
        assert "_digest" not in model2.__dict__
