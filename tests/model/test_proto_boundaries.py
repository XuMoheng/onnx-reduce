"""Strict validation and edits of less common ONNX protobuf fields and types."""

import numpy as np
import onnx
import pytest
from onnx import TensorProto as T
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

from onnx_reduce.edits import Candidate, DeleteNodes, DeleteSubgraphNodes, ExtractNodes
from onnx_reduce.model import OnnxModel
from tests.helpers import chain_model, tensor_value


def model(nodes, inputs, outputs, *, weights=(), opset=17):
    return h.make_model(
        h.make_graph(nodes, "protobuf", inputs, outputs, initializer=weights),
        opset_imports=[h.make_opsetid("", opset)],
    )


@pytest.mark.parametrize("opset", [11, 13, 17])
def test_extract_clip_preserves_empty_optional_input(opset):
    bound = h.make_tensor("upper", T.FLOAT, [], [6])
    proto = model(
        [h.make_node("Identity", ["x"], ["mid"]), h.make_node("Clip", ["mid", "", "upper"], ["y"])],
        [tensor_value("x")],
        [tensor_value("y")],
        weights=[bound],
        opset=opset,
    )
    source = OnnxModel(proto)
    reduced = source.apply_candidate(Candidate((ExtractNodes((1,)),)))
    graph = reduced.candidate_snapshot().graph
    assert reduced.validate("strict").valid
    assert reduced.node_ids == (1,)
    assert list(graph.node[0].input) == ["mid", "", "upper"]
    assert list(graph.initializer) == [bound]
    assert reduced.cost().tensor_elements == 2
    assert reduced.to_proto().opset_import[0].version == opset


def test_preserved_interface_restores_overridable_initializer_default():
    proto = chain_model(5, 2)
    default = h.make_tensor("x", T.FLOAT, [1], [3])
    proto.graph.initializer.append(default)
    source = OnnxModel(proto)
    reduced = source.apply_candidate(Candidate((ExtractNodes((2,), preserve_interface=True),)))
    assert reduced.validate("strict").valid
    assert reduced.input_names == ("x",)
    assert reduced.output_names == ("y",)
    assert list(reduced.candidate_snapshot().graph.initializer) == [default]
    assert reduced.cost().tensor_elements == 1


@pytest.mark.parametrize("name", ["", "same"])
def test_real_topological_reorder_preserves_ids_for_nonunique_names(name):
    proto = chain_model(4, 2)
    nodes = [proto.graph.node[i] for i in (2, 0, 1, 3)]
    for node in nodes:
        node.name = name
    del proto.graph.node[:]
    proto.graph.node.extend(nodes)
    proto.graph.node.append(h.make_node("Identity", ["x"], ["dead"], name=name))
    source = OnnxModel(proto)
    reduced = source.apply_candidate(Candidate((DeleteNodes((4,)),)))
    assert reduced.validate("strict").valid
    assert reduced.node_ids == (1, 2, 0, 3)
    assert reduced.op_types == ("Identity", "Identity", "Relu", "Identity")
    assert [n.output[0] for n in reduced.candidate_snapshot().graph.node] == ["v0", "v1", "v2", "y"]


def test_extract_retains_used_sparse_initializer():
    proto = model(
        [
            h.make_node("ReadSparse", ["w"], ["y"], domain="example.sparse"),
            h.make_node("Identity", ["y"], ["dead"]),
        ],
        [],
        [tensor_value("y", shape=(4,))],
    )
    sparse = h.make_sparse_tensor(
        h.make_tensor("w", T.FLOAT, [1], [2]),
        h.make_tensor("idx", T.INT64, [1], [3]),
        [4],
    )
    proto.opset_import.append(h.make_opsetid("example.sparse", 1))
    proto.graph.sparse_initializer.append(sparse)
    source = OnnxModel(proto)
    assert source.validate("strict").valid
    reduced = source.apply_candidate(Candidate((ExtractNodes((0,)),)))
    assert reduced.validate("strict").valid
    assert reduced.node_count == 1
    assert reduced.input_names == ()
    assert list(reduced.candidate_snapshot().graph.sparse_initializer) == [sparse]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="BUG: ONNX checker accepts sparse output w, reducer's producer scan omits sparse initializers",
)
def test_sparse_initializer_can_be_the_graph_output():
    proto = model([], [], [h.make_sparse_tensor_value_info("w", T.FLOAT, [4])])
    proto.graph.sparse_initializer.append(
        h.make_sparse_tensor(
            h.make_tensor("w", T.FLOAT, [1], [2]),
            h.make_tensor("idx", T.INT64, [1], [3]),
            [4],
        )
    )
    onnx.checker.check_model(proto, full_check=True)
    validation = OnnxModel(proto).validate("strict")
    assert validation.valid, validation.reason


@pytest.mark.parametrize("keep_scale", [True, False])
def test_extract_keeps_quantization_annotation_only_with_its_parameters(keep_scale):
    scale = h.make_tensor("scale", T.FLOAT, [1], [0.25])
    proto = model(
        [h.make_node("Mul", ["x", "scale"], ["a"]), h.make_node("Relu", ["a"], ["y"])],
        [tensor_value("x")],
        [tensor_value("y")],
        weights=[scale],
    )
    entry = proto.graph.quantization_annotation.add(tensor_name="y")
    entry.quant_parameter_tensor_names.add(key="SCALE_TENSOR", value="scale")
    original = entry.SerializeToString()
    selection = (0, 1) if keep_scale else (1,)
    reduced = OnnxModel(proto).apply_candidate(Candidate((ExtractNodes(selection),)))
    assert reduced.validate("strict").valid
    graph = reduced.candidate_snapshot().graph
    assert reduced.node_count == len(selection)
    assert [a.SerializeToString() for a in graph.quantization_annotation] == (
        [original] if keep_scale else []
    )
    assert len(graph.initializer) == int(keep_scale)


def test_extract_sequence_typed_boundary():
    sequence = h.make_tensor_sequence_value_info("seq", T.FLOAT, [1])
    proto = model(
        [
            h.make_node("SequenceConstruct", ["x"], ["seq"]),
            h.make_node("SequenceLength", ["seq"], ["y"]),
        ],
        [tensor_value("x")],
        [tensor_value("y", T.INT64, ())],
    )
    proto.graph.value_info.append(sequence)
    reduced = OnnxModel(proto).apply_candidate(Candidate((ExtractNodes((1,)),)))
    assert reduced.validate("strict").valid
    assert reduced.op_types == ("SequenceLength",)
    assert list(reduced.candidate_snapshot().graph.input) == [sequence]
    assert reduced.cost().tensor_elements == 0


def test_extract_preserves_nested_sequence_of_maps_type():
    mapping = h.make_map_type_proto(T.STRING, h.make_tensor_type_proto(T.FLOAT, []))
    output = h.make_value_info("y", h.make_sequence_type_proto(mapping))
    proto = model(
        [
            h.make_node("Identity", ["x"], ["mid"]),
            h.make_node(
                "ZipMap", ["mid"], ["y"], domain="ai.onnx.ml", classlabels_strings=["a", "b"]
            ),
        ],
        [tensor_value("x", shape=(1, 2))],
        [output],
    )
    proto.opset_import.append(h.make_opsetid("ai.onnx.ml", 1))
    reduced = OnnxModel(proto).apply_candidate(Candidate((ExtractNodes((1,)),)))
    assert reduced.validate("strict").valid
    assert reduced.op_types == ("ZipMap",)
    assert list(reduced.candidate_snapshot().graph.output) == [output]


def test_extraction_preserves_local_function_definition_and_domains():
    proto = model(
        [
            h.make_node("Neg", ["x"], ["mid"]),
            h.make_node("MyRelu", ["mid"], ["y"], domain="example.functions"),
        ],
        [tensor_value("x")],
        [tensor_value("y")],
    )
    proto.opset_import.append(h.make_opsetid("example.functions", 1))
    function = h.make_function(
        "example.functions",
        "MyRelu",
        ["A"],
        ["B"],
        [h.make_node("Relu", ["A"], ["B"])],
        [h.make_opsetid("", 17)],
    )
    proto.functions.append(function)
    reduced = OnnxModel(proto).apply_candidate(Candidate((ExtractNodes((1,)),)))
    exported = reduced.to_proto()
    onnx.checker.check_model(exported, full_check=True)
    validation = reduced.validate("strict")
    assert validation.valid and validation.validation_mode == "structural"
    computed = ReferenceEvaluator(exported).run(None, {"mid": np.array([-3], dtype=np.float32)})
    np.testing.assert_array_equal(computed[0], [0])
    assert reduced.custom_domains() == ("example.functions",)
    assert list(exported.functions) == [function]
    assert reduced.cost().node_count == 1


def recurrent_branch(op):
    nodes = [
        h.make_node("Add", ["state", "bias"], ["new_state"]),
        h.make_node("Identity", ["initial"], ["dead"]),
    ]
    inputs = [tensor_value("state")]
    outputs = [tensor_value("new_state")]
    if op == "Loop":
        inputs = [tensor_value("step", T.INT64, ()), tensor_value("cond", T.BOOL, ()), *inputs]
        outputs = [tensor_value("cond", T.BOOL, ()), *outputs]
        recurrent = ["trip_count", "flag", "initial"]
        options = {}
    else:
        inputs.append(tensor_value("scan_item"))
        recurrent = ["initial", "items"]
        options = {"num_scan_inputs": 1}
    body = h.make_graph(nodes, "body", inputs, outputs)
    node = h.make_node(op, recurrent, ["result"], body=body, **options)
    return h.make_graph([node], "branch", [], [tensor_value("result")])


@pytest.mark.parametrize("op", ["Loop", "Scan"])
def test_nested_control_flow_keeps_capture_and_positional_body_inputs(op):
    then = recurrent_branch(op)
    otherwise = h.make_graph(
        [h.make_node("Identity", ["initial"], ["plain"])],
        "else",
        [],
        [tensor_value("plain")],
    )
    proto = model(
        [h.make_node("If", ["flag"], ["y"], then_branch=then, else_branch=otherwise)],
        [
            tensor_value("flag", T.BOOL, ()),
            tensor_value("initial"),
            tensor_value("bias"),
            tensor_value("items", shape=(2, 1)),
        ],
        [tensor_value("y")],
        weights=[h.make_tensor("trip_count", T.INT64, [], [2])],
    )
    source = OnnxModel(proto)
    assert source.validate("strict").valid
    address = ((0, "then_branch", -1), (0, "body", -1))
    reduced = source.apply_candidate(Candidate((DeleteSubgraphNodes(address, (1,)),)))
    assert reduced.validate("strict").valid
    assert reduced.cost().node_count == 4
    assert "bias" not in reduced.unused_input_names()
    then_node = next(
        a.g.node[0]
        for a in reduced.candidate_snapshot().graph.node[0].attribute
        if a.name == "then_branch"
    )
    graph = next(a.g for a in then_node.attribute if a.name == "body")
    assert [v.name for v in graph.input] == (
        ["step", "cond", "state"] if op == "Loop" else ["state", "scan_item"]
    )
    assert list(graph.node[0].input) == ["state", "bias"]
