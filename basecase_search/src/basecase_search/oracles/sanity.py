"""Sanity gate verifying SearchCase validity before benchmark/hunt inclusion."""

from __future__ import annotations

import re

import onnx
from onnx import TensorProto, helper

from basecase_search.contracts import SearchCase
from basecase_search.oracles.pipeline import CompilerEmulatorOracle
from basecase_search.oracles.spec import load_oracle_spec
from basecase_search.utils.onnx_tools import count_nodes


def _build_dummy_identity_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("dummy_x", TensorProto.FLOAT, [1, 4, 4, 4])
    y = helper.make_tensor_value_info("dummy_y", TensorProto.FLOAT, [1, 4, 4, 4])
    node = helper.make_node("Identity", ["dummy_x"], ["dummy_y"], name="dummy_identity")
    graph = helper.make_graph([node], "dummy_identity_graph", [x], [y])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def _matches_signature_regex(regex: str, target_signature: str, stdout: str, stderr: str) -> bool:
    match = re.search(regex, stdout + "\n" + stderr)
    if match is None:
        return False
    if match.groups():
        return match.group(1) == target_signature
    return target_signature in match.group(0)


def verify_search_case(case: SearchCase) -> tuple[bool, str]:
    """Verify (a) input reproduces target, (b) ground_truth <=5 nodes & reproduces, (c) dummy passes."""
    if not case.oracle_spec_path.is_file():
        return False, f"oracle_spec_path missing: {case.oracle_spec_path}"
    if not case.input_model_path.is_file():
        return False, f"input_model_path missing: {case.input_model_path}"
    if not case.ground_truth_model_path.is_file():
        return False, f"ground_truth_model_path missing: {case.ground_truth_model_path}"

    try:
        spec = load_oracle_spec(case.oracle_spec_path)
    except Exception as exc:
        return False, f"failed to load oracle spec: {exc}"

    oracle = CompilerEmulatorOracle(spec)

    # (a) Input model must trigger target signature with exit_code == 1
    res_in = oracle.evaluate_path(case.input_model_path)
    if res_in.exit_code != 1 or res_in.signature != spec.target_signature:
        return (
            False,
            f"input model did not reproduce target {spec.target_signature!r}: "
            f"exit={res_in.exit_code}, sig={res_in.signature!r}",
        )
    if not _matches_signature_regex(
        spec.signature_regex, spec.target_signature, res_in.stdout, res_in.stderr
    ):
        return False, "input model output did not match signature_regex"

    # (b) Ground-truth model must pass onnx.checker, have 1 <= total_nodes <= 5, and trigger target
    try:
        gt_model = onnx.load(str(case.ground_truth_model_path))
        onnx.checker.check_model(gt_model)
    except Exception as exc:
        return False, f"ground_truth model failed onnx.checker: {exc}"

    gt_total_nodes, _ = count_nodes(gt_model)
    if not (1 <= gt_total_nodes <= 5):
        return False, f"ground_truth total_nodes={gt_total_nodes} not in [1, 5]"

    res_gt = oracle.evaluate_proto(gt_model)
    if res_gt.exit_code != 1 or res_gt.signature != spec.target_signature:
        return (
            False,
            f"ground_truth did not reproduce target {spec.target_signature!r}: "
            f"exit={res_gt.exit_code}, sig={res_gt.signature!r}",
        )

    # (c) 1-node Identity dummy model must return exit_code == 0
    dummy = _build_dummy_identity_model()
    res_dummy = oracle.evaluate_proto(dummy)
    if res_dummy.exit_code != 0 or res_dummy.signature is not None:
        return (
            False,
            f"dummy Identity model unexpectedly failed: "
            f"exit={res_dummy.exit_code}, sig={res_dummy.signature!r}",
        )

    return True, "ok"
