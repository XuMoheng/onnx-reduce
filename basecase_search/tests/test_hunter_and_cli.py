"""Unit and integration tests for hunter (ablation, distiller, evolutionary) and CLI."""

from __future__ import annotations

import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from basecase_search.cli import main as cli_main
from basecase_search.contracts import EvaluationMetrics, OracleSpec, SearchCase
from basecase_search.corpus.defects import build_defect_core
from basecase_search.corpus.grafting import graft_case
from basecase_search.eval.grader import grade_reduction
from basecase_search.hunter.ablation import (
    CAUSE_COARSE_CHOP_LINEAR,
    CAUSE_CONST_FOLD_SWALLOW,
    CAUSE_DYNAMIC_SHAPE_WEB_LOCK,
    CAUSE_FRONTEND_IO_MASKING,
    CAUSE_FUSION_BOUNDARY_ESCAPE,
    CAUSE_MISSING_VALUE_INFO,
    CAUSE_MULTI_BRANCH_SUBGRAPH,
    run_causal_ablation,
    run_sut_on_case,
)
from basecase_search.hunter.distiller import distill_case_shell, export_vault_bundle
from basecase_search.hunter.evolutionary import run_evolutionary_hunt
from basecase_search.oracles.spec import save_oracle_spec
from basecase_search.utils.onnx_tools import count_nodes, count_value_info
from onnx import TensorProto, helper, numpy_helper


def _call_proxy_single(test_command: str, model_path: Path, persistent_worker: bool) -> int:
    """Invoke the proxy command once on ``model_path`` to record the call in SQLite."""
    argv = shlex.split(test_command)
    if persistent_worker:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"model": str(model_path.resolve())}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        proc.stdin.close()
        proc.wait(timeout=10)
        if not line:
            return 125
        payload = json.loads(line)
        return int(payload.get("returncode", 125))
    completed = subprocess.run(
        [*argv, str(model_path.resolve())],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    return int(completed.returncode)


class _ScriptedCandidateSUT:
    """Deterministic mock SUT that tests a custom candidate generator against the real proxy."""

    def __init__(self, name: str, candidate_builder) -> None:
        self.name = name
        self._builder = candidate_builder

    def reduce(
        self,
        input_model: Path,
        test_command: str,
        signature_regex: str,
        output_model: Path,
        work_dir: Path,
        persistent_worker: bool,
        max_calls: int,
        time_budget_seconds: float,
    ) -> int:
        del signature_regex, max_calls, time_budget_seconds
        work_dir.mkdir(parents=True, exist_ok=True)
        output_model.parent.mkdir(parents=True, exist_ok=True)

        # Call 1: baseline check on input_model.
        _call_proxy_single(test_command, input_model, persistent_worker)

        cand_proto = self._builder(onnx.load(str(input_model)))
        if cand_proto is not None:
            cand_path = work_dir / "cand.onnx"
            onnx.save(cand_proto, str(cand_path))
            rc = _call_proxy_single(test_command, cand_path, persistent_worker)
            if rc not in (0, 125):
                shutil.copy2(cand_path, output_model)
                return 0

        shutil.copy2(input_model, output_model)
        return 0


def _make_d1_padded_case(
    tmp_dir: Path, *, strip_vi: bool = False
) -> tuple[SearchCase, onnx.ModelProto]:
    """Build a small 14-node D1 case (ground truth = 1 node) for fast ablation tests."""
    gt_proto, spec = build_defect_core("D1_CONV_ODD_TILE", seed=0)
    # Build a 14-node chain: 12 Relus -> D1 Conv -> 1 Relu.
    d1_node = copy.deepcopy(gt_proto.graph.node[0])
    inits = [copy.deepcopy(i) for i in gt_proto.graph.initializer]

    nodes: list[onnx.NodeProto] = []
    cur = "x_in"
    for i in range(12):
        nxt = f"pre_{i}"
        nodes.append(helper.make_node("Relu", [cur], [nxt], name=f"pre_relu_{i}"))
        cur = nxt
    d1_node.input[0] = cur
    d1_node.output[0] = "d1_mid"
    nodes.append(d1_node)
    nodes.append(helper.make_node("Relu", ["d1_mid"], ["y_out"], name="post_relu"))

    graph = helper.make_graph(
        nodes,
        "d1_chain",
        [helper.make_tensor_value_info("x_in", TensorProto.FLOAT, [1, 18, 15, 15])],
        [helper.make_tensor_value_info("y_out", TensorProto.FLOAT, [1, 18, 8, 8])],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    if not strip_vi:
        model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=False)

    case_dir = tmp_dir / "case_d1"
    case_dir.mkdir(parents=True, exist_ok=True)
    in_path = case_dir / "input.onnx"
    gt_path = case_dir / "ground_truth.onnx"
    spec_path = case_dir / "oracle_spec.json"
    onnx.save(model, str(in_path))
    onnx.save(gt_proto, str(gt_path))
    save_oracle_spec(spec, spec_path)

    case = SearchCase(
        case_id="test_d1_chain",
        host_kind="T1_HOMO_STAGE_STACK",
        defect_id="D1_CONV_ODD_TILE",
        seed=0,
        input_model_path=in_path,
        ground_truth_model_path=gt_path,
        initial_nodes=count_nodes(model)[0],
        ground_truth_nodes=count_nodes(gt_proto)[0],
        oracle_spec_path=spec_path,
        applied_obfuscations=("strip_vi",) if strip_vi else (),
    )
    return case, gt_proto


def test_ablation_probe_a_missing_value_info(tmp_path: Path) -> None:
    case, gt_proto = _make_d1_padded_case(tmp_path, strip_vi=True)
    assert count_value_info(onnx.load(str(case.input_model_path))) == 0

    # SUT succeeds only when input model has restored value_info.
    sut = _ScriptedCandidateSUT(
        "vi_sensitive_sut",
        lambda proto: copy.deepcopy(gt_proto) if count_value_info(proto) > 0 else None,
    )
    base_metrics, base_reduced, _ = run_sut_on_case(
        case, sut, tmp_path / "base", max_calls=20, persistent_worker=True
    )
    assert base_metrics.grade == "P0"

    report = run_causal_ablation(
        case=case,
        baseline_metrics=base_metrics,
        sut=sut,
        work_dir=tmp_path / "ablate",
        max_calls=20,
        sut_reduced_path=base_reduced,
    )
    assert report["primary_cause"] == CAUSE_MISSING_VALUE_INFO
    assert report["diagnosis_mode"] == "causal_probe_confirmed"
    probes = report["probes"]
    assert isinstance(probes, dict)
    assert probes["probe_a_restore_vi"]["improved"] is True


def test_ablation_probe_b_frontend_io_masking(tmp_path: Path) -> None:
    case, gt_proto = _make_d1_padded_case(tmp_path, strip_vi=False)

    # Candidate adds a non-exempt int64 graph input: blocked by Stage 0 FrontendGate,
    # accepted when Probe B disables FrontendGate!
    def _build_int64_io_cand(_proto: onnx.ModelProto) -> onnx.ModelProto:
        cand = copy.deepcopy(gt_proto)
        cand.graph.input.append(helper.make_tensor_value_info("trap_i64", TensorProto.INT64, [1]))
        return cand

    sut = _ScriptedCandidateSUT("frontend_trap_sut", _build_int64_io_cand)
    base_metrics, base_reduced, _ = run_sut_on_case(
        case, sut, tmp_path / "base", max_calls=20, persistent_worker=True
    )
    assert base_metrics.grade == "P0"

    report = run_causal_ablation(
        case=case,
        baseline_metrics=base_metrics,
        sut=sut,
        work_dir=tmp_path / "ablate",
        max_calls=20,
        sut_reduced_path=base_reduced,
    )
    assert report["primary_cause"] == CAUSE_FRONTEND_IO_MASKING
    probes = report["probes"]
    assert isinstance(probes, dict)
    assert probes["probe_b_disable_frontend_gate"]["improved"] is True


def test_ablation_probe_c_const_fold_swallow(tmp_path: Path) -> None:
    case, gt_proto = _make_d1_padded_case(tmp_path, strip_vi=False)
    # Use a small enough input (<= 4096 elements) or raise max_const_fold_elements so
    # promoting input to a constant initializer gets swallowed by Stage 1 ConstFold.
    spec_data = json.loads(case.oracle_spec_path.read_text(encoding="utf-8"))
    spec_data["gate"]["max_const_fold_elements"] = 100000
    save_oracle_spec(OracleSpec.from_dict(spec_data), case.oracle_spec_path)

    def _build_const_promoted_cand(_proto: onnx.ModelProto) -> onnx.ModelProto:
        cand = copy.deepcopy(gt_proto)
        in_name = cand.graph.input[0].name
        const_arr = np.ones((1, 18, 15, 15), dtype=np.float32) * 0.1
        cand.graph.initializer.append(numpy_helper.from_array(const_arr, name=in_name))
        del cand.graph.input[:]
        # Keep one unused dummy float input so ONNX graph has a valid float interface.
        cand.graph.input.append(
            helper.make_tensor_value_info("dummy_unused", TensorProto.FLOAT, [1, 4])
        )
        return cand

    sut = _ScriptedCandidateSUT("const_promote_sut", _build_const_promoted_cand)
    base_metrics, base_reduced, _ = run_sut_on_case(
        case, sut, tmp_path / "base", max_calls=20, persistent_worker=True
    )
    assert base_metrics.grade == "P0"

    report = run_causal_ablation(
        case=case,
        baseline_metrics=base_metrics,
        sut=sut,
        work_dir=tmp_path / "ablate",
        max_calls=20,
        sut_reduced_path=base_reduced,
    )
    assert report["primary_cause"] == CAUSE_CONST_FOLD_SWALLOW
    probes = report["probes"]
    assert isinstance(probes, dict)
    assert probes["probe_c_disable_const_fold"]["improved"] is True


def test_ablation_probe_d_fusion_boundary_escape(tmp_path: Path) -> None:
    gt_proto, spec = build_defect_core("D2_FUSION_SINK_ESCAPE", seed=0)
    # Pad D2 (Conv->Add->Relu->Sink) with 10 leading Relus so initial_nodes = 14.
    d2_nodes = [copy.deepcopy(n) for n in gt_proto.graph.node]
    inits = [copy.deepcopy(i) for i in gt_proto.graph.initializer]
    in_vi = copy.deepcopy(gt_proto.graph.input[0])
    out_vi = copy.deepcopy(gt_proto.graph.output[0])

    nodes: list[onnx.NodeProto] = []
    cur = in_vi.name
    for i in range(10):
        nxt = f"pad_{i}"
        nodes.append(helper.make_node("Relu", [cur], [nxt], name=f"pad_relu_{i}"))
        cur = nxt
    d2_nodes[0].input[0] = cur
    nodes.extend(d2_nodes)

    graph = helper.make_graph(nodes, "d2_padded", [in_vi], [out_vi], initializer=inits)
    model = onnx.shape_inference.infer_shapes(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9),
        check_type=True,
        strict_mode=False,
    )

    case_dir = tmp_path / "case_d2"
    case_dir.mkdir(parents=True, exist_ok=True)
    in_path = case_dir / "input.onnx"
    gt_path = case_dir / "ground_truth.onnx"
    spec_path = case_dir / "oracle_spec.json"
    onnx.save(model, str(in_path))
    onnx.save(gt_proto, str(gt_path))
    save_oracle_spec(spec, spec_path)

    case = SearchCase(
        case_id="test_d2_padded",
        host_kind="T1_HOMO_STAGE_STACK",
        defect_id="D2_FUSION_SINK_ESCAPE",
        seed=0,
        input_model_path=in_path,
        ground_truth_model_path=gt_path,
        initial_nodes=count_nodes(model)[0],
        ground_truth_nodes=count_nodes(gt_proto)[0],
        oracle_spec_path=spec_path,
    )

    # Candidate strips the downstream sink (keeping only Conv->Add->Relu):
    # blocked by Stage 2 EscapeInhibition, passes when Probe D disables it!
    def _build_no_sink_d2(_proto: onnx.ModelProto) -> onnx.ModelProto:
        cand = copy.deepcopy(gt_proto)
        assert len(cand.graph.node) == 4
        relu_out = cand.graph.node[2].output[0]
        del cand.graph.node[3]
        cand.graph.output[0].name = relu_out
        return onnx.shape_inference.infer_shapes(cand, check_type=True, strict_mode=False)

    sut = _ScriptedCandidateSUT("no_sink_d2_sut", _build_no_sink_d2)
    base_metrics, base_reduced, _ = run_sut_on_case(
        case, sut, tmp_path / "base", max_calls=20, persistent_worker=True
    )
    assert base_metrics.grade == "P0"

    report = run_causal_ablation(
        case=case,
        baseline_metrics=base_metrics,
        sut=sut,
        work_dir=tmp_path / "ablate",
        max_calls=20,
        sut_reduced_path=base_reduced,
    )
    assert report["primary_cause"] == CAUSE_FUSION_BOUNDARY_ESCAPE
    probes = report["probes"]
    assert isinstance(probes, dict)
    assert probes["probe_d_disable_escape_inhibition"]["improved"] is True


def test_ablation_structural_fallbacks(tmp_path: Path) -> None:
    case, _ = _make_d1_padded_case(tmp_path, strip_vi=False)
    stuck_sut = _ScriptedCandidateSUT("always_stuck", lambda _p: None)

    # 1) High micro_step_ratio -> COARSE_CHOP_FAILURE_LINEAR_FALLBACK
    grade, sub = grade_reduction(
        initial_nodes=14,
        final_nodes=14,
        reproduced_target=True,
        calls_to_le5=None,
        cif_hit=float("inf"),
        cif_tail=0.0,
        micro_step_ratio=0.75,
        duplicate_candidate_ratio=0.0,
    )
    metrics_linear = EvaluationMetrics(
        initial_nodes=14,
        ground_truth_nodes=1,
        final_nodes=14,
        reproduced_target=True,
        baseline_steps_b=6,
        total_calls=30,
        calls_to_le5=None,
        calls_to_gt=None,
        cif_hit=float("inf"),
        cif_tail=0.0,
        aurc_4b=1.0,
        micro_step_ratio=0.75,
        signature_drift_ratio=0.0,
        duplicate_candidate_ratio=0.0,
        wall_seconds=0.1,
        oracle_seconds=0.05,
        grade=grade,
        sub_grade=sub,
    )
    rep1 = run_causal_ablation(
        case=case,
        baseline_metrics=metrics_linear,
        sut=stuck_sut,
        work_dir=tmp_path / "fb1",
        max_calls=10,
    )
    assert rep1["primary_cause"] == CAUSE_COARSE_CHOP_LINEAR
    assert rep1["diagnosis_mode"] == "structural_fallback"

    # 2) Low micro_step_ratio & non-shape ops -> MULTI_BRANCH_OR_SUBGRAPH_LOCK
    metrics_branch = EvaluationMetrics(**{**metrics_linear.to_dict(), "micro_step_ratio": 0.1})
    rep2 = run_causal_ablation(
        case=case,
        baseline_metrics=metrics_branch,
        sut=stuck_sut,
        work_dir=tmp_path / "fb2",
        max_calls=10,
    )
    assert rep2["primary_cause"] == CAUSE_MULTI_BRANCH_SUBGRAPH

    # 3) Shape-heavy reduced model -> DYNAMIC_SHAPE_WEB_LOCK
    shape_nodes = [
        helper.make_node("Shape", ["x"], ["s0"]),
        helper.make_node("Shape", ["x"], ["s1"]),
        helper.make_node("Concat", ["s0", "s1"], ["s2"], axis=0),
    ]
    shape_graph = helper.make_graph(
        shape_nodes,
        "shape_web",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("s2", TensorProto.INT64, [4])],
    )
    shape_path = tmp_path / "shape_reduced.onnx"
    onnx.save(
        helper.make_model(shape_graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9),
        str(shape_path),
    )
    rep3 = run_causal_ablation(
        case=case,
        baseline_metrics=metrics_branch,
        sut=stuck_sut,
        work_dir=tmp_path / "fb3",
        max_calls=10,
        sut_reduced_path=shape_path,
    )
    assert rep3["primary_cause"] == CAUSE_DYNAMIC_SHAPE_WEB_LOCK


def test_distiller_and_vault_bundle_export(tmp_path: Path) -> None:
    # Graft a 180-node T1 + D1 case and distill down using a SUT that stays P0 when V0 >= 110.
    case = graft_case(
        case_id="t1_d1_distill",
        host_kind="T1_HOMO_STAGE_STACK",
        defect_id="D1_CONV_ODD_TILE",
        out_dir=tmp_path / "init_case",
        scale_nodes=180,
        depth_ratio=0.55,
        obfuscations=(),
        seed=0,
    )
    gt_proto = onnx.load(str(case.ground_truth_model_path))

    sut = _ScriptedCandidateSUT(
        "threshold_sut",
        lambda proto: copy.deepcopy(gt_proto) if count_nodes(proto)[0] < 110 else None,
    )
    base_metrics, base_reduced, base_db = run_sut_on_case(
        case, sut, tmp_path / "base_run", max_calls=20
    )
    assert base_metrics.grade == "P0"

    distilled = distill_case_shell(
        case=case,
        baseline_metrics=base_metrics,
        baseline_reduced_path=base_reduced,
        baseline_db_path=base_db,
        sut=sut,
        work_dir=tmp_path / "distill",
        initial_scale_nodes=180,
        min_scale_nodes=60,
        max_calls=20,
        max_steps=4,
    )
    assert distilled.distilled_nodes < distilled.original_nodes
    assert distilled.metrics.grade == "P0"

    bundle_dir = export_vault_bundle(
        vault_dir=tmp_path / "vault",
        bundle_id="P0_D1_T1_001",
        case=distilled.case,
        sut_name=sut.name,
        metrics=distilled.metrics,
        reduced_model_path=distilled.reduced_model_path,
        db_path=distilled.db_path,
        distillation_summary=distilled.to_summary_dict(),
    )
    for fname in (
        "manifest.json",
        "input.onnx",
        "ground_truth.onnx",
        "oracle_spec.json",
        "sut_reduced.onnx",
        "trace.jsonl",
        "repro.sh",
    ):
        assert (bundle_dir / fname).is_file(), f"Missing {fname} in vault bundle"
    assert os.access(bundle_dir / "repro.sh", os.X_OK)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["grade"] == "P0"
    assert manifest["bundle_id"] == "P0_D1_T1_001"


def test_evolutionary_hunt_and_cli_roundtrip(tmp_path: Path) -> None:
    # Fast evolutionary hunt (2 gens x 3 pop) using a mock SUT that fails on D2 or strip_vi.
    gt_d1, _ = build_defect_core("D1_CONV_ODD_TILE", seed=0)

    def _partial_sut_builder(proto: onnx.ModelProto) -> onnx.ModelProto | None:
        if count_value_info(proto) == 0:
            return None
        # Only trivially solves D1-like models; gets stuck on everything else -> produces P0s!
        for node in proto.graph.node:
            if node.op_type == "Conv" and node.name.startswith("d1_"):
                return copy.deepcopy(gt_d1)
        return None

    sut = _ScriptedCandidateSUT("hunt_mock_sut", _partial_sut_builder)
    vault_dir = tmp_path / "vault"
    result = run_evolutionary_hunt(
        sut=sut,
        vault_dir=vault_dir,
        generations=2,
        population_size=3,
        max_calls=15,
        seed=7,
        host_kinds=("T1_HOMO_STAGE_STACK", "T4_ZERO_VALUE_INFO"),
        defect_ids=("D1_CONV_ODD_TILE", "D2_FUSION_SINK_ESCAPE"),
        obfuscator_pool=("strip_vi", "entangle_residual"),
        min_scale_nodes=80,
        max_scale_nodes=120,
        max_vault_exports=2,
        run_ablation=True,
        run_distillation=False,
    )
    assert result.evaluated_count >= 3
    assert len(result.vault_bundles) >= 1
    assert result.summary_path.is_file()
    assert result.report_path.is_file()
    assert result.evolution_log_path.is_file()

    # Verify CLI inspect works on the generated vault.
    rc_inspect = cli_main(["inspect", "--vault", str(vault_dir)])
    assert rc_inspect == 0

    # Verify CLI suite + bench (--sut ref-binary-chop --limit 1) + ablate work end-to-end.
    suite_dir = tmp_path / "cli_suite"
    case = graft_case(
        case_id="cli_smoke_t1_d1",
        host_kind="T1_HOMO_STAGE_STACK",
        defect_id="D1_CONV_ODD_TILE",
        out_dir=suite_dir,
        scale_nodes=90,
        depth_ratio=0.5,
        obfuscations=(),
        seed=0,
    )
    (suite_dir / "suite_manifest.json").write_text(
        json.dumps({"preset": "smoke", "seed": 0, "cases": [case.to_dict()]}, indent=2),
        encoding="utf-8",
    )

    bench_dir = tmp_path / "cli_bench"
    rc_bench = cli_main(
        [
            "bench",
            "--suite",
            str(suite_dir),
            "--sut",
            "ref-binary-chop",
            "--max-calls",
            "60",
            "--limit",
            "1",
            "--out",
            str(bench_dir),
        ]
    )
    assert rc_bench == 0
    assert (bench_dir / "summary.json").is_file()
    assert (bench_dir / "report.md").is_file()

    ablate_out = tmp_path / "cli_ablate"
    rc_ablate = cli_main(
        [
            "ablate",
            "--case",
            str(suite_dir / case.case_id),
            "--sut",
            "ref-binary-chop",
            "--max-calls",
            "40",
            "--out",
            str(ablate_out),
        ]
    )
    assert rc_ablate == 0
    assert (ablate_out / "ablation_report.json").is_file()

    # Verify ``python -m basecase_search --help`` entry point.
    bcs_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = bcs_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-m", "basecase_search", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "suite" in proc.stdout and "bench" in proc.stdout and "hunt" in proc.stdout
