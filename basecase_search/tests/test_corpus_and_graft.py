"""Unit and integration tests for corpus generators, obfuscators, and homogeneous grafting."""

from __future__ import annotations

import json
from pathlib import Path

import onnx
import pytest
from basecase_search.corpus import (
    DEFECT_IDS,
    HOST_ARCH_IDS,
    MIN_HOMOGENEOUS_OP_COUNT,
    OBFUSCATOR_IDS,
    STRESS_TOPO_IDS,
    apply_obfuscator,
    build_defect_core,
    build_industrial_host,
    build_preset_suite,
    build_stress_host,
    graft_case,
)
from basecase_search.oracles.pipeline import CompilerEmulatorOracle
from basecase_search.oracles.sanity import verify_search_case
from basecase_search.utils.onnx_tools import (
    count_nodes,
    count_tensor_elements,
    count_value_info,
    model_sha256_and_size,
    op_histogram,
)


@pytest.mark.parametrize("defect_id", DEFECT_IDS)
def test_defect_cores_minimal_valid_and_reproduce(defect_id: str) -> None:
    model, spec = build_defect_core(defect_id, seed=0)
    onnx.checker.check_model(model)
    assert model.opset_import[0].version == 18

    total_nodes, _ = count_nodes(model)
    assert 1 <= total_nodes <= 5, f"{defect_id} has {total_nodes} nodes (expected 1..5)"

    init_names = {init.name for init in model.graph.initializer}
    non_const_inputs = [inp for inp in model.graph.input if inp.name not in init_names]
    assert len(non_const_inputs) >= 1

    res = CompilerEmulatorOracle(spec).evaluate_proto(model)
    assert res.exit_code == 1
    assert res.signature == spec.target_signature


@pytest.mark.parametrize("topo_id", STRESS_TOPO_IDS)
def test_stress_hosts_valid_and_scalable(topo_id: str) -> None:
    m_small = build_stress_host(topo_id, scale_nodes=60, seed=0)
    m_med = build_stress_host(topo_id, scale_nodes=220, seed=0)
    m_large = build_stress_host(topo_id, scale_nodes=1020, seed=0)

    for m in (m_small, m_med, m_large):
        onnx.checker.check_model(m)
        assert m.opset_import[0].version == 18

    n_small, _ = count_nodes(m_small)
    n_med, _ = count_nodes(m_med)
    n_large, _ = count_nodes(m_large)
    assert n_small < n_med < n_large
    assert n_large >= 700

    if topo_id == "T4_ZERO_VALUE_INFO":
        assert count_value_info(m_med) == 0


@pytest.mark.parametrize("host_id", HOST_ARCH_IDS)
def test_industrial_hosts_valid_deterministic_and_sized(host_id: str) -> None:
    m1 = build_industrial_host(host_id, scale=2, seed=42)
    m2 = build_industrial_host(host_id, scale=2, seed=42)
    onnx.checker.check_model(m1)
    assert m1.opset_import[0].version == 18

    total, _ = count_nodes(m1)
    assert 200 <= total <= 600, f"{host_id} scale=2 has {total} nodes (expected 200..600)"

    h1, _ = model_sha256_and_size(m1)
    h2, _ = model_sha256_and_size(m2)
    assert h1 == h2


def test_bare_hosts_do_not_accidentally_trigger_defects() -> None:
    specs = {did: build_defect_core(did, seed=0)[1] for did in DEFECT_IDS}
    sample_hosts = [build_stress_host(tid, scale_nodes=100, seed=0) for tid in STRESS_TOPO_IDS] + [
        build_industrial_host(hid, scale=1, seed=0) for hid in HOST_ARCH_IDS
    ]
    for host in sample_hosts:
        for did, spec in specs.items():
            res = CompilerEmulatorOracle(spec).evaluate_proto(host)
            assert res.exit_code == 0, f"Bare host triggered {did}: {res}"


@pytest.mark.parametrize("obf_id", OBFUSCATOR_IDS)
def test_individual_obfuscators_valid_and_non_mutating(obf_id: str) -> None:
    base = build_stress_host("T1_HOMO_STAGE_STACK", scale_nodes=100, seed=0)
    before_hash, _ = model_sha256_and_size(base)
    before_nodes, _ = count_nodes(base)
    before_elems = count_tensor_elements(base)

    obf = apply_obfuscator(base, obf_id, protected_node_names=set(), seed=7)
    onnx.checker.check_model(obf)

    after_base_hash, _ = model_sha256_and_size(base)
    assert before_hash == after_base_hash, "apply_obfuscator mutated input model in place"

    if obf_id == "strip_vi":
        assert count_value_info(obf) == 0
    elif obf_id == "dynamicize_const":
        hist = op_histogram(obf)
        assert hist.get("Shape", 0) >= 1 and hist.get("Concat", 0) >= 1
    elif obf_id == "inject_io_traps":
        hist = op_histogram(obf)
        assert hist.get("Where", 0) >= 1 and hist.get("Greater", 0) >= 1
    elif obf_id == "fanout_initializer":
        hist = op_histogram(obf)
        assert hist.get("Slice", 0) >= 10
    elif obf_id == "wrap_if_branch":
        assert op_histogram(obf).get("If", 0) >= 1
    elif obf_id == "inflate_dims":
        assert count_tensor_elements(obf) > before_elems
    elif obf_id == "entangle_residual":
        assert count_nodes(obf)[0] > before_nodes


@pytest.mark.parametrize(
    ("host_kind", "defect_id", "obfs"),
    [
        ("T1_HOMO_STAGE_STACK", "D1_CONV_ODD_TILE", ("strip_vi", "inject_io_traps")),
        ("T1_HOMO_STAGE_STACK", "D2_FUSION_SINK_ESCAPE", ("entangle_residual",)),
        ("T3_COUPLED_BRANCHES", "D3_ASYM_BROADCAST_3OP", ("strip_vi", "entangle_residual")),
        ("T2_SHAPE_SPAGHETTI", "D4_DYNAMIC_RESHAPE_VAL", ("strip_vi", "dynamicize_const")),
        ("T5_MULTI_SLOT_ROUTING", "D5_SPLIT_NONZERO_SLOT", ("strip_vi", "wrap_if_branch")),
        ("T6_QDQ_SHARED_PARAMS", "D6_QDQ_SCALE_DRIFT", ("fanout_initializer",)),
        ("T7_NESTED_SUBGRAPH", "D7_SUBGRAPH_CAPTURE_CRASH", ("strip_vi",)),
        ("T8_DECOY_MINEFIELD", "D8_E2E_FP16_ACCUM_OVERFLOW", ("strip_vi", "inflate_dims")),
        ("T4_ZERO_VALUE_INFO", "D4_DYNAMIC_RESHAPE_VAL", ("inject_io_traps",)),
        ("Host_ResNetFPN_Det", "D2_FUSION_SINK_ESCAPE", ("strip_vi", "inject_io_traps")),
        ("Host_ViT_DynamicMask", "D3_ASYM_BROADCAST_3OP", ("strip_vi", "dynamicize_const")),
        ("Host_LLM_RoPE_GQA", "D8_E2E_FP16_ACCUM_OVERFLOW", ("strip_vi",)),
        ("Host_ConvNeXt_QDQ", "D6_QDQ_SCALE_DRIFT", ("fanout_initializer",)),
        ("Host_Conformer_ControlFlow", "D5_SPLIT_NONZERO_SLOT", ("wrap_if_branch",)),
    ],
)
def test_graft_case_homogeneous_rule_and_sanity(
    tmp_path: Path,
    host_kind: str,
    defect_id: str,
    obfs: tuple[str, ...],
) -> None:
    case = graft_case(
        case_id=f"test_{defect_id}_{host_kind}",
        host_kind=host_kind,
        defect_id=defect_id,
        out_dir=tmp_path,
        scale_nodes=160,
        depth_ratio=0.55,
        obfuscations=obfs,
        seed=3,
    )

    ok, reason = verify_search_case(case)
    assert ok, reason
    assert 1 <= case.ground_truth_nodes <= 5
    assert case.applied_obfuscations == obfs

    in_model = onnx.load(str(case.input_model_path))
    gt_model = onnx.load(str(case.ground_truth_model_path))
    in_hist = op_histogram(in_model)
    gt_hist = op_histogram(gt_model)
    for op_type in gt_hist:
        assert in_hist.get(op_type, 0) >= MIN_HOMOGENEOUS_OP_COUNT, (
            f"{case.case_id}: op {op_type!r} count {in_hist.get(op_type, 0)} < {MIN_HOMOGENEOUS_OP_COUNT}"
        )

    if "strip_vi" in obfs or host_kind == "T4_ZERO_VALUE_INFO":
        assert count_value_info(in_model) == 0


def test_build_preset_suite_quick_and_core(tmp_path: Path) -> None:
    quick_dir = tmp_path / "quick"
    quick_cases = build_preset_suite("quick", quick_dir, seed=0)
    assert len(quick_cases) == 16
    assert (quick_dir / "suite_manifest.json").is_file()
    manifest = json.loads((quick_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    assert manifest["case_count"] == 16

    core_dir = tmp_path / "core"
    core_cases = build_preset_suite("core", core_dir, seed=0)
    assert len(core_cases) >= 36

    covered_defects = {c.defect_id for c in core_cases}
    covered_hosts = {c.host_kind for c in core_cases}
    assert covered_defects == set(DEFECT_IDS)
    assert set(STRESS_TOPO_IDS).issubset(covered_hosts)
    assert set(HOST_ARCH_IDS).issubset(covered_hosts)
