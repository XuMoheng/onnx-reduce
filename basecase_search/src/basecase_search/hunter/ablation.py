"""4-probe automated causal ablation triager for basecase_search.

Given a ``SearchCase`` and baseline ``EvaluationMetrics`` for a ``ReducerSUT``,
executes controlled single-factor ablation probes (A..D from DESIGN.md Section 7.2)
to confirm root causes:

- Probe A: Restore static ``value_info`` + concrete dims -> ``[CAUSE: MISSING_VALUE_INFO]``
- Probe B: Disable Stage 0 ``FrontendGate`` -> ``[CAUSE: FRONTEND_IO_MASKING]``
- Probe C: Disable Stage 1 ``ConstFold`` -> ``[CAUSE: CONST_FOLD_SWALLOW]``
- Probe D: Disable Stage 2 ``EscapeInhibition`` -> ``[CAUSE: FUSION_BOUNDARY_ESCAPE]``

If none of Probes A..D yields a significant improvement, classifies residual graph
structure and metrics into one of three structural fallback tags:
``[CAUSE: DYNAMIC_SHAPE_WEB_LOCK]``, ``[CAUSE: COARSE_CHOP_FAILURE_LINEAR_FALLBACK]``,
or ``[CAUSE: MULTI_BRANCH_OR_SUBGRAPH_LOCK]``.
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import onnx

from basecase_search.contracts import (
    EvaluationMetrics,
    GatePolicy,
    OracleSpec,
    ReducerSUT,
    SearchCase,
)
from basecase_search.eval.grader import compute_pain_score, grade_rank
from basecase_search.eval.metrics import evaluate_reduction_run
from basecase_search.oracles.pipeline import CompilerEmulatorOracle
from basecase_search.oracles.spec import load_oracle_spec, save_oracle_spec
from basecase_search.runner.proxy import build_proxy_command, init_proxy_db, read_proxy_calls
from basecase_search.utils.onnx_tools import count_value_info, op_histogram

CAUSE_MISSING_VALUE_INFO = "[CAUSE: MISSING_VALUE_INFO]"
CAUSE_FRONTEND_IO_MASKING = "[CAUSE: FRONTEND_IO_MASKING]"
CAUSE_CONST_FOLD_SWALLOW = "[CAUSE: CONST_FOLD_SWALLOW]"
CAUSE_FUSION_BOUNDARY_ESCAPE = "[CAUSE: FUSION_BOUNDARY_ESCAPE]"
CAUSE_DYNAMIC_SHAPE_WEB_LOCK = "[CAUSE: DYNAMIC_SHAPE_WEB_LOCK]"
CAUSE_COARSE_CHOP_LINEAR = "[CAUSE: COARSE_CHOP_FAILURE_LINEAR_FALLBACK]"
CAUSE_MULTI_BRANCH_SUBGRAPH = "[CAUSE: MULTI_BRANCH_OR_SUBGRAPH_LOCK]"

_SHAPE_COMPUTE_OPS = frozenset(
    {
        "Shape",
        "Gather",
        "Unsqueeze",
        "Squeeze",
        "Concat",
        "Slice",
        "ConstantOfShape",
        "Range",
        "Size",
        "Cast",
        "NonZero",
        "Equal",
        "Where",
    }
)


def resolve_python_exe(sut: ReducerSUT | None = None, python_exe: Path | None = None) -> Path:
    """Resolve the Python interpreter path while preserving ``.venv`` symlinks."""
    if python_exe is not None:
        return Path(os.path.abspath(python_exe))
    sut_py = getattr(sut, "python_exe", None)
    if isinstance(sut_py, Path):
        return Path(os.path.abspath(sut_py))
    dev_root = Path(__file__).resolve().parents[4]
    venv_py = dev_root / ".venv" / "bin" / "python"
    if venv_py.exists():
        return Path(os.path.abspath(venv_py))
    return Path(os.path.abspath(sys.executable))


def _clear_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()


def run_sut_on_case(
    case: SearchCase,
    sut: ReducerSUT,
    work_dir: Path,
    *,
    max_calls: int = 250,
    persistent_worker: bool = True,
    time_budget_seconds: float = 120.0,
    python_exe: Path | None = None,
) -> tuple[EvaluationMetrics, Path, Path]:
    """Run ``sut`` on ``case`` through the dual-mode SQLite proxy and evaluate metrics.

    Returns ``(metrics, reduced_model_path, proxy_db_path)``.
    """
    run_dir = Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    db_path = run_dir / "proxy.sqlite"
    reduced_path = run_dir / "sut_reduced.onnx"
    sut_work_dir = run_dir / "sut_work"
    _clear_sqlite_files(db_path)
    init_proxy_db(db_path)

    spec = load_oracle_spec(case.oracle_spec_path)
    py_exe = resolve_python_exe(sut=sut, python_exe=python_exe)
    # Leave headroom above max_calls for baseline verification and final recheck calls.
    hard_cap = max(int(max_calls) + 20, int(int(max_calls) * 1.1) + 5) if max_calls > 0 else 10000
    test_cmd = build_proxy_command(
        python_exe=py_exe,
        db_path=db_path,
        oracle_spec_path=case.oracle_spec_path,
        worker=persistent_worker,
        hard_max_calls=hard_cap,
    )

    t0 = time.perf_counter()
    sut.reduce(
        input_model=case.input_model_path,
        test_command=test_cmd,
        signature_regex=spec.signature_regex,
        output_model=reduced_path,
        work_dir=sut_work_dir,
        persistent_worker=persistent_worker,
        max_calls=int(max_calls),
        time_budget_seconds=float(time_budget_seconds),
    )
    wall_seconds = time.perf_counter() - t0

    calls = read_proxy_calls(db_path)
    final_path = reduced_path if reduced_path.is_file() else None
    metrics = evaluate_reduction_run(
        case=case,
        calls=calls,
        final_model_path=final_path,
        wall_seconds=wall_seconds,
    )
    return metrics, reduced_path, db_path


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _is_significant_improvement(
    baseline: EvaluationMetrics,
    probe: EvaluationMetrics,
) -> tuple[bool, str]:
    """Determine whether a single-factor ablation probe significantly improved reduction."""
    if not probe.reproduced_target:
        return False, "probe artifact did not reproduce target signature"

    base_rank = grade_rank(baseline.grade)
    probe_rank = grade_rank(probe.grade)
    if probe_rank > base_rank:
        return True, (
            f"grade improved {baseline.sub_grade} -> {probe.sub_grade} "
            f"(V_final {baseline.final_nodes} -> {probe.final_nodes})"
        )

    if (
        math.isfinite(baseline.cif_hit)
        and math.isfinite(probe.cif_hit)
        and baseline.cif_hit > 0.0
        and probe.cif_hit <= 0.5 * baseline.cif_hit
        and (baseline.cif_hit - probe.cif_hit) >= 0.5
    ):
        return True, (
            f"CIF_hit dropped >=50% ({baseline.cif_hit:.2f} -> {probe.cif_hit:.2f}, "
            f"K<=5 {baseline.calls_to_le5} -> {probe.calls_to_le5})"
        )

    if (
        baseline.final_nodes > 5
        and probe.final_nodes <= max(5, int(baseline.final_nodes * 0.5))
        and (baseline.final_nodes - probe.final_nodes) >= 5
    ):
        return True, (f"final_nodes dropped >=50% ({baseline.final_nodes} -> {probe.final_nodes})")

    return False, (
        f"no significant gain ({baseline.sub_grade} V={baseline.final_nodes} "
        f"-> {probe.sub_grade} V={probe.final_nodes})"
    )


def _count_symbolic_io_dims(model: onnx.ModelProto) -> int:
    count = 0
    for vi in list(model.graph.input) + list(model.graph.output):
        t = vi.type.tensor_type
        if not t.HasField("shape"):
            continue
        for dim in t.shape.dim:
            if dim.HasField("dim_param") and not dim.HasField("dim_value"):
                count += 1
    return count


def _restore_static_value_info(
    model: onnx.ModelProto,
    spec: OracleSpec,
) -> tuple[onnx.ModelProto | None, int, int, int]:
    """Fix symbolic input dims to concrete integers and restore value_info via shape inference.

    Returns ``(restored_model_or_none, fixed_symbolic_count, before_vi, after_vi)``.
    """
    before_vi = count_value_info(model)
    symbolic_count = _count_symbolic_io_dims(model)
    oracle = CompilerEmulatorOracle(spec)

    candidate_dim_values = (1, 2, 4) if symbolic_count > 0 else (1,)
    for concrete_dim in candidate_dim_values:
        clone = copy.deepcopy(model)
        fixed_here = 0
        for vi in list(clone.graph.input) + list(clone.graph.output):
            t = vi.type.tensor_type
            if not t.HasField("shape"):
                continue
            for dim in t.shape.dim:
                if dim.HasField("dim_param") and not dim.HasField("dim_value"):
                    dim.ClearField("dim_param")
                    dim.dim_value = concrete_dim
                    fixed_here += 1
        try:
            inferred = onnx.shape_inference.infer_shapes(clone, check_type=True, strict_mode=False)
        except Exception:
            inferred = clone

        after_vi = count_value_info(inferred)
        if fixed_here == 0 and after_vi <= before_vi:
            return None, 0, before_vi, after_vi

        res = oracle.evaluate_proto(inferred)
        if res.exit_code not in (0, 125) and res.signature == spec.target_signature:
            return inferred, fixed_here, before_vi, after_vi

    return None, symbolic_count, before_vi, before_vi


def _classify_structural_fallback(
    case: SearchCase,
    baseline_metrics: EvaluationMetrics,
    sut_reduced_path: Path | None,
) -> tuple[str, dict[str, Any]]:
    """Fallback structural diagnosis when Probes A..D do not resolve the failure."""
    inspect_path = (
        sut_reduced_path
        if sut_reduced_path is not None and sut_reduced_path.is_file()
        else case.input_model_path
    )
    shape_ratio = 0.0
    total_ops = 0
    shape_ops = 0
    if inspect_path.is_file():
        try:
            proto = onnx.load(str(inspect_path))
            hist = op_histogram(proto)
            total_ops = sum(hist.values())
            shape_ops = sum(cnt for op, cnt in hist.items() if op in _SHAPE_COMPUTE_OPS)
            shape_ratio = shape_ops / total_ops if total_ops > 0 else 0.0
        except Exception:
            shape_ratio = 0.0

    details = {
        "inspected_model": str(inspect_path),
        "total_ops": total_ops,
        "shape_compute_ops": shape_ops,
        "shape_op_ratio": round(shape_ratio, 4),
        "micro_step_ratio": round(baseline_metrics.micro_step_ratio, 4),
    }
    if shape_ratio > 0.40:
        return CAUSE_DYNAMIC_SHAPE_WEB_LOCK, details
    if baseline_metrics.micro_step_ratio > 0.50:
        return CAUSE_COARSE_CHOP_LINEAR, details
    return CAUSE_MULTI_BRANCH_SUBGRAPH, details


def run_causal_ablation(
    case: SearchCase,
    baseline_metrics: EvaluationMetrics,
    sut: ReducerSUT,
    work_dir: Path,
    max_calls: int = 250,
    *,
    python_exe: Path | None = None,
    persistent_worker: bool = True,
    time_budget_seconds: float = 120.0,
    sut_reduced_path: Path | None = None,
) -> dict[str, object]:
    """Execute 4-probe causal ablation (Probes A..D) and return structured root-cause triage."""
    ablation_dir = Path(work_dir)
    ablation_dir.mkdir(parents=True, exist_ok=True)
    spec = load_oracle_spec(case.oracle_spec_path)
    base_pain = compute_pain_score(baseline_metrics)

    probes_report: dict[str, dict[str, Any]] = {}
    confirmed: list[tuple[float, str, str]] = []

    def _run_probe(
        probe_key: str,
        cause_tag: str,
        probe_input_path: Path,
        probe_spec: OracleSpec,
        note: str = "",
    ) -> None:
        probe_dir = ablation_dir / probe_key
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe_spec_path = probe_dir / "oracle_spec.json"
        save_oracle_spec(probe_spec, probe_spec_path)

        # Verify modified oracle/model still reproduces target signature on input.
        oracle = CompilerEmulatorOracle(probe_spec)
        check_res = oracle.evaluate_path(probe_input_path)
        if check_res.exit_code in (0, 125) or check_res.signature != probe_spec.target_signature:
            probes_report[probe_key] = {
                "cause_tag": cause_tag,
                "applied": False,
                "skipped_reason": (
                    f"probe setup did not reproduce target signature "
                    f"(exit={check_res.exit_code}, sig={check_res.signature!r})"
                ),
                "improved": False,
                "pain_delta": 0.0,
                "metrics": None,
            }
            return

        probe_case = replace(
            case,
            input_model_path=probe_input_path,
            oracle_spec_path=probe_spec_path,
        )
        probe_metrics, _, _ = run_sut_on_case(
            case=probe_case,
            sut=sut,
            work_dir=probe_dir,
            max_calls=max_calls,
            persistent_worker=persistent_worker,
            time_budget_seconds=time_budget_seconds,
            python_exe=python_exe,
        )
        improved, reason = _is_significant_improvement(baseline_metrics, probe_metrics)
        probe_pain = compute_pain_score(probe_metrics)
        pain_delta = base_pain - probe_pain
        probes_report[probe_key] = {
            "cause_tag": cause_tag,
            "applied": True,
            "skipped_reason": None,
            "note": note,
            "improved": improved,
            "improvement_summary": reason,
            "pain_before": round(base_pain, 3),
            "pain_after": round(probe_pain, 3),
            "pain_delta": round(pain_delta, 3),
            "metrics": probe_metrics.to_dict(),
        }
        if improved:
            confirmed.append((pain_delta, cause_tag, reason))

    # Probe A: restore static value_info + concrete symbolic dims
    input_proto = onnx.load(str(case.input_model_path))
    restored_proto, fixed_sym, before_vi, after_vi = _restore_static_value_info(input_proto, spec)
    if restored_proto is None:
        probes_report["probe_a_restore_vi"] = {
            "cause_tag": CAUSE_MISSING_VALUE_INFO,
            "applied": False,
            "skipped_reason": (
                f"no restorable value_info/symbolic dims "
                f"(before_vi={before_vi}, after_vi={after_vi}, fixed_sym={fixed_sym})"
            ),
            "improved": False,
            "pain_delta": 0.0,
            "metrics": None,
        }
    else:
        probe_a_dir = ablation_dir / "probe_a_restore_vi"
        probe_a_dir.mkdir(parents=True, exist_ok=True)
        probe_a_model_path = probe_a_dir / "input_restored_vi.onnx"
        onnx.save(restored_proto, str(probe_a_model_path))
        _run_probe(
            "probe_a_restore_vi",
            CAUSE_MISSING_VALUE_INFO,
            probe_a_model_path,
            spec,
            note=f"vi {before_vi} -> {after_vi}, fixed_symbolic_dims={fixed_sym}",
        )

    # Probe B: disable Stage 0 FrontendGate
    if spec.gate.forbid_non_float_quant_io or spec.gate.forbid_scalar_or_unknown_io:
        gate_b = GatePolicy(
            forbid_non_float_quant_io=False,
            forbid_scalar_or_unknown_io=False,
            exempt_input_names=spec.gate.exempt_input_names,
            exempt_output_names=spec.gate.exempt_output_names,
            enable_dce=spec.gate.enable_dce,
            enable_const_fold=spec.gate.enable_const_fold,
            max_const_fold_elements=spec.gate.max_const_fold_elements,
            enable_escape_inhibition=spec.gate.enable_escape_inhibition,
        )
        spec_b = replace(spec, gate=gate_b)
        _run_probe(
            "probe_b_disable_frontend_gate",
            CAUSE_FRONTEND_IO_MASKING,
            case.input_model_path,
            spec_b,
            note="forbid_non_float_quant_io=False, forbid_scalar_or_unknown_io=False",
        )
    else:
        probes_report["probe_b_disable_frontend_gate"] = {
            "cause_tag": CAUSE_FRONTEND_IO_MASKING,
            "applied": False,
            "skipped_reason": "FrontendGate already disabled in OracleSpec",
            "improved": False,
            "pain_delta": 0.0,
            "metrics": None,
        }

    # Probe C: disable Stage 1 ConstFold
    if spec.gate.enable_const_fold:
        gate_c = replace(spec.gate, enable_const_fold=False)
        spec_c = replace(spec, gate=gate_c)
        _run_probe(
            "probe_c_disable_const_fold",
            CAUSE_CONST_FOLD_SWALLOW,
            case.input_model_path,
            spec_c,
            note="enable_const_fold=False",
        )
    else:
        probes_report["probe_c_disable_const_fold"] = {
            "cause_tag": CAUSE_CONST_FOLD_SWALLOW,
            "applied": False,
            "skipped_reason": "ConstFold already disabled in OracleSpec",
            "improved": False,
            "pain_delta": 0.0,
            "metrics": None,
        }

    # Probe D: disable Stage 2 EscapeInhibition
    if spec.gate.enable_escape_inhibition:
        gate_d = replace(spec.gate, enable_escape_inhibition=False)
        spec_d = replace(spec, gate=gate_d)
        _run_probe(
            "probe_d_disable_escape_inhibition",
            CAUSE_FUSION_BOUNDARY_ESCAPE,
            case.input_model_path,
            spec_d,
            note="enable_escape_inhibition=False",
        )
    else:
        probes_report["probe_d_disable_escape_inhibition"] = {
            "cause_tag": CAUSE_FUSION_BOUNDARY_ESCAPE,
            "applied": False,
            "skipped_reason": "EscapeInhibition already disabled in OracleSpec",
            "improved": False,
            "pain_delta": 0.0,
            "metrics": None,
        }

    structural_cause, structural_details = _classify_structural_fallback(
        case=case,
        baseline_metrics=baseline_metrics,
        sut_reduced_path=sut_reduced_path,
    )

    confirmed.sort(key=lambda item: -item[0])
    if confirmed:
        causes = [tag for _, tag, _ in confirmed]
        primary_cause = causes[0]
        diagnosis_mode = "causal_probe_confirmed"
    else:
        causes = [structural_cause]
        primary_cause = structural_cause
        diagnosis_mode = "structural_fallback"

    return _json_safe_value(
        {
            "case_id": case.case_id,
            "sut_name": sut.name,
            "baseline_grade": baseline_metrics.grade,
            "baseline_sub_grade": baseline_metrics.sub_grade,
            "baseline_pain_score": round(base_pain, 3),
            "baseline_metrics": baseline_metrics.to_dict(),
            "primary_cause": primary_cause,
            "causes": causes,
            "diagnosis_mode": diagnosis_mode,
            "structural_analysis": structural_details,
            "probes": probes_report,
        }
    )
