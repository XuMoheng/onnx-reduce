"""Information-theoretic reduction metrics and independent final-artifact verification."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import onnx

from basecase_search.contracts import EvaluationMetrics, OracleSpec, SearchCase
from basecase_search.eval.grader import grade_reduction
from basecase_search.oracles.pipeline import CompilerEmulatorOracle
from basecase_search.oracles.spec import load_oracle_spec
from basecase_search.utils.onnx_tools import count_nodes


def compute_baseline_steps(initial_nodes: int, ground_truth_nodes: int) -> int:
    """Information-theoretic lower bound ``B(V0, V*) = ceil(log2(max(V0, 2))) + 2 * V*``."""
    return math.ceil(math.log2(max(int(initial_nodes), 2))) + 2 * int(ground_truth_nodes)


def compute_zero_accept_streak_max(
    calls: Sequence[Mapping[str, object]],
    initial_nodes: int,
) -> int:
    """Return the longest streak of calls that failed to strictly improve ``V_best``."""
    v_best = int(initial_nodes)
    streak = 0
    max_streak = 0
    for call in calls:
        matched = bool(call.get("matched_target", 0))
        cand_nodes = int(call.get("total_nodes", v_best))
        if matched and cand_nodes < v_best:
            v_best = cand_nodes
            streak = 0
        else:
            streak += 1
            if streak > max_streak:
                max_streak = streak
    return max_streak


def _extract_signature(
    spec: OracleSpec,
    explicit_sig: str | None,
    stdout: str,
    stderr: str,
) -> str | None:
    if explicit_sig:
        return explicit_sig
    combined = stdout if not stderr else (f"{stdout}\n{stderr}" if stdout else stderr)
    if not combined:
        return None
    match = re.search(spec.signature_regex, combined)
    if match is None:
        return None
    if match.groups():
        for group in match.groups():
            if group is not None:
                return str(group)
    return str(match.group(0))


def verify_final_artifact(
    final_model_path: Path | None,
    spec: OracleSpec,
    oracle: CompilerEmulatorOracle | None = None,
    fallback_nodes: int = 0,
) -> tuple[bool, int]:
    """Independently verify a final reduced ONNX artifact with ``onnx.checker`` and the oracle.

    Returns ``(reproduced_target, final_recursive_nodes)``.
    """
    if final_model_path is None:
        return False, int(fallback_nodes)
    path = Path(final_model_path)
    if not path.is_file():
        return False, int(fallback_nodes)

    try:
        proto = onnx.load(str(path))
        final_nodes = count_nodes(proto)[0]
    except Exception:
        return False, int(fallback_nodes)

    try:
        onnx.checker.check_model(proto)
    except Exception:
        return False, final_nodes

    verifier = oracle if oracle is not None else CompilerEmulatorOracle(spec)
    result = verifier.evaluate_proto(proto)
    observed_sig = _extract_signature(spec, result.signature, result.stdout, result.stderr)
    reproduced = (
        int(result.exit_code) not in (0, 125)
        and bool(spec.target_signature)
        and observed_sig == spec.target_signature
    )
    return reproduced, final_nodes


def compute_metrics_from_trace(
    *,
    initial_nodes: int,
    ground_truth_nodes: int,
    final_nodes: int,
    reproduced_target: bool,
    calls: Sequence[Mapping[str, object]],
    wall_seconds: float | None = None,
) -> EvaluationMetrics:
    """Compute all Section 6.1 metrics and Section 6.2 grade from a proxy call trace."""
    v0 = int(initial_nodes)
    v_star = int(ground_truth_nodes)
    v_final = int(final_nodes)
    baseline_b = compute_baseline_steps(v0, v_star)
    total_calls = len(calls)

    v_best = v0
    v_best_series: list[int] = []
    calls_to_le5: int | None = None
    calls_to_gt: int | None = None
    large_stage_accepts = 0
    large_stage_micro_accepts = 0
    drift_calls = 0
    seen_hashes: set[str] = set()
    duplicate_calls = 0
    oracle_ns_total = 0

    for idx, call in enumerate(calls, start=1):
        exit_code = int(call.get("exit_code", 0))
        matched = bool(call.get("matched_target", 0))
        cand_nodes = int(call.get("total_nodes", v_best))
        sha256 = str(call.get("sha256", ""))
        oracle_ns_total += int(call.get("oracle_ns", 0))

        if exit_code != 0 and not matched:
            drift_calls += 1

        if sha256:
            if sha256 in seen_hashes:
                duplicate_calls += 1
            else:
                seen_hashes.add(sha256)

        if matched and cand_nodes < v_best:
            if v_best > 15:
                large_stage_accepts += 1
                if (v_best - cand_nodes) <= 2:
                    large_stage_micro_accepts += 1
            v_best = cand_nodes

        v_best_series.append(v_best)
        if matched or v_best <= 5:
            if calls_to_le5 is None and v_best <= 5:
                calls_to_le5 = idx
            if calls_to_gt is None and v_best <= v_star:
                calls_to_gt = idx

    if calls_to_le5 is None:
        cif_hit = float("inf")
        cif_tail = 0.0
    else:
        cif_hit = calls_to_le5 / baseline_b
        cif_tail = max(0, total_calls - calls_to_le5) / baseline_b

    window_m = 4 * baseline_b
    if v_best_series:
        pad_val = v_best_series[-1]
        prefix = v_best_series[:window_m]
        area_sum = sum(prefix) + pad_val * max(0, window_m - len(prefix))
    else:
        area_sum = v0 * window_m
    aurc_4b = area_sum / (window_m * max(v0, 1))

    micro_step_ratio = (
        large_stage_micro_accepts / large_stage_accepts if large_stage_accepts > 0 else 0.0
    )
    signature_drift_ratio = drift_calls / total_calls if total_calls > 0 else 0.0
    duplicate_candidate_ratio = duplicate_calls / total_calls if total_calls > 0 else 0.0
    oracle_seconds = oracle_ns_total / 1e9

    if wall_seconds is not None:
        resolved_wall_seconds = max(0.0, float(wall_seconds))
    elif total_calls >= 2:
        first_wall = int(calls[0].get("wall_ns", 0))
        last_wall = int(calls[-1].get("wall_ns", first_wall))
        resolved_wall_seconds = max(0.0, (last_wall - first_wall) / 1e9)
    else:
        resolved_wall_seconds = oracle_seconds

    grade, sub_grade = grade_reduction(
        initial_nodes=v0,
        final_nodes=v_final,
        reproduced_target=reproduced_target,
        calls_to_le5=calls_to_le5,
        cif_hit=cif_hit,
        cif_tail=cif_tail,
        micro_step_ratio=micro_step_ratio,
        duplicate_candidate_ratio=duplicate_candidate_ratio,
    )

    return EvaluationMetrics(
        initial_nodes=v0,
        ground_truth_nodes=v_star,
        final_nodes=v_final,
        reproduced_target=reproduced_target,
        baseline_steps_b=baseline_b,
        total_calls=total_calls,
        calls_to_le5=calls_to_le5,
        calls_to_gt=calls_to_gt,
        cif_hit=cif_hit,
        cif_tail=cif_tail,
        aurc_4b=aurc_4b,
        micro_step_ratio=micro_step_ratio,
        signature_drift_ratio=signature_drift_ratio,
        duplicate_candidate_ratio=duplicate_candidate_ratio,
        wall_seconds=resolved_wall_seconds,
        oracle_seconds=oracle_seconds,
        grade=grade,
        sub_grade=sub_grade,
    )


def evaluate_reduction_run(
    case: SearchCase,
    calls: Sequence[Mapping[str, object]],
    final_model_path: Path | None,
    *,
    wall_seconds: float | None = None,
    oracle: CompilerEmulatorOracle | None = None,
) -> EvaluationMetrics:
    """Independently verify ``final_model_path`` and compute full ``EvaluationMetrics``."""
    spec = load_oracle_spec(case.oracle_spec_path)
    reproduced_target, final_nodes = verify_final_artifact(
        final_model_path=final_model_path,
        spec=spec,
        oracle=oracle,
        fallback_nodes=case.initial_nodes,
    )
    return compute_metrics_from_trace(
        initial_nodes=case.initial_nodes,
        ground_truth_nodes=case.ground_truth_nodes,
        final_nodes=final_nodes,
        reproduced_target=reproduced_target,
        calls=calls,
        wall_seconds=wall_seconds,
    )
