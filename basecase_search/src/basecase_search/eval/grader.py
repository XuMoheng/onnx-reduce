"""Automatic P0/P1/P2/GOOD grading and PainScore computation."""

from __future__ import annotations

import math

from basecase_search.contracts import EvaluationMetrics, GradeLevel

_GRADE_SEVERITY: dict[GradeLevel, int] = {
    "P0": 0,
    "P1": 1,
    "P2": 2,
    "GOOD": 3,
}


def grade_rank(grade: GradeLevel) -> int:
    """Return severity rank (lower = worse: P0=0, P1=1, P2=2, GOOD=3)."""
    return _GRADE_SEVERITY[grade]


def grade_reduction(
    *,
    initial_nodes: int,
    final_nodes: int,
    reproduced_target: bool,
    calls_to_le5: int | None,
    cif_hit: float,
    cif_tail: float,
    micro_step_ratio: float,
    duplicate_candidate_ratio: float,
) -> tuple[GradeLevel, str]:
    """Classify a reduction run into ``(grade, sub_grade)`` per DESIGN.md Section 6.2."""
    # P0: invalid / unreproduced target, or failed to reach the <= 5 node business bar.
    if not reproduced_target:
        return "P0", "P0-UNREPRODUCED"
    if final_nodes > 5:
        if final_nodes > 10:
            return "P0", "P0-STUCK-LARGE"
        return "P0", "P0-RESIDUAL"

    # P1: reached <= 5 nodes, but call inflation or linear micro-step degradation is severe.
    is_linear_degradation = (
        calls_to_le5 is not None and calls_to_le5 > 0.20 * initial_nodes and micro_step_ratio > 0.5
    )
    if is_linear_degradation:
        return "P1", "P1-LINEAR-DEGRADATION"
    if not math.isfinite(cif_hit) or cif_hit > 5.0:
        return "P1", "P1-HIGH-CIF"

    # P2: core search fast enough, but tail fixed-point bloat or duplicate candidate checks.
    if not math.isfinite(cif_tail) or cif_tail > 4.0:
        return "P2", "P2-TAIL-BLOAT"
    if duplicate_candidate_ratio > 0.03:
        return "P2", "P2-DUPLICATE-CHECKS"

    return "GOOD", "GOOD"


def compute_pain_score(metrics: EvaluationMetrics) -> float:
    """Compute evolutionary PainScore(x) per DESIGN.md Section 7.1.

    Formula:
        200 * I(V_final > 5 or not reproduced_target)
        + 8 * max(0, V_final - V*)
        + min(80, 2 * CIF_hit)
        + 15 * MicroStepRatio
        + 10 * SignatureDriftRatio
    """
    missed_bar = 1.0 if (not metrics.reproduced_target or metrics.final_nodes > 5) else 0.0
    excess_nodes = max(0, metrics.final_nodes - metrics.ground_truth_nodes)
    if not math.isfinite(metrics.cif_hit):
        cif_penalty = 80.0
    else:
        cif_penalty = min(80.0, 2.0 * max(0.0, metrics.cif_hit))
    return float(
        200.0 * missed_bar
        + 8.0 * excess_nodes
        + cif_penalty
        + 15.0 * max(0.0, metrics.micro_step_ratio)
        + 10.0 * max(0.0, metrics.signature_drift_ratio)
    )
