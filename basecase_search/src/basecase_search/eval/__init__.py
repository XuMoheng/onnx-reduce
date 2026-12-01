"""Quantitative reduction metrics, grading, PainScore, and reporting."""

from basecase_search.eval.grader import compute_pain_score, grade_rank, grade_reduction
from basecase_search.eval.metrics import (
    compute_baseline_steps,
    compute_metrics_from_trace,
    compute_zero_accept_streak_max,
    evaluate_reduction_run,
    verify_final_artifact,
)
from basecase_search.eval.report import (
    CaseEvalRecord,
    build_summary_payload,
    rank_records,
    render_markdown_report,
    write_reports,
)

__all__ = [
    "CaseEvalRecord",
    "build_summary_payload",
    "compute_baseline_steps",
    "compute_metrics_from_trace",
    "compute_pain_score",
    "compute_zero_accept_streak_max",
    "evaluate_reduction_run",
    "grade_rank",
    "grade_reduction",
    "rank_records",
    "render_markdown_report",
    "verify_final_artifact",
    "write_reports",
]
