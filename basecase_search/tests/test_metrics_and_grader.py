"""Unit tests for metrics formulas, P0/P1/P2/GOOD grading, PainScore, and reporting."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import onnx
import pytest
from basecase_search.contracts import EvaluationMetrics, GatePolicy, OracleSpec, SearchCase
from basecase_search.eval.grader import compute_pain_score, grade_rank, grade_reduction
from basecase_search.eval.metrics import (
    compute_baseline_steps,
    compute_metrics_from_trace,
    compute_zero_accept_streak_max,
    evaluate_reduction_run,
)
from basecase_search.eval.report import (
    CaseEvalRecord,
    build_summary_payload,
    rank_records,
    render_markdown_report,
    write_reports,
)
from basecase_search.oracles.spec import save_oracle_spec
from onnx import TensorProto, helper, numpy_helper


def _call(
    seq: int,
    *,
    total_nodes: int,
    matched: bool,
    exit_code: int | None = None,
    sha256: str | None = None,
    oracle_ns: int = 1_000_000,
    wall_ns: int | None = None,
) -> dict[str, object]:
    if exit_code is None:
        exit_code = 1 if matched else 0
    return {
        "seq": seq,
        "wall_ns": wall_ns if wall_ns is not None else seq * 2_000_000,
        "oracle_ns": oracle_ns,
        "sha256": sha256 if sha256 is not None else f"hash_{seq}",
        "total_nodes": total_nodes,
        "main_nodes": total_nodes,
        "tensor_elements": 16,
        "byte_size": 512,
        "vi_count": 2,
        "exit_code": exit_code,
        "matched_target": 1 if matched else 0,
        "observed_sig": "E_TARGET" if matched else None,
    }


def test_baseline_steps_formula() -> None:
    assert compute_baseline_steps(512, 3) == 15
    assert compute_baseline_steps(1, 1) == 3
    assert compute_baseline_steps(2, 2) == 5
    assert compute_baseline_steps(100, 5) == 17


def test_logarithmic_reduction_trace_metrics_and_good_grade() -> None:
    # V0=512, V*=3 => B=15. Halving hits <=5 at call 8 and <=3 at call 9; total calls=12.
    sizes = [512, 256, 128, 64, 32, 16, 8, 4, 3, 2, 2, 1]
    matched_flags = [True, True, True, True, True, True, True, True, True, False, False, False]
    calls = [
        _call(i, total_nodes=sz, matched=ok)
        for i, (sz, ok) in enumerate(zip(sizes, matched_flags, strict=True), start=1)
    ]

    metrics = compute_metrics_from_trace(
        initial_nodes=512,
        ground_truth_nodes=3,
        final_nodes=3,
        reproduced_target=True,
        calls=calls,
        wall_seconds=0.5,
    )
    assert metrics.baseline_steps_b == 15
    assert metrics.total_calls == 12
    assert metrics.calls_to_le5 == 8
    assert metrics.calls_to_gt == 9
    assert metrics.cif_hit == pytest.approx(8 / 15)
    assert metrics.cif_tail == pytest.approx(4 / 15)
    assert 0.0 < metrics.aurc_4b < 0.1
    assert metrics.micro_step_ratio == 0.0
    assert metrics.signature_drift_ratio == 0.0
    assert metrics.duplicate_candidate_ratio == 0.0
    assert metrics.grade == "GOOD"
    assert metrics.sub_grade == "GOOD"
    assert metrics.oracle_seconds == pytest.approx(0.012)
    assert metrics.wall_seconds == pytest.approx(0.5)
    assert compute_zero_accept_streak_max(calls, 512) == 3


def test_grading_p0_variants_and_pain_score() -> None:
    # 1. Unreproduced target -> P0-UNREPRODUCED
    grade, sub = grade_reduction(
        initial_nodes=100,
        final_nodes=2,
        reproduced_target=False,
        calls_to_le5=10,
        cif_hit=1.0,
        cif_tail=0.5,
        micro_step_ratio=0.0,
        duplicate_candidate_ratio=0.0,
    )
    assert (grade, sub) == ("P0", "P0-UNREPRODUCED")

    # 2. Stuck large (> 10 nodes) -> P0-STUCK-LARGE with inf CIF_hit
    calls = [_call(1, total_nodes=200, matched=True), _call(2, total_nodes=25, matched=True)]
    m_large = compute_metrics_from_trace(
        initial_nodes=200,
        ground_truth_nodes=3,
        final_nodes=25,
        reproduced_target=True,
        calls=calls,
    )
    assert (m_large.grade, m_large.sub_grade) == ("P0", "P0-STUCK-LARGE")
    assert math.isinf(m_large.cif_hit)
    assert m_large.calls_to_le5 is None
    # Pain = 200*1 + 8*(25-3) + 80 + 0 + 0 = 456
    assert compute_pain_score(m_large) == pytest.approx(456.0)

    # 3. Residual (6..10 nodes) -> P0-RESIDUAL
    m_res = compute_metrics_from_trace(
        initial_nodes=100,
        ground_truth_nodes=2,
        final_nodes=8,
        reproduced_target=True,
        calls=[_call(1, total_nodes=8, matched=True)],
    )
    assert (m_res.grade, m_res.sub_grade) == ("P0", "P0-RESIDUAL")


def test_grading_p1_high_cif_and_linear_microstep_degradation() -> None:
    # Case 1: High CIF_hit (> 5.0) without linear micro-steps -> P1-HIGH-CIF
    # V0=100, V*=2 => B = 7 + 4 = 11. 60 calls to hit <=5 => CIF_hit = 60/11 = 5.45 > 5.0.
    calls = [_call(i, total_nodes=100, matched=False) for i in range(1, 60)]
    calls.append(_call(60, total_nodes=2, matched=True))
    m_cif = compute_metrics_from_trace(
        initial_nodes=100,
        ground_truth_nodes=2,
        final_nodes=2,
        reproduced_target=True,
        calls=calls,
    )
    assert (m_cif.grade, m_cif.sub_grade) == ("P1", "P1-HIGH-CIF")
    assert m_cif.cif_hit == pytest.approx(60 / 11)

    # Case 2: Linear micro-step degradation (K_<=5 > 0.20*V0 AND MicroStepRatio > 0.5)
    # V0=100, V*=2 => B=11. Take 25 steps peeling 1 node at a time (100->75), then jump to 2 at call 26.
    # K_<=5 = 26 > 20 (=0.20*100), CIF_hit = 26/11 = 2.36 <= 5.0, MicroStepRatio = 25/26 > 0.5!
    lin_calls = [_call(i, total_nodes=100 - i, matched=True) for i in range(1, 26)]
    lin_calls.append(_call(26, total_nodes=2, matched=True))
    m_lin = compute_metrics_from_trace(
        initial_nodes=100,
        ground_truth_nodes=2,
        final_nodes=2,
        reproduced_target=True,
        calls=lin_calls,
    )
    assert m_lin.micro_step_ratio == pytest.approx(25 / 26)
    assert (m_lin.grade, m_lin.sub_grade) == ("P1", "P1-LINEAR-DEGRADATION")


def test_grading_p2_tail_bloat_and_duplicates_and_drift() -> None:
    # V0=64, V*=2 => B = 6 + 4 = 10. Hit <=5 at call 5 (CIF_hit=0.5), then 45 tail calls (CIF_tail=4.5 > 4.0).
    calls = [_call(1, total_nodes=32, matched=True), _call(2, total_nodes=16, matched=True)]
    calls.extend(
        [
            _call(3, total_nodes=8, matched=True),
            _call(4, total_nodes=6, matched=True),
            _call(5, total_nodes=2, matched=True),
        ]
    )
    # Add 45 rejected calls (10 with signature drift: exit_code=1, matched=False)
    for idx in range(6, 51):
        drift = idx <= 15
        calls.append(_call(idx, total_nodes=2, matched=False, exit_code=1 if drift else 0))

    m_tail = compute_metrics_from_trace(
        initial_nodes=64,
        ground_truth_nodes=2,
        final_nodes=2,
        reproduced_target=True,
        calls=calls,
    )
    assert m_tail.cif_hit == pytest.approx(0.5)
    assert m_tail.cif_tail == pytest.approx(4.5)
    assert m_tail.signature_drift_ratio == pytest.approx(10 / 50)
    assert (m_tail.grade, m_tail.sub_grade) == ("P2", "P2-TAIL-BLOAT")
    # Pain = 0 + 0 + min(80, 2*0.5) + 0 + 10*(0.2) = 3.0
    assert compute_pain_score(m_tail) == pytest.approx(3.0)

    # Duplicate candidate ratio > 0.03 -> P2-DUPLICATE-CHECKS
    dupe_calls = [
        _call(1, total_nodes=32, matched=True, sha256="aaa"),
        _call(2, total_nodes=2, matched=True, sha256="bbb"),
        _call(3, total_nodes=2, matched=False, sha256="bbb"),
        _call(4, total_nodes=2, matched=False, sha256="ccc"),
    ]
    m_dupe = compute_metrics_from_trace(
        initial_nodes=64,
        ground_truth_nodes=2,
        final_nodes=2,
        reproduced_target=True,
        calls=dupe_calls,
    )
    assert m_dupe.duplicate_candidate_ratio == pytest.approx(0.25)
    assert (m_dupe.grade, m_dupe.sub_grade) == ("P2", "P2-DUPLICATE-CHECKS")


def test_report_ranking_strict_json_and_markdown_comparison(tmp_path: Path) -> None:
    def _mk_metrics(
        *,
        final_nodes: int,
        cif_hit: float,
        cif_tail: float,
        grade: str,
        sub_grade: str,
        repro: bool = True,
    ) -> EvaluationMetrics:
        return EvaluationMetrics(
            initial_nodes=200,
            ground_truth_nodes=2,
            final_nodes=final_nodes,
            reproduced_target=repro,
            baseline_steps_b=12,
            total_calls=30,
            calls_to_le5=None if math.isinf(cif_hit) else round(cif_hit * 12),
            calls_to_gt=None if final_nodes > 2 else 15,
            cif_hit=cif_hit,
            cif_tail=cif_tail,
            aurc_4b=0.25,
            micro_step_ratio=0.1,
            signature_drift_ratio=0.05,
            duplicate_candidate_ratio=0.0,
            wall_seconds=1.2,
            oracle_seconds=0.3,
            grade=grade,  # type: ignore[arg-type]
            sub_grade=sub_grade,
        )

    rec_good = CaseEvalRecord.from_metrics(
        case_id="case_01",
        host_kind="T1_HOMO_STAGE_STACK",
        defect_id="D1_CONV_ODD_TILE",
        sut_name="ref-binary-chop",
        metrics=_mk_metrics(
            final_nodes=2, cif_hit=1.5, cif_tail=0.5, grade="GOOD", sub_grade="GOOD"
        ),
    )
    rec_p0 = CaseEvalRecord.from_metrics(
        case_id="case_01",
        host_kind="T1_HOMO_STAGE_STACK",
        defect_id="D1_CONV_ODD_TILE",
        sut_name="onnx-reduce-default",
        metrics=_mk_metrics(
            final_nodes=40,
            cif_hit=float("inf"),
            cif_tail=0.0,
            grade="P0",
            sub_grade="P0-STUCK-LARGE",
        ),
    )
    rec_p1 = CaseEvalRecord.from_metrics(
        case_id="case_02",
        host_kind="T2_SHAPE_SPAGHETTI",
        defect_id="D4_DYNAMIC_RESHAPE_VAL",
        sut_name="onnx-reduce-default",
        metrics=_mk_metrics(
            final_nodes=2, cif_hit=7.5, cif_tail=1.0, grade="P1", sub_grade="P1-HIGH-CIF"
        ),
    )
    rec_p1_ref = CaseEvalRecord.from_metrics(
        case_id="case_02",
        host_kind="T2_SHAPE_SPAGHETTI",
        defect_id="D4_DYNAMIC_RESHAPE_VAL",
        sut_name="ref-binary-chop",
        metrics=_mk_metrics(
            final_nodes=2, cif_hit=1.2, cif_tail=0.3, grade="GOOD", sub_grade="GOOD"
        ),
    )

    records = [rec_good, rec_p1, rec_p0, rec_p1_ref]
    ranked = rank_records(records)
    assert [grade_rank(r.metrics.grade) for r in ranked] == [0, 1, 3, 3]
    assert ranked[0].case_id == "case_01" and ranked[0].sut_name == "onnx-reduce-default"

    summary_path, report_path = write_reports(records, tmp_path / "out", title="Test Report")
    raw_json = summary_path.read_text(encoding="utf-8")
    assert "Infinity" not in raw_json
    parsed = json.loads(raw_json)
    assert parsed["total_records"] == 4
    assert len(parsed["suts"]) == 2
    assert len(parsed["side_by_side"]) == 2

    # Round-trip CaseEvalRecord containing inf cif_hit.
    restored = CaseEvalRecord.from_dict(parsed["ranked_cases"][0])
    assert math.isinf(restored.metrics.cif_hit)
    assert restored.metrics.grade == "P0"

    md = report_path.read_text(encoding="utf-8")
    assert "# Test Report" in md
    assert "## SUT Summary" in md
    assert "## Ranked Cases" in md
    assert "## Side-by-Side SUT Comparison" in md
    assert "`onnx-reduce-default`" in md
    assert "`ref-binary-chop`" in md
    assert "`P0-STUCK-LARGE`" in md

    # Direct build_summary_payload / render_markdown_report sanity check.
    assert build_summary_payload([])["total_records"] == 0
    assert "## SUT Summary" in render_markdown_report([])


def test_evaluate_reduction_run_independent_verification(tmp_path: Path) -> None:
    spec = OracleSpec(
        defect_id="D1_CONV_ODD_TILE",
        target_signature="E_TYPHOON_SIM_CONV_ODD_TILE",
        gate=GatePolicy(),
    )
    spec_path = tmp_path / "oracle_spec.json"
    save_oracle_spec(spec, spec_path)

    # Build valid D1 model (1 node) and clean non-triggering model (1 node).
    rng = np.random.default_rng(1)
    w = numpy_helper.from_array(rng.standard_normal((18, 9, 3, 3)).astype(np.float32) * 0.05, "w")
    bug_graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"], strides=[2, 2], group=2)],
        "bug",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 18, 15, 15])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 18, 7, 7])],
        initializer=[w],
    )
    bug_model = helper.make_model(bug_graph, opset_imports=[helper.make_opsetid("", 17)])
    bug_model.ir_version = 9
    bug_path = tmp_path / "gt.onnx"
    onnx.save(bug_model, str(bug_path))

    clean_graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "clean",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 8, 8])],
    )
    clean_model = helper.make_model(clean_graph, opset_imports=[helper.make_opsetid("", 17)])
    clean_model.ir_version = 9
    clean_path = tmp_path / "clean.onnx"
    onnx.save(clean_model, str(clean_path))

    case = SearchCase(
        case_id="c_verify",
        host_kind="T1_HOMO_STAGE_STACK",
        defect_id="D1_CONV_ODD_TILE",
        seed=0,
        input_model_path=bug_path,
        ground_truth_model_path=bug_path,
        initial_nodes=64,
        ground_truth_nodes=1,
        oracle_spec_path=spec_path,
    )
    trace = [
        _call(1, total_nodes=32, matched=True),
        _call(2, total_nodes=8, matched=True),
        _call(3, total_nodes=1, matched=True),
    ]

    ok_metrics = evaluate_reduction_run(case, trace, bug_path, wall_seconds=0.1)
    assert ok_metrics.reproduced_target is True
    assert ok_metrics.final_nodes == 1
    assert ok_metrics.grade == "GOOD"

    # Passing a non-reproducing artifact must fail independent verification -> P0-UNREPRODUCED.
    bad_metrics = evaluate_reduction_run(case, trace, clean_path, wall_seconds=0.1)
    assert bad_metrics.reproduced_target is False
    assert bad_metrics.grade == "P0"
    assert bad_metrics.sub_grade == "P0-UNREPRODUCED"

    # Missing artifact -> P0-UNREPRODUCED.
    missing_metrics = evaluate_reduction_run(case, trace, tmp_path / "does_not_exist.onnx")
    assert missing_metrics.reproduced_target is False
    assert missing_metrics.final_nodes == 64
    assert missing_metrics.grade == "P0"
