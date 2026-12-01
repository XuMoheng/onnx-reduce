"""Host shell binary-search distiller and self-contained ``vault/`` bundle exporter."""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from basecase_search.contracts import EvaluationMetrics, GradeLevel, ReducerSUT, SearchCase
from basecase_search.corpus.grafting import graft_case
from basecase_search.eval.grader import compute_pain_score
from basecase_search.hunter.ablation import run_sut_on_case
from basecase_search.oracles.spec import load_oracle_spec
from basecase_search.runner.proxy import export_trace_jsonl
from basecase_search.runner.sut_onnx_reduce import ONNX_REDUCE_PRESETS


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass(frozen=True)
class DistillationResult:
    """Result of binary-searching down the host shell size while keeping a bad-case grade."""

    case: SearchCase
    metrics: EvaluationMetrics
    reduced_model_path: Path
    db_path: Path
    original_nodes: int
    distilled_nodes: int
    steps: tuple[dict[str, Any], ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "original_nodes": self.original_nodes,
                "distilled_nodes": self.distilled_nodes,
                "node_reduction": max(0, self.original_nodes - self.distilled_nodes),
                "steps_tried": len(self.steps),
                "steps": list(self.steps),
            }
        )


def distill_case_shell(
    *,
    case: SearchCase,
    baseline_metrics: EvaluationMetrics,
    baseline_reduced_path: Path,
    baseline_db_path: Path,
    sut: ReducerSUT,
    work_dir: Path,
    initial_scale_nodes: int,
    depth_ratio: float = 0.55,
    obfuscations: Sequence[str] = (),
    min_scale_nodes: int = 60,
    max_calls: int = 250,
    max_steps: int = 5,
    target_grades: Sequence[GradeLevel] = ("P0", "P1"),
    persistent_worker: bool = True,
    time_budget_seconds: float = 120.0,
    python_exe: Path | None = None,
) -> DistillationResult:
    """Binary-search ``scale_nodes`` downward to find a compact host shell preserving P0/P1."""
    distill_dir = Path(work_dir)
    distill_dir.mkdir(parents=True, exist_ok=True)

    best_case = case
    best_metrics = baseline_metrics
    best_reduced = baseline_reduced_path
    best_db = baseline_db_path
    original_nodes = case.initial_nodes
    target_grade_set = set(target_grades)
    steps: list[dict[str, Any]] = []

    lo = max(40, int(min_scale_nodes))
    hi = max(lo, int(initial_scale_nodes))
    if hi <= lo + 15 or baseline_metrics.grade not in target_grade_set:
        return DistillationResult(
            case=best_case,
            metrics=best_metrics,
            reduced_model_path=best_reduced,
            db_path=best_db,
            original_nodes=original_nodes,
            distilled_nodes=best_case.initial_nodes,
            steps=tuple(steps),
        )

    tried_scales: set[int] = {hi}
    for step_idx in range(1, max_steps + 1):
        if hi - lo < 20:
            break
        mid = (lo + hi) // 2
        if mid in tried_scales:
            break
        tried_scales.add(mid)

        step_dir = distill_dir / f"step_{step_idx:02d}_n{mid}"
        case_out_dir = step_dir / "case"
        try:
            cand_case = graft_case(
                case_id=f"{case.case_id}_d{mid}",
                host_kind=case.host_kind,
                defect_id=case.defect_id,
                out_dir=case_out_dir,
                scale_nodes=mid,
                depth_ratio=depth_ratio,
                obfuscations=tuple(obfuscations),
                seed=case.seed,
            )
        except Exception as exc:
            steps.append(
                {
                    "step": step_idx,
                    "scale_nodes": mid,
                    "status": "graft_failed",
                    "error": str(exc),
                }
            )
            lo = mid + 1
            continue

        if cand_case.initial_nodes >= best_case.initial_nodes:
            steps.append(
                {
                    "step": step_idx,
                    "scale_nodes": mid,
                    "initial_nodes": cand_case.initial_nodes,
                    "status": "not_smaller",
                }
            )
            hi = mid - 1
            continue

        cand_metrics, cand_reduced, cand_db = run_sut_on_case(
            case=cand_case,
            sut=sut,
            work_dir=step_dir / "run",
            max_calls=max_calls,
            persistent_worker=persistent_worker,
            time_budget_seconds=time_budget_seconds,
            python_exe=python_exe,
        )
        preserved = cand_metrics.grade in target_grade_set
        steps.append(
            {
                "step": step_idx,
                "scale_nodes": mid,
                "initial_nodes": cand_case.initial_nodes,
                "final_nodes": cand_metrics.final_nodes,
                "grade": cand_metrics.grade,
                "sub_grade": cand_metrics.sub_grade,
                "total_calls": cand_metrics.total_calls,
                "preserved": preserved,
            }
        )
        if preserved:
            best_case = cand_case
            best_metrics = cand_metrics
            best_reduced = cand_reduced
            best_db = cand_db
            hi = mid - 1
        else:
            lo = mid + 1

    return DistillationResult(
        case=best_case,
        metrics=best_metrics,
        reduced_model_path=best_reduced,
        db_path=best_db,
        original_nodes=original_nodes,
        distilled_nodes=best_case.initial_nodes,
        steps=tuple(steps),
    )


def _render_repro_script(
    *,
    sut_name: str,
    signature_regex: str,
    max_calls: int,
    persistent_worker: bool,
) -> str:
    preset_flags = ONNX_REDUCE_PRESETS.get(sut_name, ("--cleanup-rejected-candidates",))
    extra_flags = " ".join(shlex.quote(flag) for flag in preset_flags)
    worker_proxy_flag = "--worker" if persistent_worker else ""
    worker_sut_flag = "--persistent-worker" if persistent_worker else ""
    quoted_regex = shlex.quote(signature_regex)
    hard_cap = max(int(max_calls) + 20, int(int(max_calls) * 1.1) + 5)

    return f"""#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
DEV_ROOT="${{DEV_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}}"
if [[ ! -f "$DEV_ROOT/src/onnx_reduce/cli.py" ]]; then
  DEV_ROOT="/home/weifenfc/ms02u/hw/onnx-reduce/dev"
fi

PYTHON_BIN="${{PYTHON_BIN:-$DEV_ROOT/.venv/bin/python}}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

export PYTHONPATH="$DEV_ROOT/src:$DEV_ROOT/basecase_search/src${{PYTHONPATH:+:$PYTHONPATH}}"

REPRO_OUT="${{1:-$SCRIPT_DIR/repro_run}}"
mkdir -p "$REPRO_OUT"
rm -f "$REPRO_OUT/proxy.sqlite" "$REPRO_OUT/proxy.sqlite-wal" "$REPRO_OUT/proxy.sqlite-shm"

PROXY_SCRIPT="$DEV_ROOT/basecase_search/src/basecase_search/runner/proxy.py"
TEST_CMD="$PYTHON_BIN $PROXY_SCRIPT --session-db $REPRO_OUT/proxy.sqlite --oracle-spec $SCRIPT_DIR/oracle_spec.json --hard-max-calls {hard_cap} {worker_proxy_flag}"

echo "[repro] Running {sut_name} on $SCRIPT_DIR/input.onnx ..."
"$PYTHON_BIN" -m onnx_reduce.cli \\
  "$SCRIPT_DIR/input.onnx" \\
  --test "$TEST_CMD" \\
  -o "$REPRO_OUT/reduced.onnx" \\
  --work-dir "$REPRO_OUT/sut_work" \\
  --report "$REPRO_OUT/onnx_reduce_report.json" \\
  --max-candidate-check-calls {int(max_calls)} \\
  --signature-regex {quoted_regex} \\
  {worker_sut_flag} \\
  {extra_flags}

echo "[repro] Finished. Output: $REPRO_OUT/reduced.onnx"
"""


def export_vault_bundle(
    *,
    vault_dir: Path,
    bundle_id: str,
    case: SearchCase,
    sut_name: str,
    metrics: EvaluationMetrics,
    reduced_model_path: Path | None,
    db_path: Path | None,
    ablation_report: dict[str, object] | None = None,
    distillation_summary: dict[str, Any] | None = None,
    max_calls: int = 250,
    persistent_worker: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Export a self-contained Bad-Case Bundle into ``vault_dir / bundle_id``."""
    bundle_dir = Path(vault_dir) / bundle_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    dst_input = bundle_dir / "input.onnx"
    dst_gt = bundle_dir / "ground_truth.onnx"
    dst_spec = bundle_dir / "oracle_spec.json"
    dst_reduced = bundle_dir / "sut_reduced.onnx"
    dst_trace = bundle_dir / "trace.jsonl"
    dst_manifest = bundle_dir / "manifest.json"
    dst_repro = bundle_dir / "repro.sh"

    if case.input_model_path.resolve() != dst_input.resolve():
        shutil.copy2(case.input_model_path, dst_input)
    if case.ground_truth_model_path.resolve() != dst_gt.resolve():
        shutil.copy2(case.ground_truth_model_path, dst_gt)
    if case.oracle_spec_path.resolve() != dst_spec.resolve():
        shutil.copy2(case.oracle_spec_path, dst_spec)

    has_reduced = False
    if reduced_model_path is not None and Path(reduced_model_path).is_file():
        if Path(reduced_model_path).resolve() != dst_reduced.resolve():
            shutil.copy2(reduced_model_path, dst_reduced)
        has_reduced = True

    if db_path is not None and Path(db_path).is_file():
        if Path(db_path).suffix == ".jsonl":
            if Path(db_path).resolve() != dst_trace.resolve():
                shutil.copy2(db_path, dst_trace)
        else:
            export_trace_jsonl(Path(db_path), dst_trace)
    elif not dst_trace.exists():
        dst_trace.write_text("", encoding="utf-8")

    spec = load_oracle_spec(dst_spec)
    repro_script = _render_repro_script(
        sut_name=sut_name,
        signature_regex=spec.signature_regex,
        max_calls=max_calls,
        persistent_worker=persistent_worker,
    )
    dst_repro.write_text(repro_script, encoding="utf-8")
    os.chmod(dst_repro, 0o755)

    primary_cause = None
    causes: list[str] = []
    if isinstance(ablation_report, dict):
        raw_primary = ablation_report.get("primary_cause")
        primary_cause = str(raw_primary) if raw_primary is not None else None
        raw_causes = ablation_report.get("causes", [])
        if isinstance(raw_causes, list):
            causes = [str(c) for c in raw_causes]

    bundle_case = SearchCase(
        case_id=bundle_id,
        host_kind=case.host_kind,
        defect_id=case.defect_id,
        seed=case.seed,
        input_model_path=dst_input.resolve(),
        ground_truth_model_path=dst_gt.resolve(),
        initial_nodes=case.initial_nodes,
        ground_truth_nodes=case.ground_truth_nodes,
        oracle_spec_path=dst_spec.resolve(),
        applied_obfuscations=case.applied_obfuscations,
    )

    manifest = _json_safe(
        {
            "bundle_id": bundle_id,
            "sut_name": sut_name,
            "grade": metrics.grade,
            "sub_grade": metrics.sub_grade,
            "pain_score": round(compute_pain_score(metrics), 3),
            "primary_cause": primary_cause,
            "causes": causes,
            "case": bundle_case.to_dict(),
            "metrics": metrics.to_dict(),
            "has_sut_reduced": has_reduced,
            "files": {
                "input": "input.onnx",
                "ground_truth": "ground_truth.onnx",
                "oracle_spec": "oracle_spec.json",
                "sut_reduced": "sut_reduced.onnx" if has_reduced else None,
                "trace": "trace.jsonl",
                "repro": "repro.sh",
            },
            "distillation": distillation_summary,
            "ablation": ablation_report,
            "extra": extra_metadata or {},
        }
    )
    dst_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return bundle_dir
