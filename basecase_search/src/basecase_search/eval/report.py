"""JSON summary and Markdown comparison report generator for basecase_search."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from basecase_search.contracts import EvaluationMetrics
from basecase_search.eval.grader import compute_pain_score, grade_rank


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
    return value


def _fmt_float(value: float, digits: int = 2) -> str:
    if math.isinf(value):
        return "INF"
    if math.isnan(value):
        return "NaN"
    return f"{value:.{digits}f}"


@dataclass(frozen=True)
class CaseEvalRecord:
    """Single evaluated (case, SUT) pair with computed metrics and PainScore."""

    case_id: str
    host_kind: str
    defect_id: str
    sut_name: str
    metrics: EvaluationMetrics
    pain_score: float
    applied_obfuscations: tuple[str, ...] = ()
    notes: str = ""

    @classmethod
    def from_metrics(
        cls,
        *,
        case_id: str,
        host_kind: str,
        defect_id: str,
        sut_name: str,
        metrics: EvaluationMetrics,
        applied_obfuscations: Sequence[str] = (),
        notes: str = "",
    ) -> CaseEvalRecord:
        return cls(
            case_id=case_id,
            host_kind=host_kind,
            defect_id=defect_id,
            sut_name=sut_name,
            metrics=metrics,
            pain_score=compute_pain_score(metrics),
            applied_obfuscations=tuple(applied_obfuscations),
            notes=notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "case_id": self.case_id,
                "host_kind": self.host_kind,
                "defect_id": self.defect_id,
                "sut_name": self.sut_name,
                "pain_score": self.pain_score,
                "applied_obfuscations": list(self.applied_obfuscations),
                "notes": self.notes,
                "metrics": self.metrics.to_dict(),
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CaseEvalRecord:
        metrics = EvaluationMetrics.from_dict(data["metrics"])
        return cls(
            case_id=str(data["case_id"]),
            host_kind=str(data["host_kind"]),
            defect_id=str(data["defect_id"]),
            sut_name=str(data["sut_name"]),
            metrics=metrics,
            pain_score=float(data.get("pain_score", compute_pain_score(metrics))),
            applied_obfuscations=tuple(str(x) for x in data.get("applied_obfuscations", ())),
            notes=str(data.get("notes", "")),
        )


def rank_records(records: Sequence[CaseEvalRecord]) -> list[CaseEvalRecord]:
    """Sort records worst-first by ``(grade_rank, -pain_score, case_id, sut_name)``."""
    return sorted(
        records,
        key=lambda rec: (
            grade_rank(rec.metrics.grade),
            -rec.pain_score,
            rec.case_id,
            rec.sut_name,
        ),
    )


def _summarize_sut(sut_name: str, sut_records: Sequence[CaseEvalRecord]) -> dict[str, Any]:
    total = len(sut_records)
    grade_counts = {"P0": 0, "P1": 0, "P2": 0, "GOOD": 0}
    le5_hits = 0
    finite_cifs: list[float] = []
    aurcs: list[float] = []
    pains: list[float] = []
    total_calls = 0
    total_wall = 0.0

    for rec in sut_records:
        m = rec.metrics
        grade_counts[m.grade] += 1
        if m.reproduced_target and m.final_nodes <= 5:
            le5_hits += 1
        if math.isfinite(m.cif_hit):
            finite_cifs.append(m.cif_hit)
        aurcs.append(m.aurc_4b)
        pains.append(rec.pain_score)
        total_calls += m.total_calls
        total_wall += m.wall_seconds

    return {
        "sut_name": sut_name,
        "cases": total,
        "grades": grade_counts,
        "le5_pass_count": le5_hits,
        "le5_pass_rate": (le5_hits / total) if total > 0 else 0.0,
        "median_cif_hit": statistics.median(finite_cifs) if finite_cifs else None,
        "mean_cif_hit": statistics.fmean(finite_cifs) if finite_cifs else None,
        "mean_aurc_4b": statistics.fmean(aurcs) if aurcs else 0.0,
        "mean_pain_score": statistics.fmean(pains) if pains else 0.0,
        "max_pain_score": max(pains) if pains else 0.0,
        "total_calls": total_calls,
        "total_wall_seconds": total_wall,
    }


def build_summary_payload(records: Sequence[CaseEvalRecord]) -> dict[str, Any]:
    """Build a strict-JSON-safe summary dictionary aggregating all evaluated records."""
    ranked = rank_records(records)
    by_sut: dict[str, list[CaseEvalRecord]] = defaultdict(list)
    by_case: dict[str, dict[str, CaseEvalRecord]] = defaultdict(dict)
    sut_order: list[str] = []

    for rec in records:
        if rec.sut_name not in by_sut:
            sut_order.append(rec.sut_name)
        by_sut[rec.sut_name].append(rec)
        by_case[rec.case_id][rec.sut_name] = rec

    sut_summaries = [_summarize_sut(sut, by_sut[sut]) for sut in sut_order]

    side_by_side: list[dict[str, Any]] = []
    if len(sut_order) >= 2:
        case_order = sorted(
            by_case.keys(),
            key=lambda cid: (
                min(grade_rank(r.metrics.grade) for r in by_case[cid].values()),
                -max(r.pain_score for r in by_case[cid].values()),
                cid,
            ),
        )
        for cid in case_order:
            per_sut = by_case[cid]
            first = next(iter(per_sut.values()))
            row: dict[str, Any] = {
                "case_id": cid,
                "host_kind": first.host_kind,
                "defect_id": first.defect_id,
                "initial_nodes": first.metrics.initial_nodes,
                "ground_truth_nodes": first.metrics.ground_truth_nodes,
                "baseline_steps_b": first.metrics.baseline_steps_b,
                "suts": {
                    sut: {
                        "final_nodes": per_sut[sut].metrics.final_nodes,
                        "reproduced_target": per_sut[sut].metrics.reproduced_target,
                        "calls_to_le5": per_sut[sut].metrics.calls_to_le5,
                        "total_calls": per_sut[sut].metrics.total_calls,
                        "cif_hit": per_sut[sut].metrics.cif_hit,
                        "grade": per_sut[sut].metrics.grade,
                        "sub_grade": per_sut[sut].metrics.sub_grade,
                        "pain_score": per_sut[sut].pain_score,
                    }
                    for sut in sut_order
                    if sut in per_sut
                },
            }
            side_by_side.append(row)

    return _json_safe(
        {
            "total_records": len(records),
            "suts": sut_summaries,
            "ranked_cases": [rec.to_dict() for rec in ranked],
            "side_by_side": side_by_side,
        }
    )


def render_markdown_report(
    records: Sequence[CaseEvalRecord],
    *,
    title: str = "basecase_search Evaluation Report",
) -> str:
    """Render a Markdown report with SUT summary, worst-first ranking, and SUT comparison."""
    payload = build_summary_payload(records)
    ranked = rank_records(records)
    lines: list[str] = [f"# {title}", ""]

    # 1. Per-SUT Executive Summary
    lines.append("## SUT Summary")
    lines.append("")
    lines.append(
        "| SUT | Cases | P0 | P1 | P2 | GOOD | <=5 Rate | Med CIF_hit | Mean AURC_4B | "
        "Mean Pain | Max Pain | Total Calls | Wall (s) |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: |"
    )
    for sut in payload["suts"]:
        grades = sut["grades"]
        med_cif = (
            _fmt_float(float(sut["median_cif_hit"]), 2)
            if sut["median_cif_hit"] is not None
            else "INF"
        )
        lines.append(
            f"| `{sut['sut_name']}` | {sut['cases']} | {grades['P0']} | {grades['P1']} | "
            f"{grades['P2']} | {grades['GOOD']} | {sut['le5_pass_rate'] * 100:.1f}% | "
            f"{med_cif} | {sut['mean_aurc_4b']:.3f} | {sut['mean_pain_score']:.1f} | "
            f"{sut['max_pain_score']:.1f} | {sut['total_calls']} | "
            f"{sut['total_wall_seconds']:.2f} |"
        )
    lines.append("")

    # 2. Worst-First Ranked Case Table
    lines.append("## Ranked Cases (Worst Grade / Highest PainScore First)")
    lines.append("")
    lines.append(
        "| Case ID | SUT | Host | Defect | V0 | V* | V_final | Repro | B | K<=5 | Total | "
        "CIF_hit | CIF_tail | AURC_4B | Micro% | Drift% | Dupe% | Pain | Grade |"
    )
    lines.append(
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
    )
    for rec in ranked:
        m = rec.metrics
        k_le5 = str(m.calls_to_le5) if m.calls_to_le5 is not None else "INF"
        repro = "Y" if m.reproduced_target else "N"
        lines.append(
            f"| `{rec.case_id}` | `{rec.sut_name}` | `{rec.host_kind}` | `{rec.defect_id}` | "
            f"{m.initial_nodes} | {m.ground_truth_nodes} | {m.final_nodes} | {repro} | "
            f"{m.baseline_steps_b} | {k_le5} | {m.total_calls} | {_fmt_float(m.cif_hit)} | "
            f"{_fmt_float(m.cif_tail)} | {m.aurc_4b:.3f} | {m.micro_step_ratio * 100:.1f}% | "
            f"{m.signature_drift_ratio * 100:.1f}% | {m.duplicate_candidate_ratio * 100:.1f}% | "
            f"{rec.pain_score:.1f} | `{m.sub_grade}` |"
        )
    lines.append("")

    # 3. Side-by-Side SUT Comparison (if >= 2 SUTs)
    sut_names = [str(s["sut_name"]) for s in payload["suts"]]
    if len(sut_names) >= 2 and payload["side_by_side"]:
        lines.append("## Side-by-Side SUT Comparison")
        lines.append("")
        header = ["Case ID", "V0", "V*", "B"]
        align = [":---", "---:", "---:", "---:"]
        for sut_name in sut_names:
            header.append(f"{sut_name} (V_fin / K<=5 / Tot / CIF / Grade)")
            align.append(":---")
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(align) + " |")
        for row in payload["side_by_side"]:
            cells = [
                f"`{row['case_id']}`",
                str(row["initial_nodes"]),
                str(row["ground_truth_nodes"]),
                str(row["baseline_steps_b"]),
            ]
            for sut_name in sut_names:
                info = row["suts"].get(sut_name)
                if info is None:
                    cells.append("-")
                else:
                    k_str = str(info["calls_to_le5"]) if info["calls_to_le5"] is not None else "INF"
                    cif_raw = info["cif_hit"]
                    cif_str = "INF" if cif_raw in ("inf", None) else _fmt_float(float(cif_raw), 2)
                    cells.append(
                        f"V={info['final_nodes']} / K={k_str} / T={info['total_calls']} / "
                        f"CIF={cif_str} / `{info['grade']}`"
                    )
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    return "\n".join(lines)


def write_reports(
    records: Sequence[CaseEvalRecord],
    out_dir: Path,
    *,
    title: str = "basecase_search Evaluation Report",
) -> tuple[Path, Path]:
    """Write ``summary.json`` and ``report.md`` into ``out_dir`` and return their paths."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    summary_path = target_dir / "summary.json"
    report_path = target_dir / "report.md"

    payload = build_summary_payload(records)
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report_md = render_markdown_report(records, title=title)
    report_path.write_text(report_md, encoding="utf-8")
    return summary_path, report_path
