"""Core immutable data contracts and protocols for basecase_search."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

GradeLevel = Literal["P0", "P1", "P2", "GOOD"]


def _parse_float_with_inf(value: Any) -> float:
    if value is None:
        return float("inf")
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"inf", "+inf", "infinity", "+infinity"}:
            return float("inf")
        if lowered in {"-inf", "-infinity"}:
            return float("-inf")
    return float(value)


@dataclass(frozen=True)
class GatePolicy:
    """Configuration for the 5-stage compiler emulator gates and passes."""

    forbid_non_float_quant_io: bool = True
    forbid_scalar_or_unknown_io: bool = True
    exempt_input_names: tuple[str, ...] = ()
    exempt_output_names: tuple[str, ...] = ()
    enable_dce: bool = True
    enable_const_fold: bool = True
    max_const_fold_elements: int = 4096
    enable_escape_inhibition: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "forbid_non_float_quant_io": self.forbid_non_float_quant_io,
            "forbid_scalar_or_unknown_io": self.forbid_scalar_or_unknown_io,
            "exempt_input_names": list(self.exempt_input_names),
            "exempt_output_names": list(self.exempt_output_names),
            "enable_dce": self.enable_dce,
            "enable_const_fold": self.enable_const_fold,
            "max_const_fold_elements": self.max_const_fold_elements,
            "enable_escape_inhibition": self.enable_escape_inhibition,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GatePolicy:
        return cls(
            forbid_non_float_quant_io=bool(data.get("forbid_non_float_quant_io", True)),
            forbid_scalar_or_unknown_io=bool(data.get("forbid_scalar_or_unknown_io", True)),
            exempt_input_names=tuple(str(x) for x in data.get("exempt_input_names", ())),
            exempt_output_names=tuple(str(x) for x in data.get("exempt_output_names", ())),
            enable_dce=bool(data.get("enable_dce", True)),
            enable_const_fold=bool(data.get("enable_const_fold", True)),
            max_const_fold_elements=int(data.get("max_const_fold_elements", 4096)),
            enable_escape_inhibition=bool(data.get("enable_escape_inhibition", True)),
        )


@dataclass(frozen=True)
class OracleSpec:
    """Serializable specification for a simulated compiler defect oracle."""

    defect_id: str
    target_signature: str
    signature_regex: str = r"onnx-reduce-target:\s*([A-Za-z0-9_:-]+)"
    gate: GatePolicy = field(default_factory=GatePolicy)
    predicate_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "defect_id": self.defect_id,
            "target_signature": self.target_signature,
            "signature_regex": self.signature_regex,
            "gate": self.gate.to_dict(),
            "predicate_params": dict(self.predicate_params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OracleSpec:
        raw_gate = data.get("gate")
        gate = GatePolicy.from_dict(raw_gate) if isinstance(raw_gate, Mapping) else GatePolicy()
        raw_params = data.get("predicate_params", {})
        params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
        return cls(
            defect_id=str(data["defect_id"]),
            target_signature=str(data["target_signature"]),
            signature_regex=str(
                data.get("signature_regex", r"onnx-reduce-target:\s*([A-Za-z0-9_:-]+)")
            ),
            gate=gate,
            predicate_params=params,
        )


@dataclass(frozen=True)
class SearchCase:
    """A self-contained benchmark or hunted reduction case with verified ground truth."""

    case_id: str
    host_kind: str
    defect_id: str
    seed: int
    input_model_path: Path
    ground_truth_model_path: Path
    initial_nodes: int
    ground_truth_nodes: int
    oracle_spec_path: Path
    applied_obfuscations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "host_kind": self.host_kind,
            "defect_id": self.defect_id,
            "seed": self.seed,
            "input_model_path": str(self.input_model_path),
            "ground_truth_model_path": str(self.ground_truth_model_path),
            "initial_nodes": self.initial_nodes,
            "ground_truth_nodes": self.ground_truth_nodes,
            "oracle_spec_path": str(self.oracle_spec_path),
            "applied_obfuscations": list(self.applied_obfuscations),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SearchCase:
        return cls(
            case_id=str(data["case_id"]),
            host_kind=str(data["host_kind"]),
            defect_id=str(data["defect_id"]),
            seed=int(data["seed"]),
            input_model_path=Path(str(data["input_model_path"])),
            ground_truth_model_path=Path(str(data["ground_truth_model_path"])),
            initial_nodes=int(data["initial_nodes"]),
            ground_truth_nodes=int(data["ground_truth_nodes"]),
            oracle_spec_path=Path(str(data["oracle_spec_path"])),
            applied_obfuscations=tuple(str(x) for x in data.get("applied_obfuscations", ())),
        )


@dataclass(frozen=True)
class EvaluationMetrics:
    """Quantitative reduction quality, call efficiency, and diagnostic ratios."""

    initial_nodes: int
    ground_truth_nodes: int
    final_nodes: int
    reproduced_target: bool
    baseline_steps_b: int
    total_calls: int
    calls_to_le5: int | None
    calls_to_gt: int | None
    cif_hit: float
    cif_tail: float
    aurc_4b: float
    micro_step_ratio: float
    signature_drift_ratio: float
    duplicate_candidate_ratio: float
    wall_seconds: float
    oracle_seconds: float
    grade: GradeLevel
    sub_grade: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_nodes": self.initial_nodes,
            "ground_truth_nodes": self.ground_truth_nodes,
            "final_nodes": self.final_nodes,
            "reproduced_target": self.reproduced_target,
            "baseline_steps_b": self.baseline_steps_b,
            "total_calls": self.total_calls,
            "calls_to_le5": self.calls_to_le5,
            "calls_to_gt": self.calls_to_gt,
            "cif_hit": self.cif_hit,
            "cif_tail": self.cif_tail,
            "aurc_4b": self.aurc_4b,
            "micro_step_ratio": self.micro_step_ratio,
            "signature_drift_ratio": self.signature_drift_ratio,
            "duplicate_candidate_ratio": self.duplicate_candidate_ratio,
            "wall_seconds": self.wall_seconds,
            "oracle_seconds": self.oracle_seconds,
            "grade": self.grade,
            "sub_grade": self.sub_grade,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluationMetrics:
        grade_raw = str(data["grade"])
        if grade_raw not in {"P0", "P1", "P2", "GOOD"}:
            raise ValueError(f"Invalid grade level: {grade_raw!r}")
        grade: GradeLevel = grade_raw  # type: ignore[assignment]
        calls_to_le5 = data.get("calls_to_le5")
        calls_to_gt = data.get("calls_to_gt")
        return cls(
            initial_nodes=int(data["initial_nodes"]),
            ground_truth_nodes=int(data["ground_truth_nodes"]),
            final_nodes=int(data["final_nodes"]),
            reproduced_target=bool(data["reproduced_target"]),
            baseline_steps_b=int(data["baseline_steps_b"]),
            total_calls=int(data["total_calls"]),
            calls_to_le5=int(calls_to_le5) if calls_to_le5 is not None else None,
            calls_to_gt=int(calls_to_gt) if calls_to_gt is not None else None,
            cif_hit=_parse_float_with_inf(data["cif_hit"]),
            cif_tail=_parse_float_with_inf(data["cif_tail"]),
            aurc_4b=float(data["aurc_4b"]),
            micro_step_ratio=float(data["micro_step_ratio"]),
            signature_drift_ratio=float(data["signature_drift_ratio"]),
            duplicate_candidate_ratio=float(data["duplicate_candidate_ratio"]),
            wall_seconds=float(data["wall_seconds"]),
            oracle_seconds=float(data["oracle_seconds"]),
            grade=grade,
            sub_grade=str(data["sub_grade"]),
        )


class ReducerSUT(Protocol):
    """Black-box system-under-test interface for ONNX reducers."""

    name: str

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
    ) -> int: ...
