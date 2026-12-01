"""OracleSpec serialization, validation, and default D1..D8 parameter schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from basecase_search.contracts import GatePolicy, OracleSpec

DEFAULT_DEFECT_SIGNATURES: dict[str, str] = {
    "D1_CONV_ODD_TILE": "E_TYPHOON_SIM_CONV_ODD_TILE",
    "D2_FUSION_SINK_ESCAPE": "E_TYPHOON_SIM_FUSION_L1_OVERFLOW",
    "D3_ASYM_BROADCAST_3OP": "E_TYPHOON_SIM_ASYM_BCAST_3OP",
    "D4_DYNAMIC_RESHAPE_VAL": "E_TYPHOON_SIM_RESHAPE_PRIME_DIM",
    "D5_SPLIT_NONZERO_SLOT": "E_TYPHOON_SIM_SPLIT_ODD_SLOT",
    "D6_QDQ_SCALE_DRIFT": "E_TYPHOON_SIM_QDQ_SCALE_DRIFT",
    "D7_SUBGRAPH_CAPTURE_CRASH": "E_TYPHOON_SIM_SUBGRAPH_CAPTURE",
    "D8_E2E_FP16_ACCUM_OVERFLOW": "E_E2E_NUMERIC_MISMATCH_FP16_ACCUM",
}

DEFAULT_PREDICATE_PARAMS: dict[str, dict[str, Any]] = {
    "D1_CONV_ODD_TILE": {
        "stride": 2,
        "min_group": 2,
        "min_spatial": 13,
        "require_square": True,
        "require_odd_spatial": True,
        "channel_align": 16,
    },
    "D2_FUSION_SINK_ESCAPE": {
        "require_onchip_sink": True,
        "forbid_identity_sink": True,
        "min_channels": 8,
        "min_spatial": 4,
    },
    "D3_ASYM_BROADCAST_3OP": {
        "binary_ops": ["Mul", "Add"],
        "transpose_perm": [0, 2, 1, 3],
        "min_bcast_dim": 4,
    },
    "D4_DYNAMIC_RESHAPE_VAL": {
        "target_prime_dim": 37,
        "min_rank": 2,
        "require_dim_change": True,
    },
    "D5_SPLIT_NONZERO_SLOT": {
        "target_slot": 2,
        "consumer_ops": ["Transpose", "Cast"],
        "require_odd_length": True,
        "min_slot_dim": 3,
    },
    "D6_QDQ_SCALE_DRIFT": {
        "min_scale_ratio": 8.0,
        "require_nonzero_zp": True,
    },
    "D7_SUBGRAPH_CAPTURE_CRASH": {
        "inner_op": "MatMul",
        "min_dim": 17,
        "align": 16,
    },
    "D8_E2E_FP16_ACCUM_OVERFLOW": {
        "reduce_ops": ["ReduceSum", "Softmax"],
        "min_reduce_dim": 33,
        "seed": 0,
        "abs_tol": 0.01,
        "drift_factor": 0.25,
    },
}


def make_default_oracle_spec(
    defect_id: str,
    *,
    gate: GatePolicy | None = None,
    predicate_params: dict[str, Any] | None = None,
    target_signature: str | None = None,
) -> OracleSpec:
    """Create a standard OracleSpec for one of the built-in D1..D8 defects."""
    if defect_id not in DEFAULT_DEFECT_SIGNATURES:
        raise ValueError(f"Unknown defect_id: {defect_id!r}")
    merged_params = dict(DEFAULT_PREDICATE_PARAMS[defect_id])
    if predicate_params:
        merged_params.update(predicate_params)
    return OracleSpec(
        defect_id=defect_id,
        target_signature=target_signature or DEFAULT_DEFECT_SIGNATURES[defect_id],
        gate=gate if gate is not None else GatePolicy(),
        predicate_params=merged_params,
    )


def save_oracle_spec(spec: OracleSpec, path: Path) -> None:
    """Serialize an OracleSpec to JSON on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(spec.to_dict(), indent=2, sort_keys=True) + "\n"
    path.write_text(payload, encoding="utf-8")


def load_oracle_spec(path: Path) -> OracleSpec:
    """Load and validate an OracleSpec from a JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in oracle spec: {path}")
    if "defect_id" not in raw or "target_signature" not in raw:
        raise ValueError(f"Oracle spec missing required keys (defect_id/target_signature): {path}")
    return OracleSpec.from_dict(raw)
