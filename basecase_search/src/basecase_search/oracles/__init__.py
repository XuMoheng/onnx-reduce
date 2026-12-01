"""5-stage simulated hardware compiler oracle and case sanity verification."""

from __future__ import annotations

from basecase_search.oracles.pipeline import (
    CompilerEmulatorOracle,
    OracleResult,
)
from basecase_search.oracles.sanity import verify_search_case
from basecase_search.oracles.spec import (
    DEFAULT_DEFECT_SIGNATURES,
    DEFAULT_PREDICATE_PARAMS,
    load_oracle_spec,
    make_default_oracle_spec,
    save_oracle_spec,
)

__all__ = [
    "DEFAULT_DEFECT_SIGNATURES",
    "DEFAULT_PREDICATE_PARAMS",
    "CompilerEmulatorOracle",
    "OracleResult",
    "load_oracle_spec",
    "make_default_oracle_spec",
    "save_oracle_spec",
    "verify_search_case",
]
