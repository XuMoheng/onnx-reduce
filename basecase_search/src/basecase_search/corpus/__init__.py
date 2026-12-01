"""Model corpus generators, D1..D8 defect cores, obfuscators, and grafting engine."""

from __future__ import annotations

from basecase_search.corpus.defects import DEFECT_IDS, build_defect_core
from basecase_search.corpus.grafting import (
    MIN_HOMOGENEOUS_OP_COUNT,
    build_preset_suite,
    graft_case,
)
from basecase_search.corpus.hosts import HOST_ARCH_IDS, build_industrial_host
from basecase_search.corpus.obfuscators import OBFUSCATOR_IDS, apply_obfuscator
from basecase_search.corpus.stress_topos import STRESS_TOPO_IDS, build_stress_host

__all__ = [
    "DEFECT_IDS",
    "HOST_ARCH_IDS",
    "MIN_HOMOGENEOUS_OP_COUNT",
    "OBFUSCATOR_IDS",
    "STRESS_TOPO_IDS",
    "apply_obfuscator",
    "build_defect_core",
    "build_industrial_host",
    "build_preset_suite",
    "build_stress_host",
    "graft_case",
]
