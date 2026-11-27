"""Classify test commands using conventional pass/fail exit codes.

Exit code zero means the test passed and the failure is absent. Ordinary
nonzero exits and compiler crashes mean the failure is still present;
configured inconclusive exit codes are handled separately.
"""

from __future__ import annotations

import math
import shlex
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

FAILURE_CHECK_CONTRACT = "nonzero-failure-v1"


class FailureCheckResult(Enum):
    INTERESTING = "interesting"
    NOT_INTERESTING = "not_interesting"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class FailureCheckConfig:
    command: tuple[str, ...]
    timeout_seconds: float = 60.0
    crash_is_interesting: bool = True
    timeout_is_interesting: bool = False
    inconclusive_exit_codes: frozenset[int] = field(default_factory=lambda: frozenset({125}))
    persistent_worker: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.command, str):
            raise ValueError(
                "command must be an argv sequence; use make_failure_check_config for shell quoting"
            )
        command = tuple(self.command)
        if (
            not command
            or not command[0]
            or any(not isinstance(part, str) or "\0" in part for part in command)
        ):
            raise ValueError(
                "the interestingness test command must contain a valid executable and argv"
            )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout must be finite and greater than zero")
        inconclusive_exit_codes = frozenset(self.inconclusive_exit_codes)
        if any(type(code) is not int or not 1 <= code <= 255 for code in inconclusive_exit_codes):
            raise ValueError("inconclusive exit codes must be integers from 1 to 255")
        object.__setattr__(self, "command", command)
        object.__setattr__(self, "inconclusive_exit_codes", inconclusive_exit_codes)


def make_failure_check_config(
    command: str | Iterable[str],
    *,
    timeout_seconds: float,
    crash_is_interesting: bool,
    timeout_is_interesting: bool,
    inconclusive_exit_codes: Iterable[int] = (125,),
    persistent_worker: bool = False,
) -> FailureCheckConfig:
    """Build a failure check configuration from command arguments."""

    if isinstance(command, str):
        parts: tuple[str, ...] = tuple(shlex.split(command))
    else:
        parts = tuple(command)
    return FailureCheckConfig(
        command=parts,
        timeout_seconds=timeout_seconds,
        crash_is_interesting=crash_is_interesting,
        timeout_is_interesting=timeout_is_interesting,
        inconclusive_exit_codes=frozenset(inconclusive_exit_codes),
        persistent_worker=persistent_worker,
    )


def classify_return_code(code: int, failure_check_config: FailureCheckConfig) -> FailureCheckResult:
    """Map a child process return code to the public outcome vocabulary."""

    if code == 0:
        return FailureCheckResult.NOT_INTERESTING
    if code < 0:
        if failure_check_config.crash_is_interesting:
            return FailureCheckResult.INTERESTING
        return FailureCheckResult.NOT_INTERESTING
    if code in failure_check_config.inconclusive_exit_codes:
        return FailureCheckResult.INCONCLUSIVE
    return FailureCheckResult.INTERESTING
