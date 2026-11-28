"""Original pass order and restart-on-accept search policy."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from onnx_reduce.edits import Candidate
from onnx_reduce.passes.base import ReductionPass
from onnx_reduce.passes.rewrite import bypass_cursor_hint
from onnx_reduce.performance import measured, timed_candidates
from onnx_reduce.search.state import SearchState
from onnx_reduce.search.types import ScheduledAttempt
from onnx_reduce.types import ModelAdapter


class LegacyScheduler:
    """Deterministic pass order with in-place continuation until a clean full sweep."""

    name = "legacy"
    stop_reason = "fixed_point"
    allows_check_lookahead = True

    def __init__(self, passes: Sequence[ReductionPass], model: ModelAdapter):
        self._state = SearchState(passes, model)
        self._pass_index = 0
        self._clean_passes = 0
        self._iterator: Iterator[Candidate] | None = None
        self._current_model = model
        self._bypass_hint: tuple[int, int | None] | None = None
        self._using_hint = False

    @measured("scheduler")
    def next_attempt(self, model: ModelAdapter) -> ScheduledAttempt | None:
        self._current_model = model
        pass_count = len(self._state.passes)
        while self._clean_passes < pass_count:
            if self._iterator is None:
                reduction_pass = self._state.passes[self._pass_index]
                if self._bypass_hint is not None and hasattr(
                    reduction_pass, "generate_from_cursor"
                ):
                    size, anchor_id = self._bypass_hint
                    self._bypass_hint = None
                    self._using_hint = True
                    self._iterator = iter(
                        reduction_pass.generate_from_cursor(model, size, anchor_id)
                    )
                else:
                    self._using_hint = False
                    self._iterator = iter(timed_candidates(reduction_pass, model))
            try:
                candidate = next(self._iterator)
            except StopIteration:
                self._iterator = None
                if self._using_hint:
                    self._using_hint = False
                    continue
                self._clean_passes += 1
                self._pass_index = (self._pass_index + 1) % pass_count
                continue
            return self._state.attempt(candidate, self._pass_index)
        self._state.complete()
        return None

    @measured("scheduler")
    def observe(self, attempt, feedback, accepted_model=None) -> None:
        self._state.record(attempt, feedback)
        if accepted_model is not None:
            self._bypass_hint = bypass_cursor_hint(self._current_model, accepted_model, attempt)
            self._current_model = accepted_model
            self._state.accept(accepted_model)
            self._pass_index = attempt.pass_index
            self._clean_passes = 0
            self._iterator = None
            self._using_hint = False

    def coverage(self):
        return self._state.coverage()

    def to_dict(self):
        return self._state.to_dict(self.name, self.coverage())
