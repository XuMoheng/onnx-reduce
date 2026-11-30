"""Fair pass rotation and bounded progress tracking for staged search."""

from collections import deque


class PassRotation:
    def __init__(self):
        self.turn_pass = 0
        self.turn_used = 0
        self.turn_budget = None
        self.pass_history = {}
        self.pass_inconclusive = {}
        self.pass_failures = {}
        self.pass_total_rejections = {}
        self.pass_states = {}

    def quantum(self, index, quantum):
        history = self.pass_history.get(index, ())
        # Deterministic success/inconclusive feedback, never wall-clock timings.
        # Productive passes get up to 2x; high-inconclusive zero-accept passes throttle down.
        if len(history) >= 8 and sum(history) * 4 >= len(history):
            return quantum * 2
        inconclusive = self.pass_inconclusive.get(index, ())
        if (
            len(inconclusive) >= 4
            and not any(history)
            and sum(inconclusive) * 2 >= len(inconclusive)
        ):
            return max(1, quantum // 4)
        if len(history) >= 12 and not any(history):
            return max(2, quantum // 2)
        return quantum

    def _is_plateau(self, key, limit) -> bool:
        if limit == 0:
            return True
        return (
            self.pass_failures.get(key, 0) >= limit
            or self.pass_total_rejections.get(key, 0) >= limit * 8
        )

    def observe(self, attempt, feedback, pass_count, quantum):
        if attempt.stage == "cleanup":
            return
        if self.turn_pass != attempt.pass_index:
            self.turn_used = 0
            self.turn_budget = None
        if self.turn_budget is None:
            self.turn_budget = self.quantum(attempt.pass_index, quantum)
        is_effective = feedback.cache_source is None and feedback.status in {
            "accepted",
            "not_interesting",
            "inconclusive",
        }
        if is_effective:
            self.pass_history.setdefault(attempt.pass_index, deque(maxlen=16)).append(
                feedback.status == "accepted"
            )
            self.pass_inconclusive.setdefault(attempt.pass_index, deque(maxlen=16)).append(
                feedback.status == "inconclusive"
            )
        self.turn_pass = attempt.pass_index
        self.turn_used += 1
        if self.turn_used >= self.turn_budget:
            self.turn_pass = (attempt.pass_index + 1) % max(1, pass_count)
            self.turn_used = 0
            self.turn_budget = None
        if feedback.status != "accepted":
            key = (attempt.stage, attempt.pass_index)
            self.pass_total_rejections[key] = self.pass_total_rejections.get(key, 0) + 1
            if is_effective:
                self.pass_failures[key] = self.pass_failures.get(key, 0) + 1

    def accepted(self, *, pass_index: int | None = None, turn_budget: int | None = None):
        self.pass_failures.clear()
        self.pass_total_rejections.clear()
        self.pass_states.clear()
        if pass_index is not None:
            self.turn_pass = pass_index
            self.turn_used = 0
            self.turn_budget = turn_budget

    def candidates(self, model, stage, *, passes, generate, quantum, limit):
        indices = list(range(len(passes)))
        start = self.turn_pass if stage != "cleanup" else 0
        indices = indices[start:] + indices[:start]
        queue = deque((index, iter(generate(model, stage, index))) for index in indices)
        for index in indices:
            self.pass_states.setdefault(f"{stage}/{passes[index].name}", "not_visited")
        while queue:
            index, stream = queue.popleft()
            key = (stage, index)
            if self._is_plateau(key, limit):
                self.pass_states[f"{stage}/{passes[index].name}"] = "plateau"
                continue
            state_key = f"{stage}/{passes[index].name}"
            yielded = False
            turn_quantum = self.quantum(index, quantum)
            if index == self.turn_pass and stage != "cleanup":
                turn_quantum = max(1, (self.turn_budget or turn_quantum) - self.turn_used)
            for _ in range(turn_quantum):
                if self._is_plateau(key, limit):
                    break
                attempt = next(stream, None)
                if attempt is None:
                    self.pass_states[state_key] = (
                        "exhausted"
                        if yielded or self.pass_states.get(state_key) == "visited"
                        else "no_candidates"
                    )
                    break
                yielded = True
                self.pass_states[state_key] = "visited"
                yield attempt
            else:
                queue.append((index, stream))
                continue
            if self._is_plateau(key, limit):
                self.pass_states[state_key] = "plateau"
