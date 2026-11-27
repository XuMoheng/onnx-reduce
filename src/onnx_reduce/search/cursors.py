"""Version-rebound fine-search cursors."""

from __future__ import annotations

from onnx_reduce.edits import Candidate


class RemovalCursor:
    """Resume after the last offered chunk, retaining no executable old edit."""

    scale_quantum = 8

    def __init__(self, group):
        self.items = group.items
        self.size = max(1, len(self.items) // 4 - 1)
        self.anchor = self.items[0] if self.items else None
        self.done = not self.items
        self.without_accept = 0

    def state(self):
        return self.items, self.size, self.anchor, self.done, self.without_accept

    def restore(self, state):
        self.items, self.size, self.anchor, self.done, self.without_accept = state

    def accepted(self):
        self.without_accept = 0

    def next_candidate(self, model, group):
        live = set(group.items)
        previous = set(self.items)
        new = [item for item in group.items if item not in previous]
        if self.anchor is not None and self.anchor not in live:
            start = self.items.index(self.anchor)
            self.anchor = next((item for item in self.items[start:] if item in live), None)
        if new and (self.done or self.anchor is None):
            self.anchor = new[0]
            self.done = False
        self.items = group.items
        self.size = min(self.size, max(1, len(self.items) // 4 - 1))
        while self.items and not self.done:
            if self.size > 1 and self.without_accept >= self.scale_quantum:
                self.size = max(1, self.size // 2)
                self.anchor = self.items[0]
                self.without_accept = 0
            if self.anchor is None:
                if self.size == 1:
                    self.done = True
                    break
                self.size = max(1, self.size // 2)
                self.without_accept = 0
                self.anchor = self.items[0]
            start = self.items.index(self.anchor)
            selected = self.items[start : start + self.size]
            following = start + len(selected)
            self.anchor = self.items[following] if following < len(self.items) else None
            if group.keep_one and len(selected) == len(self.items):
                selected = selected[:-1]
            if not selected:
                continue
            indices = (
                tuple(model.id_to_index[item] for item in selected) if group.nodes else selected
            )
            self.without_accept += 1
            return Candidate((group.edit_type(indices),), base_digest=model.canonical_hash())
        return None
