"""Graph-aware ddmin-style node deletion."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from onnx_reduce.edits import Candidate, DeleteNodes
from onnx_reduce.passes.base import RemovalGroup
from onnx_reduce.passes.groups import (
    contiguous_partitions,
    is_coarse,
    partition_sizes,
    search_partition_sizes,
)
from onnx_reduce.types import NodeSearchModel

_granularities = partition_sizes


class DeleteNodesPass:
    name = "delete_nodes"
    requires_node_ids = True

    def removal_groups(self, model):
        yield RemovalGroup("nodes", model.node_ids, DeleteNodes, nodes=True)

    def node_regions(
        self, model: NodeSearchModel, size: int, *, start: int = 0
    ) -> Iterator[tuple[int, ...]]:
        """Yield current partitions, rotated to the block containing the resume anchor."""

        ids = model.node_ids
        count = (len(ids) + size - 1) // size
        for offset in range(count):
            begin = ((start + offset) % count) * size
            yield ids[begin : begin + size]

    def generate(self, model: Any) -> Iterator[Candidate]:
        count = model.node_count
        all_indices = tuple(range(count))
        seen: set[tuple[int, ...]] = set()
        for granularity in search_partition_sizes(count):
            chunks = list(contiguous_partitions(count, granularity))
            for indices in chunks:
                if indices and indices not in seen:
                    seen.add(indices)
                    yield Candidate((DeleteNodes(indices),))
            # Zeller ddmin complement (keep-chunk) direction at coarse granularities
            # (cuts >= 75% in one check without doubling O(N) fine deletion sweeps).
            if count >= 4 and max(2, count // 4) <= granularity < count // 2:
                for indices in chunks:
                    excluded = set(indices)
                    complement = tuple(i for i in all_indices if i not in excluded)
                    if complement and complement not in seen:
                        seen.add(complement)
                        yield Candidate((DeleteNodes(complement),))

    def generate_stage(self, model: Any, stage: str) -> Iterator[Candidate]:
        if stage == "cleanup":
            return
        for candidate in self.generate(model):
            if is_coarse(len(candidate.edits[0].indices), model.node_count) == (stage == "coarse"):
                yield candidate
