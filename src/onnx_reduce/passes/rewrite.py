"""ONNX-specific pass rules over optional model query views."""

from onnx_reduce.edits import BypassNode, Candidate, CleanupGraph
from onnx_reduce.passes.candidates import (
    attribute_batch_candidates,
    bypass_batch_candidates,
    bypass_sites,
    node_candidates,
    reshape_alias_candidates,
    rewrite_candidates,
    subgraph_candidates,
)
from onnx_reduce.passes.groups import contiguous_partitions, is_coarse
from onnx_reduce.types import NodeSearchModel


def bypass_cursor_hint(before_model, accepted_model, attempt) -> tuple[int, int | None] | None:
    """Return (chunk_size, next_anchor_id) after a contiguous mid/fine bypass batch."""
    if not (
        isinstance(before_model, NodeSearchModel) and isinstance(accepted_model, NodeSearchModel)
    ):
        return None
    indices = sorted(
        edit.index
        for edit in attempt.candidate.edits
        if isinstance(edit, BypassNode) and not edit.graph_path
    )
    if len(indices) < 2 or len(indices) >= max(2, before_model.node_count // 2):
        return None
    if indices[-1] - indices[0] + 1 > len(indices) * 2:
        return None
    old_ids = before_model.node_ids
    end = indices[-1]
    neighborhood = old_ids[end + 1 :] + old_ids[: end + 1]
    anchor = next((item for item in neighborhood if item in accepted_model.id_to_index), None)
    return len(indices), anchor


class BypassNodesPass:
    name = "bypass_nodes"

    def generate(self, model):
        if hasattr(model, "candidate_snapshot"):
            yield from bypass_batch_candidates(model.candidate_snapshot())
        yield from rewrite_candidates(model, "bypass")

    def generate_from_cursor(self, model, size: int, anchor_id: int | None, *, stage=None):
        if not hasattr(model, "candidate_snapshot"):
            return
        proto = model.candidate_snapshot()
        sites = bypass_sites(proto)
        if len(sites) < 2:
            return
        anchor_pos = (
            model.id_to_index.get(anchor_id, 0) if isinstance(model, NodeSearchModel) else 0
        )
        start_site = next((k for k, (idx, _) in enumerate(sites) if idx >= anchor_pos), 0)
        cur_size = min(size, max(2, len(sites) // 2))
        seen = set()
        while cur_size >= 2:
            if stage == "coarse" and not is_coarse(cur_size, len(sites)):
                break
            if stage != "fine" or not is_coarse(cur_size, len(sites)):
                chunks = list(contiguous_partitions(len(sites), cur_size))
                start_block = start_site // cur_size if chunks else 0
                for offset in range(len(chunks)):
                    block = chunks[(start_block + offset) % len(chunks)]
                    chunk = tuple(sites[k] for k in block)
                    if len(chunk) >= 2 and chunk not in seen:
                        seen.add(chunk)
                        yield Candidate(
                            (*(BypassNode(i, inp) for i, inp in reversed(chunk)), CleanupGraph())
                        )
            start_site = 0
            cur_size //= 2

    def generate_stage(self, model, stage):
        if stage == "cleanup":
            return
        if hasattr(model, "candidate_snapshot"):
            proto = model.candidate_snapshot()
            if stage == "coarse" and model.node_count <= 16:
                yield from reshape_alias_candidates(proto)
            sites = bypass_sites(proto)
            if len(sites) >= 2:
                for candidate in bypass_batch_candidates(proto, sites=sites):
                    # Exclude trailing CleanupGraph when classifying batch granularity.
                    if is_coarse(len(candidate.edits) - 1, len(sites)) == (stage == "coarse"):
                        yield candidate
        if stage == "fine":
            yield from rewrite_candidates(model, "bypass")


class SimplifyAttributesPass:
    name = "simplify_attributes"

    def generate(self, model):
        if hasattr(model, "candidate_snapshot"):
            yield from attribute_batch_candidates(model.candidate_snapshot())
        yield from rewrite_candidates(model, "attributes")

    def generate_stage(self, model, stage):
        if stage == "cleanup":
            return
        if hasattr(model, "candidate_snapshot"):
            proto = model.candidate_snapshot()
            edits = tuple(c.edits[0] for c in node_candidates(proto, "attributes"))
            if len(edits) >= 2:
                for candidate in attribute_batch_candidates(proto, edits=edits):
                    if is_coarse(len(candidate.edits), len(edits)) == (stage == "coarse"):
                        yield candidate
        if stage == "fine":
            yield from rewrite_candidates(model, "attributes")


class ShrinkTensorsPass:
    name = "shrink_tensors"

    def generate(self, model):
        yield from rewrite_candidates(model, "tensors")

    def generate_stage(self, model, stage):
        if stage == "cleanup":
            return
        # On compact witnesses (<=8 nodes), shrink dimensions in coarse stage before
        # repeated deletion/extraction sweeps; on large graphs, defer to fine stage.
        if (stage == "coarse") == (model.node_count <= 8):
            yield from self.generate(model)


class ReduceSubgraphsPass:
    name = "reduce_subgraphs"

    def generate(self, model):
        yield from rewrite_candidates(model, "subgraphs")

    def generate_stage(self, model, stage):
        if stage == "cleanup":
            return
        if hasattr(model, "candidate_snapshot"):
            yield from subgraph_candidates(model.candidate_snapshot(), stage=stage)
        elif stage == "fine":
            yield from rewrite_candidates(model, "subgraphs")
