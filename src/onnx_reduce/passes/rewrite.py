"""ONNX-specific pass rules over optional model query views."""

from onnx_reduce.passes.candidates import (
    attribute_batch_candidates,
    bypass_batch_candidates,
    bypass_sites,
    node_candidates,
    rewrite_candidates,
    subgraph_candidates,
)
from onnx_reduce.passes.groups import is_coarse


class BypassNodesPass:
    name = "bypass_nodes"

    def generate(self, model):
        if hasattr(model, "candidate_snapshot"):
            yield from bypass_batch_candidates(model.candidate_snapshot())
        yield from rewrite_candidates(model, "bypass")

    def generate_stage(self, model, stage):
        if stage == "cleanup":
            return
        if hasattr(model, "candidate_snapshot"):
            proto = model.candidate_snapshot()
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
