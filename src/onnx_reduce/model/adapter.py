"""ONNX model adapter directly backed by an owned ``onnx.ModelProto`` snapshot."""

from __future__ import annotations

import os
from collections.abc import Iterable
from functools import cached_property
from pathlib import Path
from types import MappingProxyType

import onnx
from google.protobuf.message import DecodeError

from onnx_reduce.edits import Candidate
from onnx_reduce.model import editing, inference, queries, validation
from onnx_reduce.model.queries import TensorLinks
from onnx_reduce.model.snapshot import ModelSnapshot
from onnx_reduce.performance import measured
from onnx_reduce.storage import atomic_write
from onnx_reduce.types import ModelArtifact, ModelCost, RegionGraph, ValidationResult


class OnnxModel:
    """Own an ONNX ModelProto snapshot and expose queries, edits and validation.

    Edits operate on fresh copies. Public ``to_proto()`` returns an independent copy.
    """

    def __init__(
        self,
        proto: onnx.ModelProto,
        *,
        _node_ids: tuple[int, ...] | None = None,
    ):
        """Take ownership of a ModelProto; callers must stop mutating it."""

        if not isinstance(proto, onnx.ModelProto):
            raise TypeError(f"expected onnx.ModelProto, got {type(proto).__name__}")
        self._proto_snapshot = ModelSnapshot(proto)
        ids = tuple(range(len(proto.graph.node))) if _node_ids is None else tuple(_node_ids)
        if len(ids) != len(proto.graph.node):
            raise ValueError("node_ids length must match main-graph node count")
        self._ordered_node_ids = ids
        self._id_to_index = MappingProxyType({item: i for i, item in enumerate(ids)})

    @classmethod
    def _from_snapshot(cls, proto: onnx.ModelProto, ids: tuple[int, ...]) -> OnnxModel:
        return cls(proto, _node_ids=ids)

    @property
    def snapshot(self) -> ModelSnapshot:
        return self._proto_snapshot

    @property
    def _snapshot(self) -> onnx.ModelProto:
        return self._proto_snapshot.proto

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> OnnxModel:
        """Load an ONNX file and its external weights into an owned ModelProto."""

        try:
            return cls._from_owned_proto(onnx.load_model(path, load_external_data=True))
        except DecodeError as exc:
            raise ValueError(f"cannot decode ONNX model {os.fspath(path)!r}: {exc}") from exc
        except onnx.checker.ValidationError as exc:
            # Loading external data also invokes ONNX path/bounds checks.
            raise ValueError(f"cannot load ONNX model {os.fspath(path)!r}: {exc}") from exc

    @classmethod
    def from_proto(cls, proto: onnx.ModelProto) -> OnnxModel:
        """Copy a ModelProto to isolate subsequent mutations by the caller."""

        owned = onnx.ModelProto()
        owned.CopyFrom(proto)
        return cls._from_owned_proto(owned)

    @classmethod
    def _from_owned_proto(
        cls,
        proto: onnx.ModelProto,
        *,
        _node_ids: tuple[int, ...] | None = None,
    ) -> OnnxModel:
        """Wrap an already-owned ModelProto without another copy."""

        return cls(proto, _node_ids=_node_ids)

    @measured("clone")
    def copy(self) -> OnnxModel:
        """Clone the ModelProto while preserving stable node lineage."""

        return OnnxModel._from_owned_proto(self.to_proto(), _node_ids=self.node_ids)

    def candidate_snapshot(self) -> onnx.ModelProto:
        """Return the shared read-only-by-contract ONNX view for pass queries."""
        return self._snapshot

    def to_proto(self) -> onnx.ModelProto:
        """Export an independently mutable copy of the owned snapshot."""
        proto = onnx.ModelProto()
        proto.CopyFrom(self._snapshot)
        return proto

    @property
    def graph_name(self) -> str:
        """Return the main-graph name, or an empty string if unnamed."""
        return self._snapshot.graph.name

    @property
    def node_count(self) -> int:
        """Return the main-graph node count, excluding nodes inside attribute subgraphs."""
        return len(self._snapshot.graph.node)

    @property
    def node_ids(self) -> tuple[int, ...]:
        """Return stable lineage IDs in the current main-graph order."""
        return self._ordered_node_ids

    @property
    def id_to_index(self):
        """Expose an immutable index mapping for this model version."""
        return self._id_to_index

    @property
    def output_names(self) -> tuple[str, ...]:
        """Return main-graph output names in their current order."""
        return tuple(v.name for v in self._snapshot.graph.output)

    @property
    def input_names(self) -> tuple[str, ...]:
        """Return main-graph input names in their current order."""
        return tuple(v.name for v in self._snapshot.graph.input)

    @property
    def op_types(self) -> tuple[str, ...]:
        """Return operator types in main-graph node order."""
        return tuple(n.op_type for n in self._snapshot.graph.node)

    @cached_property
    def _proto_infos(self) -> dict[str, onnx.ValueInfoProto]:
        return queries.proto_infos(self)

    def tensor_index(self) -> dict[str, TensorLinks]:
        return queries.tensor_index(self)

    @cached_property
    def _extraction_view(self):
        return queries.extraction_view(self)

    @cached_property
    def _region_graph(self) -> RegionGraph:
        return queries._region_graph(self)

    def region_graph(self) -> RegionGraph:
        return queries.region_graph(self)

    def dead_node_indices(self) -> tuple[int, ...]:
        return queries.dead_node_indices(self)

    def unused_input_names(self) -> tuple[str, ...]:
        return queries.unused_input_names(self)

    def unused_initializer_names(self) -> tuple[str, ...]:
        return queries.unused_initializer_names(self)

    @cached_property
    def _custom_domains(self) -> tuple[str, ...]:
        return validation.custom_domains(self)

    def custom_domains(self) -> tuple[str, ...]:
        return self._custom_domains

    def apply_candidate(self, candidate: Candidate) -> OnnxModel:
        return editing.apply_candidate(self, candidate)

    def _infer_value_infos(self, names: Iterable[str]) -> dict[str, onnx.ValueInfoProto]:
        return inference._infer_value_infos(self, names)

    def _infer_type_summary(self) -> bytes:
        return inference._infer_type_summary(self)

    def infer_value_info(self, names: Iterable[str]) -> dict[str, onnx.ValueInfoProto]:
        """Read inferred main-graph metadata through the shared run-local cache."""
        return self._infer_value_infos(names)

    @cached_property
    def _cost(self) -> ModelCost:
        return validation.cost(self)

    def cost(self) -> ModelCost:
        return self._cost

    def validate(self, mode: str = "strict", *, use_cache: bool = True) -> ValidationResult:
        return validation.validate(self, mode, use_cache=use_cache)

    @cached_property
    def _payload(self) -> bytes:
        """Cache deterministic bytes on first access for cost, hashing, and file output."""
        return self.snapshot.payload

    @cached_property
    def _digest(self) -> str:
        """Cache the SHA-256 of serialized bytes as the exact content identity."""
        return self.snapshot.digest

    def canonical_hash(self) -> str:
        """Return the exact serialized-content hash, without semantic canonicalization."""
        return self._digest

    def save(self, path: str | os.PathLike[str]) -> None:
        """Atomically write the serialized snapshot to the destination."""
        atomic_write(Path(path), self._payload)

    def materialize(self, path: str | Path) -> ModelArtifact:
        """Save a self-contained ONNX file with weights and return its path, hash, and size."""
        destination = Path(path).resolve()
        self.save(destination)
        # Cost, digest and file are derived from exactly the same snapshot.
        return ModelArtifact(destination, (), self._digest, len(self._payload))

    def validate_artifact(self, artifact: ModelArtifact, mode: str) -> ValidationResult:
        return validation.validate_artifact(self, artifact, mode)
