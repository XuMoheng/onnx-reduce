"""Try complete live fragments, rather than deleting nodes behind fixed outputs."""

from collections import defaultdict, deque
from itertools import combinations, islice, zip_longest

from onnx_reduce.edits import Candidate, ExtractNodes
from onnx_reduce.model.operations.extraction import _shape_input_names, _small_concrete_spec
from onnx_reduce.passes.groups import contiguous_partitions, is_coarse, partition_sizes


class ExtractNodesPass:
    name = "extract_nodes"
    _max_chain_cuts = 6
    _max_freeze_candidates = 8

    @staticmethod
    def _groups(nodes, *, graph_outputs=(), weights=()):
        count = len(nodes)
        families = defaultdict(list)
        for index, node in enumerate(nodes):
            families[(node.domain, node.op_type)].append(index)
        # Rare families offer cheap witnesses. Interleave partitions so many
        # distinct operator types cannot starve bisection on a large graph.
        # Among equally rare families, shape consumers can expose a useful
        # constant-boundary witness before a coarse partition is accepted and
        # resets this stream. This also fits within the schedulers' pass turns.
        representatives = sorted(
            families.values(),
            key=lambda items: (
                len(items),
                not (
                    nodes[items[0]].domain in {"", "ai.onnx"}
                    and nodes[items[0]].op_type in {"Expand", "Reshape", "Tile", "Slice"}
                ),
                items[0],
            ),
        )
        producers_map = {name: i for i, node in enumerate(nodes) for name in node.output if name}

        def _rare_groups():
            deferred_pairs = []
            seen_singletons = set()
            for items in representatives:
                if len(items) > 1 and deferred_pairs:
                    yield from deferred_pairs
                    deferred_pairs.clear()
                idx = items[0]
                if count >= 8 and len(items) == 1:
                    shape_inputs = set(_shape_input_names(nodes[idx]))
                    upstream = [
                        producers_map[name]
                        for name in nodes[idx].input
                        if name
                        and name not in shape_inputs
                        and name in producers_map
                        and producers_map[name] != idx
                    ]
                    rare_up = [
                        u
                        for u in upstream
                        if len(families[(nodes[u].domain, nodes[u].op_type)]) == 1
                    ]
                    if len(rare_up) == 1 and rare_up[0] in seen_singletons:
                        yield tuple(sorted((rare_up[0], idx)))
                        yield (idx,)
                        seen_singletons.add(idx)
                        continue
                    yield (idx,)
                    seen_singletons.add(idx)
                    if len(rare_up) == 1:
                        yield tuple(sorted((rare_up[0], idx)))
                    elif len(upstream) == 1:
                        deferred_pairs.append(tuple(sorted((upstream[0], idx))))
                else:
                    yield (idx,)
                    seen_singletons.add(idx)
            yield from deferred_pairs

        groups = _rare_groups()

        def _cone_and_pair_groups():
            if count < 8:
                return
            producers = {name: i for i, node in enumerate(nodes) for name in node.output if name}
            consumers = defaultdict(list)
            for i, node in enumerate(nodes):
                for name in node.input:
                    src = producers.get(name)
                    if src is not None:
                        consumers[src].append(i)

            def ancestors(target: int) -> set[int]:
                visited = {target}
                stack = [target]
                while stack:
                    cur = stack.pop()
                    for name in nodes[cur].input:
                        src = producers.get(name)
                        if src is not None and src not in visited:
                            visited.add(src)
                            stack.append(src)
                return visited

            def descendants(source: int) -> set[int]:
                visited = {source}
                stack = [source]
                while stack:
                    cur = stack.pop()
                    for nxt in consumers.get(cur, ()):
                        if nxt not in visited:
                            visited.add(nxt)
                            stack.append(nxt)
                return visited

            # Prefer genuinely rare anchor families (frequency < count / 2) for cone/pair slices.
            rare = [items[0] for items in representatives[:4] if len(items) * 2 < count]
            for anchor in rare[:2]:
                upstream = [
                    producers[name]
                    for name in nodes[anchor].input
                    if name and name in producers and producers[name] != anchor
                ]
                if len(upstream) == 1:
                    yield tuple(sorted((upstream[0], anchor)))
                cone = tuple(sorted(ancestors(anchor)))
                if 1 < len(cone) < count:
                    yield cone
            for left, right in combinations(sorted(rare), 2):
                yield (left, right)
                causal = tuple(sorted(ancestors(right) & descendants(left)))
                if 2 < len(causal) < count:
                    yield causal

        def _dependency_chain_groups():
            if count < 6:
                return
            has_branch = len(graph_outputs) > 1 or any(
                sum(1 for name in node.input if name and name not in weights) >= 2 for node in nodes
            )
            if not has_branch:
                return
            anchors = []
            for out in graph_outputs:
                idx = producers_map.get(out)
                if idx is not None and idx not in anchors:
                    anchors.append(idx)
            if len(anchors) < 4:
                for idx in range(count - 1, -1, -1):
                    if idx in anchors:
                        continue
                    live_inps = [name for name in nodes[idx].input if name and name not in weights]
                    if len(live_inps) >= 2:
                        anchors.append(idx)
                        if len(anchors) >= 4:
                            break
            emitted = 0
            for anchor in anchors[:4]:
                order = []
                visited = {anchor}
                queue = deque([anchor])
                while queue:
                    cur = queue.popleft()
                    order.append(cur)
                    for name in nodes[cur].input:
                        if not name or name in weights:
                            continue
                        src = producers_map.get(name)
                        if src is not None and src not in visited:
                            visited.add(src)
                            queue.append(src)
                if len(order) < 3:
                    continue
                cuts = []
                if len(order) < count:
                    cuts.append(len(order))
                depth = len(order) // 2
                while depth >= 2 and len(cuts) < 3:
                    cuts.append(depth)
                    depth //= 2
                for k in cuts:
                    if emitted >= ExtractNodesPass._max_chain_cuts:
                        return
                    group = tuple(sorted(order[:k]))
                    if 1 < len(group) < count:
                        emitted += 1
                        yield group

        def _partitions():
            sizes = partition_sizes(count)
            if not sizes:
                return
            half = sizes[0]
            yield from contiguous_partitions(count, half)
            if count == 3 and len(nodes[2].input) == 1:
                yield (0, 1)
            # O(log N) prefix/suffix trims isolate cross-midpoint intervals
            # before scanning O(N) fine dyadic chunks.
            for size in sizes[1:]:
                yield tuple(range(size, count))
                yield tuple(range(0, count - size))
            yield from _dependency_chain_groups()
            yield from _cone_and_pair_groups()
            min_size = max(2, count // 4) if count > 80 else 1
            for size in sizes[1:]:
                if size < min_size:
                    break
                yield from contiguous_partitions(count, size)

        partitions = _partitions()
        seen = set()
        for pair in zip_longest(groups, partitions):
            for group in pair:
                if group and group not in seen:
                    seen.add(group)
                    priority = len(group) <= 2 and all(
                        len(families[(nodes[i].domain, nodes[i].op_type)]) == 1 for i in group
                    )
                    yield group, priority

    def generate(self, model):
        if not hasattr(model, "candidate_snapshot"):
            return
        graph = model.candidate_snapshot().graph
        producers = {name: i for i, node in enumerate(graph.node) for name in node.output if name}
        weights = {tensor.name for tensor in graph.initializer}
        passthrough_sources = (
            {v.name for v in graph.input}
            | weights
            | {t.values.name for t in graph.sparse_initializer}
        )
        required_node_outputs = sum(1 for v in graph.output if v.name not in passthrough_sources)
        infos = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output) if v.name}
        pending = deque()
        regions = 0
        half = max(1, len(graph.node) // 2)
        region_quantum = (len(graph.node) + half - 1) // half
        source_inputs = {v.name for v in graph.input if v.name}
        ordered_outputs = tuple(v.name for v in graph.output if v.name)
        graph_outputs = set(ordered_outputs)
        live_indices = set()
        pending_live = list(ordered_outputs)
        seen_live = set(pending_live)
        while pending_live:
            name = pending_live.pop()
            src = producers.get(name)
            if src is not None and src not in live_indices:
                live_indices.add(src)
                for inp in graph.node[src].input:
                    if inp and inp not in seen_live:
                        seen_live.add(inp)
                        pending_live.append(inp)
        frozen_seen: set[tuple[int, ...]] = set()
        for group, priority in self._groups(
            graph.node, graph_outputs=ordered_outputs, weights=weights
        ):
            selected = set(group)
            materialize = any(
                name not in weights
                and name in producers
                and producers[name] not in selected
                and graph.node[producers[name]].op_type != "Constant"
                for node in (graph.node[i] for i in group)
                for name in _shape_input_names(node)
            )
            if materialize:
                yield Candidate((ExtractNodes(group, materialize_shapes=True),))
            yield Candidate((ExtractNodes(group),))
            if (
                len(frozen_seen) < self._max_freeze_candidates
                and len(graph.node) >= 4
                and 2 <= len(group) <= len(graph.node) - 2
                and source_inputs
                and any(out in graph_outputs for i in group for out in graph.node[i].output)
            ):
                # Snap to nodes live-reachable from original graph inputs so the cut
                # lands on the clean live/frozen seam and satisfies P5 by construction.
                live_vals = set(source_inputs)
                live_group = []
                for idx in group:
                    node = graph.node[idx]
                    if any(inp in live_vals for inp in node.input if inp):
                        live_group.append(idx)
                        live_vals.update(out for out in node.output if out)
                frozen_group = tuple(live_group)
                if (
                    2 <= len(frozen_group) <= len(graph.node) - 2
                    and frozen_group not in frozen_seen
                    and any(
                        out in graph_outputs for i in frozen_group for out in graph.node[i].output
                    )
                ):
                    group_produced = {
                        out for i in frozen_group for out in graph.node[i].output if out
                    }
                    group_ext = {
                        inp
                        for i in frozen_group
                        for inp in graph.node[i].input
                        if inp and inp not in group_produced and inp not in weights
                    }
                    if any(name in source_inputs for name in group_ext) and any(
                        name in producers
                        and name not in source_inputs
                        and graph.node[producers[name]].op_type != "Constant"
                        for name in group_ext
                    ):
                        frozen_seen.add(frozen_group)
                        freeze_edit = ExtractNodes(frozen_group, freeze_boundary=True)
                        # Prioritize the first two coarse freeze cuts immediately instead of
                        # burying them behind deferred interface aliases.
                        if len(frozen_seen) <= 2:
                            yield Candidate((freeze_edit,))
                        else:
                            pending.append(freeze_edit)
            variants = [None]
            if len(group) == 1:
                node = graph.node[group[0]]
                names = tuple(name for name in node.output if name)
                # A single named output is already represented by the default
                # projection; multi-output nodes need per-output witnesses.
                variants = [None] + ([(name,) for name in names] if len(names) > 1 else [])
                for outputs in variants[1:]:
                    if materialize:
                        yield Candidate(
                            (ExtractNodes(group, outputs=outputs, materialize_shapes=True),)
                        )
                    yield Candidate((ExtractNodes(group, outputs=outputs),))
                if len(graph.node) > 1 and (
                    (priority and not graph.input and weights)
                    or any(
                        name
                        and name in producers
                        and name not in weights
                        and _small_concrete_spec(infos.get(name)) is not None
                        for name in node.input
                    )
                ):
                    edit = ExtractNodes(group, promote_constants=True)
                    if priority and not graph.input and weights:
                        yield Candidate((edit,))
                    else:
                        pending.append(edit)
            elif len(group) >= half:
                regions += 1
            for outputs in variants:
                if len(group) == 1:
                    allow_alias = (
                        group[0] in live_indices
                        and (len(outputs) if outputs is not None else len(names))
                        == required_node_outputs
                    )
                else:
                    # On tiny <=4-node witnesses, skip redundant input-only aliasing
                    # when the fragment already keeps a graph output (covered by DeleteNodes).
                    # On large >80-node graphs, keep interface aliasing for halves and rare pairs.
                    keeps_output = any(
                        out in graph_outputs for i in group for out in graph.node[i].output
                    )
                    allow_alias = not (len(graph.node) <= 4 and keeps_output) and not (
                        len(graph.node) > 80 and not priority and len(group) != half
                    )
                if allow_alias:
                    edit = ExtractNodes(group, outputs=outputs, preserve_interface=True)
                    if priority:
                        yield Candidate((edit,))
                    else:
                        pending.append(edit)
            # Include the odd-sized tail of the initial partition before paying
            # for deferred aliases. Bound lookahead in long singleton streams.
            if regions >= region_quantum or len(pending) >= 8:
                while pending:
                    yield Candidate((pending.popleft(),))
                regions = 0
        while pending:
            yield Candidate((pending.popleft(),))

    def generate_stage(self, model, stage):
        if stage == "cleanup":
            return
        for candidate in self.generate(model):
            size = len(candidate.edits[0].indices)
            # Direct witnesses get an early turn, even on large models.
            if (stage == "coarse") == (size == 1 or is_coarse(size, model.node_count)):
                yield candidate


class ProbeFragmentsPass:
    """A bounded early opportunity; full enumeration remains a later pass."""

    name = "probe_fragments"
    limit = 8

    def generate(self, model):
        yield from islice(ExtractNodesPass().generate(model), self.limit)

    def generate_stage(self, model, stage):
        if stage == "coarse":
            yield from self.generate(model)
