"""Bug-preserving adversarial obfuscators for basecase_search.

All 7 obfuscators return a fresh, valid ONNX ModelProto (never mutating the
caller's input) and respect ``protected_node_names`` so defect cores remain intact.
"""

from __future__ import annotations

import copy

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from basecase_search.utils.onnx_tools import walk_all_graphs

OBFUSCATOR_IDS: tuple[str, ...] = (
    "strip_vi",
    "dynamicize_const",
    "entangle_residual",
    "fanout_initializer",
    "inject_io_traps",
    "wrap_if_branch",
    "inflate_dims",
)


def _collect_existing_names(model: onnx.ModelProto) -> set[str]:
    names: set[str] = set()
    for graph in walk_all_graphs(model):
        for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
            names.add(vi.name)
        for init in graph.initializer:
            names.add(init.name)
        for node in graph.node:
            if node.name:
                names.add(node.name)
            names.update(node.input)
            names.update(node.output)
    return names


class _NameGen:
    def __init__(self, prefix: str, used: set[str]) -> None:
        self._prefix = prefix
        self._used = used
        self._counter = 0

    def next(self, tag: str) -> str:
        while True:
            self._counter += 1
            cand = f"{self._prefix}_{tag}_{self._counter}"
            if cand not in self._used:
                self._used.add(cand)
                return cand


def _infer_shape_map(
    model: onnx.ModelProto,
) -> dict[str, tuple[int, tuple[int | str | None, ...]]]:
    """Return ``tensor_name -> (elem_type, dims)`` using in-memory shape inference."""
    try:
        inferred = onnx.shape_inference.infer_shapes(
            copy.deepcopy(model), check_type=True, strict_mode=False
        )
    except Exception:
        inferred = model

    info: dict[str, tuple[int, tuple[int | str | None, ...]]] = {}
    graph = inferred.graph
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            continue
        dims: list[int | str | None] = []
        for d in tt.shape.dim:
            if d.HasField("dim_value") and d.dim_value > 0:
                dims.append(int(d.dim_value))
            elif d.HasField("dim_param") and d.dim_param:
                dims.append(str(d.dim_param))
            else:
                dims.append(None)
        info[vi.name] = (int(tt.elem_type), tuple(dims))
    return info


def _find_protected_span(
    graph: onnx.GraphProto,
    protected: set[str],
) -> tuple[int, int]:
    """Return ``(first_idx, last_idx)`` of protected nodes, or midpoint span if none."""
    n = len(graph.node)
    if n == 0:
        return (0, 0)
    indices = [i for i, node in enumerate(graph.node) if node.name in protected]
    if indices:
        return min(indices), max(indices)
    mid = n // 2
    return mid, mid


def _rewire_downstream_uses(
    graph: onnx.GraphProto,
    old_name: str,
    new_name: str,
    after_index: int,
) -> None:
    """Replace uses of ``old_name`` with ``new_name`` in nodes after ``after_index`` and outputs."""
    for idx in range(after_index + 1, len(graph.node)):
        node = graph.node[idx]
        for i, inp in enumerate(node.input):
            if inp == old_name:
                node.input[i] = new_name
        # Also rewire implicit captures in nested subgraphs
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _rewire_subgraph_captures(attr.g, old_name, new_name)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub in attr.graphs:
                    _rewire_subgraph_captures(sub, old_name, new_name)
    for out in graph.output:
        if out.name == old_name:
            out.name = new_name


def _rewire_subgraph_captures(graph: onnx.GraphProto, old_name: str, new_name: str) -> None:
    local_defs = {inp.name for inp in graph.input} | {init.name for init in graph.initializer}
    if old_name in local_defs:
        return
    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp == old_name:
                node.input[i] = new_name
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _rewire_subgraph_captures(attr.g, old_name, new_name)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub in attr.graphs:
                    _rewire_subgraph_captures(sub, old_name, new_name)


def _select_live_float_node(
    graph: onnx.GraphProto,
    shape_map: dict[str, tuple[int, tuple[int | str | None, ...]]],
    indices: range,
    protected: set[str],
    *,
    require_static: bool = False,
) -> tuple[int, str, tuple[int | str | None, ...]] | None:
    """Find a non-protected node in ``indices`` with a float32 output tensor."""
    for idx in indices:
        node = graph.node[idx]
        if node.name in protected or not node.output:
            continue
        out_name = node.output[0]
        if not out_name or out_name not in shape_map:
            continue
        dtype, dims = shape_map[out_name]
        if dtype != TensorProto.FLOAT or len(dims) == 0:
            continue
        if require_static and not all(isinstance(d, int) and d > 0 for d in dims):
            continue
        return idx, out_name, dims
    return None


def _build_dynamic_int64_vec(
    ref_input: str,
    values: list[int],
    ng: _NameGen,
    inits: list[onnx.TensorProto],
) -> tuple[list[onnx.NodeProto], str]:
    """Emit Shape(ref_input)->Gather(0)->Mul(0)->Add(v)->Unsqueeze->Concat computing ``values``."""
    nodes: list[onnx.NodeProto] = []
    idx0 = ng.next("idx0")
    zero = ng.next("zero")
    axes0 = ng.next("axes0")
    inits.append(numpy_helper.from_array(np.array(0, dtype=np.int64), name=idx0))
    inits.append(numpy_helper.from_array(np.array(0, dtype=np.int64), name=zero))
    inits.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name=axes0))

    shp = ng.next("shp")
    nodes.append(helper.make_node("Shape", [ref_input], [shp], name=ng.next("shape")))
    d0 = ng.next("d0")
    nodes.append(helper.make_node("Gather", [shp, idx0], [d0], name=ng.next("gather"), axis=0))
    z_dyn = ng.next("zdyn")
    nodes.append(helper.make_node("Mul", [d0, zero], [z_dyn], name=ng.next("mul0")))

    parts: list[str] = []
    for v in values:
        c_name = ng.next("dimc")
        inits.append(numpy_helper.from_array(np.array(int(v), dtype=np.int64), name=c_name))
        s_val = ng.next("dimv")
        nodes.append(helper.make_node("Add", [z_dyn, c_name], [s_val], name=ng.next("addd")))
        u_val = ng.next("dimu")
        nodes.append(helper.make_node("Unsqueeze", [s_val, axes0], [u_val], name=ng.next("unsq")))
        parts.append(u_val)

    vec = ng.next("dynvec")
    if len(parts) == 1:
        nodes.append(helper.make_node("Identity", [parts[0]], [vec], name=ng.next("idv")))
    else:
        nodes.append(helper.make_node("Concat", parts, [vec], name=ng.next("catv"), axis=0))
    return nodes, vec


def _obf_strip_vi(model: onnx.ModelProto) -> onnx.ModelProto:
    """Clear all graph.value_info entries across main graph and nested subgraphs."""
    for graph in walk_all_graphs(model):
        del graph.value_info[:]
    return model


def _obf_dynamicize_const(
    model: onnx.ModelProto,
    protected: set[str],
    seed: int,
) -> onnx.ModelProto:
    """Replace static Reshape/Slice int64 shape initializers with dynamic Shape->Concat chains."""
    del seed
    graph = model.graph
    if not graph.input or not graph.node:
        return model
    ref_input = graph.input[0].name
    ng = _NameGen("obf_dyn", _collect_existing_names(model))
    init_map = {init.name: init for init in graph.initializer}
    shape_map = _infer_shape_map(model)

    # Prioritize protected Reshape nodes, then up to 3 non-adapter host Reshape nodes
    target_indices: list[int] = []
    for idx, node in enumerate(graph.node):
        if node.op_type == "Reshape" and len(node.input) >= 2 and node.input[1] in init_map:
            if node.name in protected:
                target_indices.insert(0, idx)
            elif not node.name.startswith("grf_"):
                target_indices.append(idx)
    target_indices = target_indices[:4]

    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []
    rewritten = 0

    target_set = set(target_indices)
    for idx, node in enumerate(graph.node):
        if idx in target_set:
            arr = numpy_helper.to_array(init_map[node.input[1]]).astype(np.int64).reshape(-1)
            dyn_nodes, dyn_vec = _build_dynamic_int64_vec(
                ref_input, [int(x) for x in arr], ng, new_inits
            )
            new_nodes.extend(dyn_nodes)
            node.input[1] = dyn_vec
            rewritten += 1
        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(new_inits)

    # If no Reshape existed to rewrite, splice a shape-preserving dynamic Reshape on a non-protected float tensor
    if rewritten == 0:
        first_p, _ = _find_protected_span(graph, protected)
        cand = _select_live_float_node(
            graph,
            shape_map,
            range(max(0, first_p - 1), -1, -1),
            protected,
            require_static=True,
        ) or _select_live_float_node(
            graph,
            shape_map,
            range(len(graph.node)),
            protected,
            require_static=True,
        )
        if cand is not None:
            idx, out_name, dims = cand
            static_dims = [int(d) for d in dims if isinstance(d, int)]
            extra_inits: list[onnx.TensorProto] = []
            dyn_nodes, dyn_vec = _build_dynamic_int64_vec(ref_input, static_dims, ng, extra_inits)
            rs_out = ng.next("rs_out")
            rs_node = helper.make_node(
                "Reshape", [out_name, dyn_vec], [rs_out], name=ng.next("dyn_rs")
            )
            _rewire_downstream_uses(graph, out_name, rs_out, idx)
            insert_at = idx + 1
            for offset, n_proto in enumerate([*dyn_nodes, rs_node]):
                graph.node.insert(insert_at + offset, n_proto)
            graph.initializer.extend(extra_inits)

    return model


def _obf_entangle_residual(
    model: onnx.ModelProto,
    protected: set[str],
    seed: int,
) -> onnx.ModelProto:
    """Create a long-range residual skip bridging upstream of the defect to downstream."""
    del seed
    graph = model.graph
    if len(graph.node) < 4:
        return model
    shape_map = _infer_shape_map(model)
    first_p, last_p = _find_protected_span(graph, protected)

    src_cand = _select_live_float_node(
        graph,
        shape_map,
        range(max(0, first_p - 5), -1, -1),
        protected,
    ) or _select_live_float_node(
        graph,
        shape_map,
        range(0, max(1, first_p)),
        protected,
    )
    dst_cand = _select_live_float_node(
        graph,
        shape_map,
        range(min(len(graph.node) - 1, last_p + 1), len(graph.node)),
        protected,
    )
    if src_cand is None or dst_cand is None or src_cand[0] >= dst_cand[0]:
        return model

    _, src_name, src_dims = src_cand
    dst_idx, dst_name, dst_dims = dst_cand
    ng = _NameGen("obf_res", _collect_existing_names(model))

    axes_all = ng.next("axes")
    ones_shp = ng.next("ones_shp")
    tiny = ng.next("tiny")
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.arange(len(src_dims), dtype=np.int64), name=axes_all),
            numpy_helper.from_array(np.ones((len(dst_dims),), dtype=np.int64), name=ones_shp),
            numpy_helper.from_array(np.array(1e-4, dtype=np.float32), name=tiny),
        ]
    )

    rm = ng.next("rm")
    rs = ng.next("rs")
    sc = ng.next("sc")
    merged = ng.next("merged")
    splice = [
        helper.make_node("ReduceMean", [src_name, axes_all], [rm], name=ng.next("rmn"), keepdims=1),
        helper.make_node("Reshape", [rm, ones_shp], [rs], name=ng.next("rsh")),
        helper.make_node("Mul", [rs, tiny], [sc], name=ng.next("mul")),
        helper.make_node("Add", [dst_name, sc], [merged], name=ng.next("add")),
    ]
    _rewire_downstream_uses(graph, dst_name, merged, dst_idx)
    for offset, node in enumerate(splice):
        graph.node.insert(dst_idx + 1 + offset, node)
    return model


def _obf_fanout_initializer(
    model: onnx.ModelProto,
    protected: set[str],
    seed: int,
    fanout: int = 25,
) -> onnx.ModelProto:
    """Attach a shared high-fanout initializer sliced by up to 25 live tensors across the graph."""
    graph = model.graph
    if len(graph.node) < 4:
        return model
    shape_map = _infer_shape_map(model)
    ng = _NameGen("obf_fan", _collect_existing_names(model))
    rng = np.random.default_rng(seed + 41)

    # Collect candidate non-protected float outputs spread across the graph
    candidates: list[tuple[int, str, tuple[int | str | None, ...]]] = []
    for idx, node in enumerate(graph.node):
        if node.name in protected or not node.output:
            continue
        out_name = node.output[0]
        if out_name not in shape_map:
            continue
        dtype, dims = shape_map[out_name]
        if dtype == TensorProto.FLOAT and len(dims) >= 1:
            candidates.append((idx, out_name, dims))
    if not candidates:
        return model

    k = min(fanout, len(candidates))
    stride = max(1, len(candidates) // k)
    picked = candidates[::stride][:k]

    bank = (rng.standard_normal((k, 16)) * 1e-4).astype(np.float32)
    bank_name = ng.next("shared_bank")
    axes_row = ng.next("axes_row")
    axes_sl = ng.next("axes_sl")
    graph.initializer.extend(
        [
            numpy_helper.from_array(bank, name=bank_name),
            numpy_helper.from_array(np.array([0, 1], dtype=np.int64), name=axes_row),
            numpy_helper.from_array(np.array([0], dtype=np.int64), name=axes_sl),
        ]
    )

    # Splice from back to front so earlier indices remain stable
    for slot_i, (idx, out_name, dims) in reversed(list(enumerate(picked))):
        s_name = ng.next("st")
        e_name = ng.next("en")
        ones_name = ng.next("ones")
        graph.initializer.extend(
            [
                numpy_helper.from_array(np.array([slot_i], dtype=np.int64), name=s_name),
                numpy_helper.from_array(np.array([slot_i + 1], dtype=np.int64), name=e_name),
                numpy_helper.from_array(np.ones((len(dims),), dtype=np.int64), name=ones_name),
            ]
        )
        sl_out = ng.next("sl")
        rm_out = ng.next("rm")
        rs_out = ng.next("rs")
        add_out = ng.next("add")
        splice = [
            helper.make_node(
                "Slice", [bank_name, s_name, e_name, axes_sl], [sl_out], name=ng.next("slice")
            ),
            helper.make_node(
                "ReduceMean", [sl_out, axes_row], [rm_out], name=ng.next("rmn"), keepdims=1
            ),
            helper.make_node("Reshape", [rm_out, ones_name], [rs_out], name=ng.next("rsh")),
            helper.make_node("Add", [out_name, rs_out], [add_out], name=ng.next("fadd")),
        ]
        _rewire_downstream_uses(graph, out_name, add_out, idx)
        for offset, node in enumerate(splice):
            graph.node.insert(idx + 1 + offset, node)
    return model


def _obf_inject_io_traps(
    model: onnx.ModelProto,
    protected: set[str],
    seed: int,
) -> onnx.ModelProto:
    """Inject live int64 and bool auxiliary edges spanning across the protected defect region.

    Cutting around the defect without materializing these crossing edges exposes
    int64/bool graph inputs that trigger Stage 0 FrontendGate masking errors.
    """
    del seed
    graph = model.graph
    if len(graph.node) < 4:
        return model
    shape_map = _infer_shape_map(model)
    first_p, last_p = _find_protected_span(graph, protected)

    up_cand = _select_live_float_node(
        graph,
        shape_map,
        range(max(0, first_p - 1), -1, -1),
        protected,
    )
    dn_cand = _select_live_float_node(
        graph,
        shape_map,
        range(min(len(graph.node) - 1, last_p + 1), len(graph.node)),
        protected,
    )
    if up_cand is None or dn_cand is None or up_cand[0] >= dn_cand[0]:
        return model

    up_idx, up_name, up_dims = up_cand
    dn_idx, dn_name, _dn_dims = dn_cand
    ng = _NameGen("obf_trap", _collect_existing_names(model))

    # Build upstream bool + int64 trap producers right after up_idx
    axes_up = ng.next("axes_up")
    thresh = ng.next("thresh")
    idx0 = ng.next("idx0")
    zero_i64 = ng.next("zero_i64")
    axes0 = ng.next("axes0")
    big_end = ng.next("big_end")
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.arange(len(up_dims), dtype=np.int64), name=axes_up),
            numpy_helper.from_array(np.array(-1e9, dtype=np.float32), name=thresh),
            numpy_helper.from_array(np.array(0, dtype=np.int64), name=idx0),
            numpy_helper.from_array(np.array(0, dtype=np.int64), name=zero_i64),
            numpy_helper.from_array(np.array([0], dtype=np.int64), name=axes0),
            numpy_helper.from_array(np.array([10_000_000], dtype=np.int64), name=big_end),
        ]
    )

    # Producer side (inserted after up_idx):
    # 1) bool_trap: Greater(ReduceMean(up), -1e9) -> always True scalar bool
    # 2) int64_start_trap: Unsqueeze(Mul(Gather(Shape(up), 0), 0), [0]) -> always [0] int64
    rm_s = ng.next("rm_s")
    bool_trap = ng.next("bool_trap")
    shp_u = ng.next("shp_u")
    g0 = ng.next("g0")
    z0 = ng.next("z0")
    int64_start = ng.next("i64_start")
    up_nodes = [
        helper.make_node("ReduceMean", [up_name, axes_up], [rm_s], name=ng.next("rm"), keepdims=0),
        helper.make_node("Greater", [rm_s, thresh], [bool_trap], name=ng.next("gt")),
        helper.make_node("Shape", [up_name], [shp_u], name=ng.next("shp")),
        helper.make_node("Gather", [shp_u, idx0], [g0], name=ng.next("gth"), axis=0),
        helper.make_node("Mul", [g0, zero_i64], [z0], name=ng.next("mul0")),
        helper.make_node("Unsqueeze", [z0, axes0], [int64_start], name=ng.next("unsq")),
    ]

    # Consumer side (inserted after dn_idx):
    # Slice(dn, starts=int64_start, ends=[10M], axes=[0]) -> exact identity on dn
    # Where(bool_trap, sliced, dn) -> exact identity on dn
    sliced = ng.next("sliced")
    trapped = ng.next("trapped")
    dn_nodes = [
        helper.make_node(
            "Slice",
            [dn_name, int64_start, big_end, axes0],
            [sliced],
            name=ng.next("trap_slice"),
        ),
        helper.make_node(
            "Where",
            [bool_trap, sliced, dn_name],
            [trapped],
            name=ng.next("trap_where"),
        ),
    ]

    # Rewire downstream of dn_idx first, insert dn_nodes, then insert up_nodes (so dn_idx isn't shifted before insertion)
    _rewire_downstream_uses(graph, dn_name, trapped, dn_idx)
    for offset, node in enumerate(dn_nodes):
        graph.node.insert(dn_idx + 1 + offset, node)
    for offset, node in enumerate(up_nodes):
        graph.node.insert(up_idx + 1 + offset, node)
    return model


def _obf_wrap_if_branch(
    model: onnx.ModelProto,
    protected: set[str],
    seed: int,
) -> onnx.ModelProto:
    """Wrap a non-protected single-output sub-chain adjacent to the defect inside an If branch.

    Keeps the protected defect block's Stage 2/3 semantics untouched while adding a
    control-flow boundary with implicit outer-scope capture right on the live data path.
    """
    del seed
    graph = model.graph
    if len(graph.node) < 6:
        return model
    shape_map = _infer_shape_map(model)
    first_p, last_p = _find_protected_span(graph, protected)

    # Pick a single-output non-protected float node downstream (or upstream) to wrap into an If
    cand = _select_live_float_node(
        graph,
        shape_map,
        range(min(len(graph.node) - 1, last_p + 1), len(graph.node)),
        protected,
        require_static=True,
    ) or _select_live_float_node(
        graph,
        shape_map,
        range(max(0, first_p - 1), -1, -1),
        protected,
        require_static=True,
    )
    if cand is None:
        return model

    idx, out_name, dims = cand
    static_dims = [int(d) for d in dims if isinstance(d, int)]
    ng = _NameGen("obf_if", _collect_existing_names(model))

    axes_all = ng.next("axes")
    thresh = ng.next("thresh")
    scale_half = ng.next("half")
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.arange(len(static_dims), dtype=np.int64), name=axes_all),
            numpy_helper.from_array(np.array(-1e9, dtype=np.float32), name=thresh),
            numpy_helper.from_array(np.array(0.5, dtype=np.float32), name=scale_half),
        ]
    )

    rm = ng.next("rm")
    cond = ng.next("cond")
    t_out = ng.next("then_out")
    e_out = ng.next("else_out")
    if_out = ng.next("if_out")

    then_g = helper.make_graph(
        [helper.make_node("Identity", [out_name], [t_out], name=ng.next("tid"))],
        ng.next("then_g"),
        [],
        [helper.make_tensor_value_info(t_out, TensorProto.FLOAT, static_dims)],
    )
    else_g = helper.make_graph(
        [helper.make_node("Mul", [out_name, scale_half], [e_out], name=ng.next("emul"))],
        ng.next("else_g"),
        [],
        [helper.make_tensor_value_info(e_out, TensorProto.FLOAT, static_dims)],
    )

    splice = [
        helper.make_node("ReduceMean", [out_name, axes_all], [rm], name=ng.next("rmn"), keepdims=0),
        helper.make_node("Greater", [rm, thresh], [cond], name=ng.next("gt")),
        helper.make_node(
            "If",
            [cond],
            [if_out],
            name=ng.next("ifnode"),
            then_branch=then_g,
            else_branch=else_g,
        ),
    ]
    _rewire_downstream_uses(graph, out_name, if_out, idx)
    for offset, node in enumerate(splice):
        graph.node.insert(idx + 1 + offset, node)
    return model


def _obf_inflate_dims(
    model: onnx.ModelProto,
    protected: set[str],
    seed: int,
) -> onnx.ModelProto:
    """Attach wide-channel parallel residual branches on unrelated layers to inflate weight bytes."""
    graph = model.graph
    if len(graph.node) < 4:
        return model
    shape_map = _infer_shape_map(model)
    ng = _NameGen("obf_inf", _collect_existing_names(model))
    rng = np.random.default_rng(seed + 77)

    # Pick up to 2 non-protected 4D float tensors
    picks: list[tuple[int, str, list[int]]] = []
    for idx, node in enumerate(graph.node):
        if node.name in protected or not node.output:
            continue
        out_name = node.output[0]
        if out_name not in shape_map:
            continue
        dtype, dims = shape_map[out_name]
        if dtype == TensorProto.FLOAT and len(dims) == 4 and all(isinstance(d, int) for d in dims):
            picks.append((idx, out_name, [int(d) for d in dims]))  # type: ignore[arg-type]

    if not picks:
        return model

    chosen = [picks[0]]
    if len(picks) > 2:
        chosen.append(picks[-1])

    for idx, out_name, dims in reversed(chosen):
        channels = dims[1]
        wide_c = max(64, channels * 4)
        w1 = (rng.standard_normal((wide_c, channels, 1, 1)) * 0.01).astype(np.float32)
        w2 = (rng.standard_normal((channels, wide_c, 1, 1)) * 0.01).astype(np.float32)
        w1_n = ng.next("w_up")
        w2_n = ng.next("w_dn")
        graph.initializer.extend(
            [
                numpy_helper.from_array(w1, name=w1_n),
                numpy_helper.from_array(w2, name=w2_n),
            ]
        )
        c1 = ng.next("wide_c1")
        r1 = ng.next("wide_r1")
        c2 = ng.next("wide_c2")
        merged = ng.next("wide_add")
        splice = [
            helper.make_node("Conv", [out_name, w1_n], [c1], name=ng.next("conv_up")),
            helper.make_node("Relu", [c1], [r1], name=ng.next("relu_up")),
            helper.make_node("Conv", [r1, w2_n], [c2], name=ng.next("conv_dn")),
            helper.make_node("Add", [out_name, c2], [merged], name=ng.next("add_inf")),
        ]
        _rewire_downstream_uses(graph, out_name, merged, idx)
        for offset, node in enumerate(splice):
            graph.node.insert(idx + 1 + offset, node)
    return model


def apply_obfuscator(
    model: onnx.ModelProto,
    obf_id: str,
    protected_node_names: set[str] | None = None,
    seed: int = 0,
) -> onnx.ModelProto:
    """Apply a bug-preserving adversarial obfuscator to a deep copy of ``model``."""
    protected = set(protected_node_names or ())
    cloned = copy.deepcopy(model)
    if obf_id == "strip_vi":
        return _obf_strip_vi(cloned)
    if obf_id == "dynamicize_const":
        return _obf_dynamicize_const(cloned, protected, seed)
    if obf_id == "entangle_residual":
        return _obf_entangle_residual(cloned, protected, seed)
    if obf_id == "fanout_initializer":
        return _obf_fanout_initializer(cloned, protected, seed)
    if obf_id == "inject_io_traps":
        return _obf_inject_io_traps(cloned, protected, seed)
    if obf_id == "wrap_if_branch":
        return _obf_wrap_if_branch(cloned, protected, seed)
    if obf_id == "inflate_dims":
        return _obf_inflate_dims(cloned, protected, seed)
    raise ValueError(f"Unknown obf_id {obf_id!r}. Expected one of {OBFUSCATOR_IDS}")
