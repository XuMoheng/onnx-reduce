"""Homogeneous defect grafting engine and preset benchmark suite builder.

Enforces the Homogeneous Grafting Rule (DESIGN.md Section 3.3):
- Every op_type present in the grafted defect core occurs >= 20 times in the
  grafted model (via valid, live, non-triggering decoy blocks injected before
  and after the defect when the host alone has < 20 occurrences).
- Defect inputs are wired from active upstream host tensors at ``depth_ratio``
  via valid shape/dtype adapters, and defect outputs merge back into the live
  data path feeding ``graph.output`` so Stage 1 DCE keeps them alive.
- Optional adversarial obfuscators are applied sequentially and rolled back
  individually if ``verify_search_case`` fails.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from basecase_search.contracts import GatePolicy, OracleSpec, SearchCase
from basecase_search.corpus.defects import build_defect_core
from basecase_search.corpus.hosts import HOST_ARCH_IDS, build_industrial_host
from basecase_search.corpus.obfuscators import (
    _collect_existing_names,
    _infer_shape_map,
    _NameGen,
    _rewire_downstream_uses,
    apply_obfuscator,
)
from basecase_search.corpus.stress_topos import STRESS_TOPO_IDS, build_stress_host
from basecase_search.oracles.pipeline import CompilerEmulatorOracle
from basecase_search.oracles.sanity import verify_search_case
from basecase_search.oracles.spec import save_oracle_spec
from basecase_search.utils.onnx_tools import count_nodes, op_histogram, walk_all_graphs

MIN_HOMOGENEOUS_OP_COUNT = 20


def _build_host_model(host_kind: str, scale_nodes: int, seed: int) -> onnx.ModelProto:
    if host_kind in STRESS_TOPO_IDS:
        return build_stress_host(host_kind, scale_nodes=scale_nodes, seed=seed)
    if host_kind in HOST_ARCH_IDS:
        if scale_nodes <= 200:
            scale = 1
        elif scale_nodes <= 380:
            scale = 2
        else:
            scale = max(3, round(scale_nodes / 150))
        return build_industrial_host(host_kind, scale=scale, seed=seed)
    raise ValueError(
        f"Unknown host_kind {host_kind!r}. Expected one of {STRESS_TOPO_IDS + HOST_ARCH_IDS}"
    )


def _compute_live_node_indices(graph: onnx.GraphProto) -> set[int]:
    """Backward reachability from graph.output over main-graph nodes."""
    producer: dict[str, int] = {}
    for idx, node in enumerate(graph.node):
        for out in node.output:
            if out:
                producer[out] = idx

    def _collect_subgraph_refs(sub: onnx.GraphProto) -> set[str]:
        local_defs = {inp.name for inp in sub.input} | {init.name for init in sub.initializer}
        refs: set[str] = set()
        for n in sub.node:
            for out in n.output:
                if out:
                    local_defs.add(out)
        for n in sub.node:
            for inp in n.input:
                if inp and inp not in local_defs:
                    refs.add(inp)
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    refs.update(_collect_subgraph_refs(attr.g) - local_defs)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for g in attr.graphs:
                        refs.update(_collect_subgraph_refs(g) - local_defs)
        for o in sub.output:
            if o.name and o.name not in local_defs:
                refs.add(o.name)
        return refs

    live: set[int] = set()
    worklist = [out.name for out in graph.output if out.name]
    visited_tensors: set[str] = set()
    while worklist:
        tname = worklist.pop()
        if tname in visited_tensors:
            continue
        visited_tensors.add(tname)
        idx = producer.get(tname)
        if idx is None or idx in live:
            continue
        live.add(idx)
        node = graph.node[idx]
        for inp in node.input:
            if inp:
                worklist.append(inp)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                worklist.extend(_collect_subgraph_refs(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for g in attr.graphs:
                    worklist.extend(_collect_subgraph_refs(g))
    return live


def _extract_concrete_dims(vi: onnx.ValueInfoProto) -> tuple[int, list[int]]:
    tt = vi.type.tensor_type
    dims = [int(d.dim_value) for d in tt.shape.dim]
    return int(tt.elem_type), dims


def _namespace_graph(
    graph: onnx.GraphProto,
    prefix: str,
    rename_map: dict[str, str],
) -> None:
    """In-place rename all internal tensors, initializers, and node names in a defect graph."""
    for init in graph.initializer:
        if init.name not in rename_map:
            rename_map[init.name] = f"{prefix}{init.name}"
        init.name = rename_map[init.name]

    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        if vi.name not in rename_map:
            rename_map[vi.name] = f"{prefix}{vi.name}"
        vi.name = rename_map[vi.name]

    for idx, node in enumerate(graph.node):
        base_name = node.name or f"{node.op_type.lower()}_{idx}"
        node.name = f"{prefix}{base_name}"
        for i, inp in enumerate(node.input):
            if inp:
                if inp not in rename_map:
                    rename_map[inp] = f"{prefix}{inp}"
                node.input[i] = rename_map[inp]
        for i, out in enumerate(node.output):
            if out:
                if out not in rename_map:
                    rename_map[out] = f"{prefix}{out}"
                node.output[i] = rename_map[out]
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _namespace_graph(attr.g, f"{prefix}sub_", rename_map)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for gi, sub in enumerate(attr.graphs):
                    _namespace_graph(sub, f"{prefix}sub{gi}_", rename_map)


def _make_input_adapter(
    src_tensor: str,
    src_rank: int,
    target_tensor: str,
    target_dtype: int,
    target_shape: list[int],
    ng: _NameGen,
    rng: np.random.Generator,
    inits: list[onnx.TensorProto],
) -> list[onnx.NodeProto]:
    """Adapt any float32 tensor (static or symbolic) into a live non-constant target tensor."""
    nodes: list[onnx.NodeProto] = []
    axes_n = ng.next("adp_axes")
    ones_n = ng.next("adp_ones")
    pat_n = ng.next("adp_pat")
    inits.append(numpy_helper.from_array(np.arange(src_rank, dtype=np.int64), name=axes_n))
    inits.append(
        numpy_helper.from_array(np.ones((len(target_shape),), dtype=np.int64), name=ones_n)
    )
    # Non-zero positive-biased pattern ensures strong activations for D8 & all conv/matmul ops
    pat = (0.5 + np.abs(rng.standard_normal(tuple(target_shape))) * 0.4).astype(np.float32)
    inits.append(numpy_helper.from_array(pat, name=pat_n))

    rm_out = ng.next("adp_rm")
    rs_out = ng.next("adp_rs")
    nodes.append(
        helper.make_node(
            "ReduceMean", [src_tensor, axes_n], [rm_out], name=ng.next("rm"), keepdims=1
        )
    )
    nodes.append(helper.make_node("Reshape", [rm_out, ones_n], [rs_out], name=ng.next("rs")))

    if target_dtype == TensorProto.FLOAT:
        nodes.append(helper.make_node("Add", [rs_out, pat_n], [target_tensor], name=ng.next("add")))
    elif target_dtype == TensorProto.UINT8:
        fl_out = ng.next("adp_fl")
        q_s = ng.next("adp_qs")
        q_zp = ng.next("adp_qzp")
        inits.append(numpy_helper.from_array(np.array(0.05, dtype=np.float32), name=q_s))
        inits.append(numpy_helper.from_array(np.array(0, dtype=np.uint8), name=q_zp))
        nodes.append(helper.make_node("Add", [rs_out, pat_n], [fl_out], name=ng.next("add")))
        nodes.append(
            helper.make_node(
                "QuantizeLinear",
                [fl_out, q_s, q_zp],
                [target_tensor],
                name=ng.next("adp_q"),
            )
        )
    else:
        fl_out = ng.next("adp_fl")
        nodes.append(helper.make_node("Add", [rs_out, pat_n], [fl_out], name=ng.next("add")))
        nodes.append(
            helper.make_node(
                "Cast", [fl_out], [target_tensor], name=ng.next("adp_cast"), to=target_dtype
            )
        )
    return nodes


def _build_d4_dynamic_shape_web(
    anchor_tensor: str,
    anchor_dims: tuple[int | str | None, ...],
    target_shape: list[int],
    ng: _NameGen,
    inits: list[onnx.TensorProto],
) -> tuple[list[onnx.NodeProto], str]:
    """Construct a ~18-node dynamic Shape->Gather->Arithmetic->Concat web computing target_shape."""
    # Prefer an axis with a concrete int dim so Stage 1 partial shape evaluation resolves cleanly
    concrete_axis = 0
    for ax, d in enumerate(anchor_dims):
        if isinstance(d, int) and d > 0:
            concrete_axis = ax
            break

    idx_c = ng.next("d4_idx")
    zero_c = ng.next("d4_zero")
    one_c = ng.next("d4_one")
    axes0 = ng.next("d4_axes0")
    inits.extend(
        [
            numpy_helper.from_array(np.array(concrete_axis, dtype=np.int64), name=idx_c),
            numpy_helper.from_array(np.array(0, dtype=np.int64), name=zero_c),
            numpy_helper.from_array(np.array(1, dtype=np.int64), name=one_c),
            numpy_helper.from_array(np.array([0], dtype=np.int64), name=axes0),
        ]
    )

    nodes: list[onnx.NodeProto] = []
    shp = ng.next("d4_shp")
    nodes.append(helper.make_node("Shape", [anchor_tensor], [shp], name=ng.next("d4_shape")))
    g_dim = ng.next("d4_gdim")
    nodes.append(
        helper.make_node("Gather", [shp, idx_c], [g_dim], name=ng.next("d4_gather"), axis=0)
    )

    # Multi-step arithmetic identity chain producing 0 dynamically from g_dim
    g_plus = ng.next("d4_gp")
    g_diff = ng.next("d4_gd")
    z_base = ng.next("d4_zb")
    z_step = ng.next("d4_zs")
    nodes.extend(
        [
            helper.make_node("Add", [g_dim, one_c], [g_plus], name=ng.next("d4_add1")),
            helper.make_node("Sub", [g_plus, g_dim], [g_diff], name=ng.next("d4_sub1")),
            helper.make_node("Sub", [g_diff, one_c], [z_base], name=ng.next("d4_sub2")),
            helper.make_node("Mul", [z_base, g_dim], [z_step], name=ng.next("d4_mulz")),
        ]
    )

    parts: list[str] = []
    for val in target_shape:
        c_val = ng.next("d4_cval")
        inits.append(numpy_helper.from_array(np.array(int(val), dtype=np.int64), name=c_val))
        s1 = ng.next("d4_s1")
        s2 = ng.next("d4_s2")
        u = ng.next("d4_u")
        nodes.extend(
            [
                helper.make_node("Add", [z_step, c_val], [s1], name=ng.next("d4_addv")),
                helper.make_node("Add", [s1, zero_c], [s2], name=ng.next("d4_add0")),
                helper.make_node("Unsqueeze", [s2, axes0], [u], name=ng.next("d4_unsq")),
            ]
        )
        parts.append(u)

    out_vec = ng.next("d4_dyn_shape")
    nodes.append(helper.make_node("Concat", parts, [out_vec], name=ng.next("d4_concat"), axis=0))
    return nodes, out_vec


def _inject_single_decoy(
    op_type: str,
    src_tensor: str,
    src_rank: int,
    ng: _NameGen,
    rng: np.random.Generator,
    inits: list[onnx.TensorProto],
) -> tuple[list[onnx.NodeProto], str]:
    """Emit a small, live, valid, NON-TRIGGERING decoy subgraph containing ``op_type``.

    Returns ``(nodes, merged_output)`` where ``merged_output`` has the exact same shape
    and dtype as ``src_tensor`` (float32) so it splices seamlessly into any live edge.
    """
    nodes: list[onnx.NodeProto] = []
    tiny_n = ng.next("dec_tiny")
    inits.append(numpy_helper.from_array(np.array(1e-4, dtype=np.float32), name=tiny_n))

    if op_type in ("Relu", "Sigmoid"):
        t = ng.next("dec_act")
        sc = ng.next("dec_sc")
        out = ng.next("dec_out")
        nodes.extend(
            [
                helper.make_node(op_type, [src_tensor], [t], name=ng.next("dec_op")),
                helper.make_node("Mul", [t, tiny_n], [sc], name=ng.next("dec_mul")),
                helper.make_node("Add", [src_tensor, sc], [out], name=ng.next("dec_add")),
            ]
        )
        return nodes, out

    if op_type == "Add":
        zero_n = ng.next("dec_z")
        inits.append(numpy_helper.from_array(np.array(0.0, dtype=np.float32), name=zero_n))
        out = ng.next("dec_out")
        nodes.append(helper.make_node("Add", [src_tensor, zero_n], [out], name=ng.next("dec_op")))
        return nodes, out

    if op_type == "Mul":
        one_n = ng.next("dec_one")
        inits.append(numpy_helper.from_array(np.array(1.0, dtype=np.float32), name=one_n))
        out = ng.next("dec_out")
        nodes.append(helper.make_node("Mul", [src_tensor, one_n], [out], name=ng.next("dec_op")))
        return nodes, out

    if op_type == "Reshape":
        # Safe identity reshape via ReduceMean -> Reshape([1, 2, 2]) -> Add(tiny) -> back
        axes_n = ng.next("dec_ax")
        shp_a = ng.next("dec_sa")
        shp_b = ng.next("dec_sb")
        inits.extend(
            [
                numpy_helper.from_array(np.arange(src_rank, dtype=np.int64), name=axes_n),
                numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), name=shp_a),
                numpy_helper.from_array(np.ones((src_rank,), dtype=np.int64), name=shp_b),
            ]
        )
        rm = ng.next("dec_rm")
        r1 = ng.next("dec_r1")
        r2 = ng.next("dec_r2")
        sc = ng.next("dec_sc")
        out = ng.next("dec_out")
        nodes.extend(
            [
                helper.make_node(
                    "ReduceMean", [src_tensor, axes_n], [rm], name=ng.next("rm"), keepdims=1
                ),
                helper.make_node("Reshape", [rm, shp_a], [r1], name=ng.next("dec_op")),
                helper.make_node("Reshape", [r1, shp_b], [r2], name=ng.next("dec_rb")),
                helper.make_node("Mul", [r2, tiny_n], [sc], name=ng.next("sc")),
                helper.make_node("Add", [src_tensor, sc], [out], name=ng.next("add")),
            ]
        )
        return nodes, out

    # For shape-specific ops (Conv, Transpose, MatMul, Split, Q/DQ, If, ReduceSum),
    # adapt src_tensor via ReduceMean -> Reshape -> Add(small_pat) to a clean tiny fixed shape,
    # run the non-triggering decoy op, reduce back, and add with tiny gain 1e-4.
    axes_src = ng.next("dec_ax_src")
    ones_src = ng.next("dec_ones_src")
    inits.extend(
        [
            numpy_helper.from_array(np.arange(src_rank, dtype=np.int64), name=axes_src),
            numpy_helper.from_array(np.ones((src_rank,), dtype=np.int64), name=ones_src),
        ]
    )
    rm_in = ng.next("dec_rmin")
    nodes.append(
        helper.make_node(
            "ReduceMean", [src_tensor, axes_src], [rm_in], name=ng.next("rmin"), keepdims=1
        )
    )

    def _to_fixed(shape: tuple[int, ...]) -> str:
        ones_t = ng.next("dec_onest")
        pat_t = ng.next("dec_patt")
        inits.extend(
            [
                numpy_helper.from_array(np.ones((len(shape),), dtype=np.int64), name=ones_t),
                numpy_helper.from_array(
                    (rng.standard_normal(shape) * 0.05).astype(np.float32), name=pat_t
                ),
            ]
        )
        rs = ng.next("dec_rs")
        ad = ng.next("dec_ad")
        nodes.append(helper.make_node("Reshape", [rm_in, ones_t], [rs], name=ng.next("rsin")))
        nodes.append(helper.make_node("Add", [rs, pat_t], [ad], name=ng.next("adin")))
        return ad

    def _merge_back(decoy_out: str, out_rank: int) -> str:
        ax_o = ng.next("dec_axo")
        inits.append(numpy_helper.from_array(np.arange(out_rank, dtype=np.int64), name=ax_o))
        rm_o = ng.next("dec_rmo")
        rs_o = ng.next("dec_rso")
        sc_o = ng.next("dec_sco")
        merged = ng.next("dec_merged")
        nodes.extend(
            [
                helper.make_node(
                    "ReduceMean", [decoy_out, ax_o], [rm_o], name=ng.next("rmo"), keepdims=1
                ),
                helper.make_node("Reshape", [rm_o, ones_src], [rs_o], name=ng.next("rso")),
                helper.make_node("Mul", [rs_o, tiny_n], [sc_o], name=ng.next("sco")),
                helper.make_node("Add", [src_tensor, sc_o], [merged], name=ng.next("madd")),
            ]
        )
        return merged

    if op_type == "Conv":
        # Non-triggering Conv: stride=1, group=1, C=16 (%16==0), H=W=4 (even), no Add->Relu fusion
        inp4 = _to_fixed((1, 16, 4, 4))
        w = ng.next("dec_w")
        inits.append(
            numpy_helper.from_array(
                (rng.standard_normal((16, 16, 1, 1)) * 0.05).astype(np.float32), name=w
            )
        )
        c_out = ng.next("dec_conv")
        nodes.append(
            helper.make_node("Conv", [inp4, w], [c_out], name=ng.next("dec_op"), strides=[1, 1])
        )
        return nodes, _merge_back(c_out, 4)

    if op_type == "Transpose":
        # perm=[0, 1, 3, 2] != D3's [0, 2, 1, 3], not preceded by Split
        inp4 = _to_fixed((1, 4, 4, 4))
        t_out = ng.next("dec_tr")
        nodes.append(
            helper.make_node(
                "Transpose", [inp4], [t_out], name=ng.next("dec_op"), perm=[0, 1, 3, 2]
            )
        )
        return nodes, _merge_back(t_out, 4)

    if op_type == "MatMul":
        # Aligned dim=16, 2D (not 4D broadcast with Transpose, not inside If)
        inp2 = _to_fixed((4, 16))
        w = ng.next("dec_mmw")
        inits.append(
            numpy_helper.from_array(
                (rng.standard_normal((16, 16)) * 0.05).astype(np.float32), name=w
            )
        )
        m_out = ng.next("dec_mm")
        nodes.append(helper.make_node("MatMul", [inp2, w], [m_out], name=ng.next("dec_op")))
        return nodes, _merge_back(m_out, 2)

    if op_type == "Split":
        # Even split lengths [2, 2, 2, 2], slot 2 feeds Sigmoid (not Transpose/Cast)
        inp4 = _to_fixed((1, 8, 2, 2))
        sp_c = ng.next("dec_spl")
        inits.append(numpy_helper.from_array(np.array([2, 2, 2, 2], dtype=np.int64), name=sp_c))
        s0, s1, s2, s3 = ng.next("ds0"), ng.next("ds1"), ng.next("ds2"), ng.next("ds3")
        nodes.append(
            helper.make_node(
                "Split", [inp4, sp_c], [s0, s1, s2, s3], name=ng.next("dec_op"), axis=1
            )
        )
        cat = ng.next("dec_cat")
        nodes.append(
            helper.make_node("Concat", [s0, s1, s2, s3], [cat], name=ng.next("dcat"), axis=1)
        )
        return nodes, _merge_back(cat, 4)

    if op_type in ("QuantizeLinear", "DequantizeLinear"):
        # Clean Q->DQ pair with zp=0 and identical scale 0.05 (no Conv between DQ and Q)
        inp4 = _to_fixed((1, 4, 2, 2))
        qs = ng.next("dec_qs")
        qz = ng.next("dec_qz")
        inits.extend(
            [
                numpy_helper.from_array(np.array(0.05, dtype=np.float32), name=qs),
                numpy_helper.from_array(np.array(0, dtype=np.uint8), name=qz),
            ]
        )
        q_out = ng.next("dec_q")
        dq_out = ng.next("dec_dq")
        nodes.append(
            helper.make_node("QuantizeLinear", [inp4, qs, qz], [q_out], name=ng.next("dec_op_q"))
        )
        nodes.append(
            helper.make_node(
                "DequantizeLinear", [q_out, qs, qz], [dq_out], name=ng.next("dec_op_dq")
            )
        )
        return nodes, _merge_back(dq_out, 4)

    if op_type == "If":
        # Non-triggering If: branches only run Relu/Sigmoid (no MatMul!) on outer aligned tensor
        inp3 = _to_fixed((1, 4, 16))
        cond_n = ng.next("dec_cond")
        inits.append(numpy_helper.from_array(np.array(True, dtype=np.bool_), name=cond_n))
        t_out = ng.next("dec_ift")
        e_out = ng.next("dec_ife")
        then_g = helper.make_graph(
            [helper.make_node("Relu", [inp3], [t_out], name=ng.next("dif_tr"))],
            ng.next("dif_tg"),
            [],
            [helper.make_tensor_value_info(t_out, TensorProto.FLOAT, [1, 4, 16])],
        )
        else_g = helper.make_graph(
            [helper.make_node("Sigmoid", [inp3], [e_out], name=ng.next("dif_er"))],
            ng.next("dif_eg"),
            [],
            [helper.make_tensor_value_info(e_out, TensorProto.FLOAT, [1, 4, 16])],
        )
        if_out = ng.next("dec_ifo")
        nodes.append(
            helper.make_node(
                "If",
                [cond_n],
                [if_out],
                name=ng.next("dec_op"),
                then_branch=then_g,
                else_branch=else_g,
            )
        )
        return nodes, _merge_back(if_out, 3)

    if op_type == "ReduceSum":
        # Reduction axis len=8 (< 33), feeds Sigmoid (not Mul!) so never triggers D8
        inp3 = _to_fixed((1, 4, 8))
        ax_last = ng.next("dec_axl")
        inits.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), name=ax_last))
        rs_out = ng.next("dec_rsum")
        sig_out = ng.next("dec_rsig")
        nodes.append(
            helper.make_node(
                "ReduceSum", [inp3, ax_last], [rs_out], name=ng.next("dec_op"), keepdims=1
            )
        )
        nodes.append(helper.make_node("Sigmoid", [rs_out], [sig_out], name=ng.next("drsig")))
        return nodes, _merge_back(sig_out, 3)

    # Generic fallback (Identity)
    out = ng.next("dec_out")
    nodes.append(helper.make_node("Identity", [src_tensor], [out], name=ng.next("dec_id")))
    return nodes, out


def _ensure_homogeneous_ops(
    model: onnx.ModelProto,
    defect_ops: set[str],
    protected_nodes: set[str],
    seed: int,
    min_count: int = MIN_HOMOGENEOUS_OP_COUNT,
) -> None:
    """Enforce op_histogram(model)[op] >= min_count for every op_type in defect_ops."""
    graph = model.graph
    ng = _NameGen("homo", _collect_existing_names(model))
    rng = np.random.default_rng(seed + 909)

    for op_type in sorted(defect_ops):
        hist = op_histogram(model)
        current = hist.get(op_type, 0)
        if current >= min_count:
            continue
        needed = min_count - current

        shape_map = _infer_shape_map(model)
        live_indices = _compute_live_node_indices(graph)
        protected_idxs = [i for i, n in enumerate(graph.node) if n.name in protected_nodes]
        first_p = min(protected_idxs) if protected_idxs else len(graph.node) // 2
        last_p = max(protected_idxs) if protected_idxs else len(graph.node) // 2

        # Find live float anchor upstream and downstream of the defect core
        def _find_anchor(
            idx_range: range,
            live_set: set[int] = live_indices,
            smap: dict[str, tuple[int, tuple[int | str | None, ...]]] = shape_map,
        ) -> tuple[int, str, int] | None:
            for idx in idx_range:
                if idx not in live_set:
                    continue
                node = graph.node[idx]
                if node.name in protected_nodes or not node.output:
                    continue
                out_n = node.output[0]
                if out_n in smap:
                    dt, dims = smap[out_n]
                    if dt == TensorProto.FLOAT and len(dims) >= 1:
                        return idx, out_n, len(dims)
            return None

        up_anchor = _find_anchor(range(max(0, first_p - 1), -1, -1))
        dn_anchor = _find_anchor(range(min(len(graph.node) - 1, last_p + 1), len(graph.node)))
        if up_anchor is None and dn_anchor is None:
            up_anchor = _find_anchor(range(len(graph.node)))
        if up_anchor is None and dn_anchor is None:
            continue

        # Split decoy injections across downstream and upstream anchors (insert downstream first so up idx stays valid!)
        if up_anchor is not None and dn_anchor is not None and up_anchor[0] != dn_anchor[0]:
            n_dn = needed // 2
            n_up = needed - n_dn
            targets = [(dn_anchor, n_dn), (up_anchor, n_up)]
        elif dn_anchor is not None:
            targets = [(dn_anchor, needed)]
        else:
            assert up_anchor is not None
            targets = [(up_anchor, needed)]

        for (anchor_idx, anchor_name, anchor_rank), count in targets:
            if count <= 0:
                continue
            cur = anchor_name
            batch_nodes: list[onnx.NodeProto] = []
            batch_inits: list[onnx.TensorProto] = []
            for _ in range(count):
                d_nodes, nxt = _inject_single_decoy(op_type, cur, anchor_rank, ng, rng, batch_inits)
                batch_nodes.extend(d_nodes)
                cur = nxt
            _rewire_downstream_uses(graph, anchor_name, cur, anchor_idx)
            for offset, n_proto in enumerate(batch_nodes):
                graph.node.insert(anchor_idx + 1 + offset, n_proto)
            graph.initializer.extend(batch_inits)


def _exempt_host_io_if_needed(host: onnx.ModelProto, gate: GatePolicy) -> GatePolicy:
    """Exempt original host IO names that are non-float/quant or have symbolic/unknown dims."""
    allowed_types = {
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.DOUBLE,
        TensorProto.UINT8,
        TensorProto.INT8,
        TensorProto.UINT16,
        TensorProto.INT16,
    }
    exempt_in = list(gate.exempt_input_names)
    exempt_out = list(gate.exempt_output_names)
    init_names = {init.name for init in host.graph.initializer}

    for vi in host.graph.input:
        if vi.name in init_names:
            continue
        tt = vi.type.tensor_type
        needs = (
            tt.elem_type not in allowed_types or not tt.HasField("shape") or len(tt.shape.dim) == 0
        )
        if not needs:
            for d in tt.shape.dim:
                if not (d.HasField("dim_value") and d.dim_value > 0):
                    needs = True
                    break
        if needs and vi.name not in exempt_in:
            exempt_in.append(vi.name)

    for vi in host.graph.output:
        tt = vi.type.tensor_type
        needs = (
            tt.elem_type not in allowed_types or not tt.HasField("shape") or len(tt.shape.dim) == 0
        )
        if not needs:
            for d in tt.shape.dim:
                if not (d.HasField("dim_value") and d.dim_value > 0):
                    needs = True
                    break
        if needs and vi.name not in exempt_out:
            exempt_out.append(vi.name)

    return GatePolicy(
        forbid_non_float_quant_io=gate.forbid_non_float_quant_io,
        forbid_scalar_or_unknown_io=gate.forbid_scalar_or_unknown_io,
        exempt_input_names=tuple(exempt_in),
        exempt_output_names=tuple(exempt_out),
        enable_dce=gate.enable_dce,
        enable_const_fold=gate.enable_const_fold,
        max_const_fold_elements=gate.max_const_fold_elements,
        enable_escape_inhibition=gate.enable_escape_inhibition,
    )


def graft_case(
    case_id: str,
    host_kind: str,
    defect_id: str,
    out_dir: Path,
    scale_nodes: int = 220,
    depth_ratio: float = 0.55,
    obfuscations: Sequence[str] = (),
    seed: int = 0,
) -> SearchCase:
    """Graft defect core ``defect_id`` into ``host_kind``, enforce >=20x op homogeneity,
    apply requested obfuscators, verify via ``verify_search_case``, and write artifacts."""
    if not (0.05 <= depth_ratio <= 0.95):
        raise ValueError(f"depth_ratio must be in [0.05, 0.95], got {depth_ratio}")

    host = _build_host_model(host_kind, scale_nodes=scale_nodes, seed=seed)
    gt_model, base_spec = build_defect_core(defect_id, seed=seed)

    # Exempt any original host IO with symbolic dims / special dtypes (e.g. T4)
    gate = _exempt_host_io_if_needed(host, base_spec.gate)
    spec = OracleSpec(
        defect_id=base_spec.defect_id,
        target_signature=base_spec.target_signature,
        signature_regex=base_spec.signature_regex,
        gate=gate,
        predicate_params=dict(base_spec.predicate_params),
    )

    grafted = copy.deepcopy(host)
    graph = grafted.graph
    shape_map = _infer_shape_map(grafted)
    live_indices = _compute_live_node_indices(graph)

    # Locate live float32 anchor near depth_ratio
    live_float_nodes: list[tuple[int, str, tuple[int | str | None, ...]]] = []
    for idx, node in enumerate(graph.node):
        if idx not in live_indices or not node.output:
            continue
        out_n = node.output[0]
        if out_n in shape_map:
            dt, dims = shape_map[out_n]
            if dt == TensorProto.FLOAT and len(dims) >= 1:
                live_float_nodes.append((idx, out_n, dims))

    if not live_float_nodes:
        raise RuntimeError(f"Host {host_kind} has no live float32 intermediate nodes to graft into")

    pick_pos = min(len(live_float_nodes) - 1, max(0, int(len(live_float_nodes) * depth_ratio)))
    anchor_idx, anchor_name, anchor_dims = live_float_nodes[pick_pos]
    alt_pos = max(0, pick_pos - max(1, len(live_float_nodes) // 10))
    _, alt_anchor_name, alt_anchor_dims = live_float_nodes[alt_pos]

    # Clone & namespace the defect core
    defect_clone = copy.deepcopy(gt_model)
    prefix = f"graft_{defect_id.lower()[:4]}_"
    rename_map: dict[str, str] = {}
    _namespace_graph(defect_clone.graph, prefix, rename_map)
    protected_nodes = {node.name for node in defect_clone.graph.node if node.name}

    ng = _NameGen("grf", _collect_existing_names(grafted) | set(rename_map.values()))
    rng = np.random.default_rng(seed + 1337)

    splice_nodes: list[onnx.NodeProto] = []
    splice_inits: list[onnx.TensorProto] = list(defect_clone.graph.initializer)

    # Wire each defect core input from anchor (and alt_anchor for 2nd input, e.g. D3)
    for inp_i, def_inp in enumerate(defect_clone.graph.input):
        src_n = anchor_name if inp_i == 0 else alt_anchor_name
        src_dims = anchor_dims if inp_i == 0 else alt_anchor_dims
        t_dtype, t_shape = _extract_concrete_dims(def_inp)
        splice_nodes.extend(
            _make_input_adapter(
                src_n,
                len(src_dims),
                def_inp.name,
                t_dtype,
                t_shape,
                ng,
                rng,
                splice_inits,
            )
        )

    # Special enrichment for D4: replace static target_shape initializer with dynamic shape web
    # rooted at graph.input[0] (long-range realistic shape dependency with concrete dim axis)
    defect_nodes = list(defect_clone.graph.node)
    if defect_id == "D4_DYNAMIC_RESHAPE_VAL" and defect_nodes:
        rs_node = defect_nodes[0]
        static_shape_name = rs_node.input[1]
        target_vec = [1, 2, 37]
        for init in splice_inits:
            if init.name == static_shape_name:
                target_vec = [int(x) for x in numpy_helper.to_array(init).reshape(-1)]
                break
        init_names = {init.name for init in graph.initializer}
        shape_src_name = anchor_name
        shape_src_dims: tuple[int | str | None, ...] = anchor_dims
        for gi in graph.input:
            if gi.name not in init_names:
                shape_src_name = gi.name
                shape_src_dims = tuple(
                    int(d.dim_value)
                    if (d.HasField("dim_value") and d.dim_value > 0)
                    else (str(d.dim_param) if d.HasField("dim_param") and d.dim_param else None)
                    for d in gi.type.tensor_type.shape.dim
                )
                break
        dyn_nodes, dyn_shape_name = _build_d4_dynamic_shape_web(
            shape_src_name, shape_src_dims, target_vec, ng, splice_inits
        )
        splice_nodes.extend(dyn_nodes)
        rs_node.input[1] = dyn_shape_name

    splice_nodes.extend(defect_nodes)

    # Special enrichment for D5: keep slots 0, 1, 3 of Split live in the grafted graph
    extra_live_tensors: list[tuple[str, int]] = []
    if defect_id == "D5_SPLIT_NONZERO_SLOT" and defect_nodes:
        split_node = defect_nodes[0]
        for slot_i in (0, 1, 3):
            if slot_i < len(split_node.output):
                slot_out = split_node.output[slot_i]
                act_out = ng.next(f"d5_live_s{slot_i}")
                op_nm = "Relu" if slot_i != 1 else "Sigmoid"
                splice_nodes.append(
                    helper.make_node(op_nm, [slot_out], [act_out], name=ng.next("d5_slot_act"))
                )
                extra_live_tensors.append((act_out, 4))

    # Merge defect output back into live host path
    def_out_vi = defect_clone.graph.output[0]
    def_out_dtype, def_out_shape = _extract_concrete_dims(def_out_vi)
    def_out_tensor = def_out_vi.name

    if def_out_dtype == TensorProto.UINT8:
        dq_s = ng.next("out_dqs")
        dq_zp = ng.next("out_dqzp")
        splice_inits.extend(
            [
                numpy_helper.from_array(np.array(0.05, dtype=np.float32), name=dq_s),
                numpy_helper.from_array(np.array(0, dtype=np.uint8), name=dq_zp),
            ]
        )
        fl_out = ng.next("def_out_f32")
        splice_nodes.append(
            helper.make_node(
                "DequantizeLinear", [def_out_tensor, dq_s, dq_zp], [fl_out], name=ng.next("out_dq")
            )
        )
        def_out_tensor = fl_out

    # Reduce defect output to scalar-shaped [1, ..., 1]
    def_axes = ng.next("def_out_axes")
    splice_inits.append(
        numpy_helper.from_array(np.arange(len(def_out_shape), dtype=np.int64), name=def_axes)
    )
    def_rm = ng.next("def_out_rm")
    splice_nodes.append(
        helper.make_node(
            "ReduceMean", [def_out_tensor, def_axes], [def_rm], name=ng.next("def_rm"), keepdims=1
        )
    )

    # Fold extra D5 live slot tensors into def_rm so slots 0, 1, 3 are also live
    merged_signal = def_rm
    for ex_t, ex_rank in extra_live_tensors:
        ex_ax = ng.next("ex_ax")
        ex_ones = ng.next("ex_ones")
        ex_tiny = ng.next("ex_tiny")
        splice_inits.extend(
            [
                numpy_helper.from_array(np.arange(ex_rank, dtype=np.int64), name=ex_ax),
                numpy_helper.from_array(
                    np.ones((len(def_out_shape),), dtype=np.int64), name=ex_ones
                ),
                numpy_helper.from_array(np.array(1e-3, dtype=np.float32), name=ex_tiny),
            ]
        )
        ex_rm = ng.next("ex_rm")
        ex_rs = ng.next("ex_rs")
        ex_sc = ng.next("ex_sc")
        ex_add = ng.next("ex_add")
        splice_nodes.extend(
            [
                helper.make_node(
                    "ReduceMean", [ex_t, ex_ax], [ex_rm], name=ng.next("exrm"), keepdims=1
                ),
                helper.make_node("Reshape", [ex_rm, ex_ones], [ex_rs], name=ng.next("exrs")),
                helper.make_node("Mul", [ex_rs, ex_tiny], [ex_sc], name=ng.next("exsc")),
                helper.make_node("Add", [merged_signal, ex_sc], [ex_add], name=ng.next("exad")),
            ]
        )
        merged_signal = ex_add

    if defect_id == "D8_E2E_FP16_ACCUM_OVERFLOW":
        # Merge directly into the final graph.output[0] with gain 1.0 so Stage 4 numeric diff never attenuates
        for offset, n_proto in enumerate(splice_nodes):
            graph.node.insert(anchor_idx + 1 + offset, n_proto)
        graph.initializer.extend(splice_inits)

        out0_vi = graph.output[0]
        out0_name = out0_vi.name
        out0_rank = len(out0_vi.type.tensor_type.shape.dim)
        ones_out0 = ng.next("d8_ones_out0")
        graph.initializer.append(
            numpy_helper.from_array(np.ones((out0_rank,), dtype=np.int64), name=ones_out0)
        )
        # Rename producer of out0_name to pre_out0, then Add(pre_out0, reshaped_signal) -> out0_name
        pre_out0 = ng.next("pre_out0")
        for node in graph.node:
            for oi, o in enumerate(node.output):
                if o == out0_name:
                    node.output[oi] = pre_out0
            for ii, inp in enumerate(node.input):
                if inp == out0_name:
                    node.input[ii] = pre_out0
        sig_rs = ng.next("d8_sig_rs")
        graph.node.append(
            helper.make_node("Reshape", [merged_signal, ones_out0], [sig_rs], name=ng.next("d8_rs"))
        )
        graph.node.append(
            helper.make_node("Add", [pre_out0, sig_rs], [out0_name], name=ng.next("d8_merge_out"))
        )
    else:
        ones_anc = ng.next("anc_ones")
        gain_n = ng.next("anc_gain")
        splice_inits.extend(
            [
                numpy_helper.from_array(
                    np.ones((len(anchor_dims),), dtype=np.int64), name=ones_anc
                ),
                numpy_helper.from_array(np.array(0.01, dtype=np.float32), name=gain_n),
            ]
        )
        sig_rs = ng.next("sig_rs")
        sig_sc = ng.next("sig_sc")
        merged_anc = ng.next("merged_anc")
        splice_nodes.extend(
            [
                helper.make_node(
                    "Reshape", [merged_signal, ones_anc], [sig_rs], name=ng.next("sgrs")
                ),
                helper.make_node("Mul", [sig_rs, gain_n], [sig_sc], name=ng.next("sgsc")),
                helper.make_node("Add", [anchor_name, sig_sc], [merged_anc], name=ng.next("sgadd")),
            ]
        )
        _rewire_downstream_uses(graph, anchor_name, merged_anc, anchor_idx)
        for offset, n_proto in enumerate(splice_nodes):
            graph.node.insert(anchor_idx + 1 + offset, n_proto)
        graph.initializer.extend(splice_inits)

    # Enforce Homogeneous Grafting Rule (>= 20 occurrences of every defect op_type)
    defect_ops = set(op_histogram(gt_model).keys())
    _ensure_homogeneous_ops(
        grafted,
        defect_ops=defect_ops,
        protected_nodes=protected_nodes,
        seed=seed,
        min_count=MIN_HOMOGENEOUS_OP_COUNT,
    )

    # Re-run shape inference unless T4_ZERO_VALUE_INFO (which intentionally strips value_info)
    if host_kind == "T4_ZERO_VALUE_INFO":
        for g in walk_all_graphs(grafted):
            del g.value_info[:]
    else:
        grafted = onnx.shape_inference.infer_shapes(grafted, check_type=True, strict_mode=False)

    # Prepare case directory and write ground_truth + oracle_spec first
    case_dir = Path(out_dir) / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    input_path = case_dir / "input.onnx"
    gt_path = case_dir / "ground_truth.onnx"
    spec_path = case_dir / "oracle_spec.json"

    onnx.save(gt_model, str(gt_path))
    save_oracle_spec(spec, spec_path)

    # Apply requested obfuscators sequentially, rolling back any that break validity/repro
    applied_obfs: list[str] = []
    cur_model = grafted
    oracle = CompilerEmulatorOracle(spec)

    for obf_idx, obf_id in enumerate(obfuscations):
        try:
            cand = apply_obfuscator(
                cur_model,
                obf_id,
                protected_node_names=protected_nodes,
                seed=seed + obf_idx * 17,
            )
            onnx.checker.check_model(cand)
            res = oracle.evaluate_proto(cand)
            if res.exit_code == 1 and res.signature == spec.target_signature:
                cur_model = cand
                applied_obfs.append(obf_id)
        except Exception:
            continue

    onnx.save(cur_model, str(input_path))
    init_total, _ = count_nodes(cur_model)
    gt_total, _ = count_nodes(gt_model)

    case = SearchCase(
        case_id=case_id,
        host_kind=host_kind,
        defect_id=defect_id,
        seed=seed,
        input_model_path=input_path,
        ground_truth_model_path=gt_path,
        initial_nodes=init_total,
        ground_truth_nodes=gt_total,
        oracle_spec_path=spec_path,
        applied_obfuscations=tuple(applied_obfs),
    )

    ok, reason = verify_search_case(case)
    if not ok:
        raise RuntimeError(f"Grafted SearchCase {case_id!r} failed verify_search_case: {reason}")
    return case


def _preset_recipes(preset: str) -> list[tuple[str, str, int, float, tuple[str, ...]]]:
    """Return list of (host_kind, defect_id, scale_nodes, depth_ratio, obfuscations)."""
    if preset == "quick":
        # 16 diverse cases (~150-250 nodes) covering all D1..D8, T1..T8, and all 5 Host_*
        return [
            ("T1_HOMO_STAGE_STACK", "D1_CONV_ODD_TILE", 180, 0.55, ("strip_vi",)),
            ("T1_HOMO_STAGE_STACK", "D2_FUSION_SINK_ESCAPE", 180, 0.50, ("entangle_residual",)),
            (
                "T2_SHAPE_SPAGHETTI",
                "D4_DYNAMIC_RESHAPE_VAL",
                180,
                0.60,
                ("strip_vi", "dynamicize_const"),
            ),
            ("T3_COUPLED_BRANCHES", "D3_ASYM_BROADCAST_3OP", 180, 0.55, ("entangle_residual",)),
            ("T4_ZERO_VALUE_INFO", "D1_CONV_ODD_TILE", 180, 0.50, ("inject_io_traps",)),
            ("T5_MULTI_SLOT_ROUTING", "D5_SPLIT_NONZERO_SLOT", 180, 0.55, ("strip_vi",)),
            ("T6_QDQ_SHARED_PARAMS", "D6_QDQ_SCALE_DRIFT", 180, 0.50, ("fanout_initializer",)),
            ("T7_NESTED_SUBGRAPH", "D7_SUBGRAPH_CAPTURE_CRASH", 180, 0.55, ("strip_vi",)),
            ("T8_DECOY_MINEFIELD", "D8_E2E_FP16_ACCUM_OVERFLOW", 180, 0.60, ("entangle_residual",)),
            (
                "T2_SHAPE_SPAGHETTI",
                "D2_FUSION_SINK_ESCAPE",
                180,
                0.45,
                ("inject_io_traps", "strip_vi"),
            ),
            ("T4_ZERO_VALUE_INFO", "D4_DYNAMIC_RESHAPE_VAL", 180, 0.55, ("dynamicize_const",)),
            (
                "Host_ResNetFPN_Det",
                "D2_FUSION_SINK_ESCAPE",
                200,
                0.55,
                ("strip_vi", "inject_io_traps"),
            ),
            (
                "Host_ViT_DynamicMask",
                "D3_ASYM_BROADCAST_3OP",
                200,
                0.55,
                ("strip_vi", "dynamicize_const"),
            ),
            ("Host_LLM_RoPE_GQA", "D8_E2E_FP16_ACCUM_OVERFLOW", 200, 0.55, ("strip_vi",)),
            ("Host_ConvNeXt_QDQ", "D6_QDQ_SCALE_DRIFT", 200, 0.55, ("fanout_initializer",)),
            ("Host_Conformer_ControlFlow", "D5_SPLIT_NONZERO_SLOT", 200, 0.55, ("wrap_if_branch",)),
        ]

    if preset == "core":
        # 36 cases (~200-450 nodes) covering D1..D8 across T1..T8 and all 5 Host_* with rich obfuscations
        return [
            # T1..T8 x matched primary defects (16 cases)
            ("T1_HOMO_STAGE_STACK", "D1_CONV_ODD_TILE", 240, 0.55, ()),
            (
                "T1_HOMO_STAGE_STACK",
                "D2_FUSION_SINK_ESCAPE",
                240,
                0.60,
                ("strip_vi", "entangle_residual"),
            ),
            (
                "T2_SHAPE_SPAGHETTI",
                "D4_DYNAMIC_RESHAPE_VAL",
                240,
                0.55,
                ("strip_vi", "dynamicize_const"),
            ),
            ("T2_SHAPE_SPAGHETTI", "D1_CONV_ODD_TILE", 240, 0.45, ("inject_io_traps",)),
            ("T3_COUPLED_BRANCHES", "D3_ASYM_BROADCAST_3OP", 240, 0.55, ("entangle_residual",)),
            (
                "T3_COUPLED_BRANCHES",
                "D2_FUSION_SINK_ESCAPE",
                240,
                0.65,
                ("strip_vi", "inject_io_traps"),
            ),
            ("T4_ZERO_VALUE_INFO", "D1_CONV_ODD_TILE", 240, 0.50, ("inject_io_traps",)),
            ("T4_ZERO_VALUE_INFO", "D3_ASYM_BROADCAST_3OP", 240, 0.60, ("entangle_residual",)),
            (
                "T4_ZERO_VALUE_INFO",
                "D4_DYNAMIC_RESHAPE_VAL",
                240,
                0.55,
                ("dynamicize_const", "inject_io_traps"),
            ),
            ("T5_MULTI_SLOT_ROUTING", "D5_SPLIT_NONZERO_SLOT", 240, 0.55, ("strip_vi",)),
            (
                "T5_MULTI_SLOT_ROUTING",
                "D8_E2E_FP16_ACCUM_OVERFLOW",
                240,
                0.50,
                ("entangle_residual",),
            ),
            ("T6_QDQ_SHARED_PARAMS", "D6_QDQ_SCALE_DRIFT", 240, 0.55, ("fanout_initializer",)),
            (
                "T6_QDQ_SHARED_PARAMS",
                "D2_FUSION_SINK_ESCAPE",
                240,
                0.45,
                ("strip_vi", "fanout_initializer"),
            ),
            ("T7_NESTED_SUBGRAPH", "D7_SUBGRAPH_CAPTURE_CRASH", 240, 0.55, ("strip_vi",)),
            ("T7_NESTED_SUBGRAPH", "D5_SPLIT_NONZERO_SLOT", 240, 0.50, ("wrap_if_branch",)),
            ("T8_DECOY_MINEFIELD", "D1_CONV_ODD_TILE", 260, 0.60, ("strip_vi", "inflate_dims")),
            (
                "T8_DECOY_MINEFIELD",
                "D4_DYNAMIC_RESHAPE_VAL",
                260,
                0.50,
                ("dynamicize_const", "inject_io_traps"),
            ),
            ("T8_DECOY_MINEFIELD", "D8_E2E_FP16_ACCUM_OVERFLOW", 260, 0.55, ("strip_vi",)),
            # Industrial Hosts x D1..D8 (18 cases)
            ("Host_ResNetFPN_Det", "D1_CONV_ODD_TILE", 280, 0.55, ("strip_vi",)),
            (
                "Host_ResNetFPN_Det",
                "D2_FUSION_SINK_ESCAPE",
                280,
                0.60,
                ("entangle_residual", "inject_io_traps"),
            ),
            ("Host_ResNetFPN_Det", "D5_SPLIT_NONZERO_SLOT", 280, 0.50, ("fanout_initializer",)),
            ("Host_ResNetFPN_Det", "D8_E2E_FP16_ACCUM_OVERFLOW", 280, 0.65, ("inflate_dims",)),
            (
                "Host_ViT_DynamicMask",
                "D3_ASYM_BROADCAST_3OP",
                300,
                0.55,
                ("strip_vi", "dynamicize_const"),
            ),
            (
                "Host_ViT_DynamicMask",
                "D4_DYNAMIC_RESHAPE_VAL",
                300,
                0.50,
                ("strip_vi", "inject_io_traps"),
            ),
            (
                "Host_ViT_DynamicMask",
                "D2_FUSION_SINK_ESCAPE",
                300,
                0.60,
                ("entangle_residual", "strip_vi"),
            ),
            (
                "Host_ViT_DynamicMask",
                "D8_E2E_FP16_ACCUM_OVERFLOW",
                300,
                0.55,
                ("dynamicize_const",),
            ),
            (
                "Host_LLM_RoPE_GQA",
                "D3_ASYM_BROADCAST_3OP",
                280,
                0.55,
                ("strip_vi", "inject_io_traps"),
            ),
            (
                "Host_LLM_RoPE_GQA",
                "D4_DYNAMIC_RESHAPE_VAL",
                280,
                0.50,
                ("dynamicize_const", "strip_vi"),
            ),
            ("Host_LLM_RoPE_GQA", "D8_E2E_FP16_ACCUM_OVERFLOW", 280, 0.60, ("entangle_residual",)),
            ("Host_LLM_RoPE_GQA", "D7_SUBGRAPH_CAPTURE_CRASH", 280, 0.55, ("wrap_if_branch",)),
            (
                "Host_ConvNeXt_QDQ",
                "D6_QDQ_SCALE_DRIFT",
                280,
                0.55,
                ("strip_vi", "fanout_initializer"),
            ),
            (
                "Host_ConvNeXt_QDQ",
                "D1_CONV_ODD_TILE",
                280,
                0.60,
                ("inject_io_traps", "inflate_dims"),
            ),
            (
                "Host_ConvNeXt_QDQ",
                "D2_FUSION_SINK_ESCAPE",
                280,
                0.50,
                ("strip_vi", "entangle_residual"),
            ),
            (
                "Host_Conformer_ControlFlow",
                "D5_SPLIT_NONZERO_SLOT",
                280,
                0.55,
                ("strip_vi", "inject_io_traps"),
            ),
            (
                "Host_Conformer_ControlFlow",
                "D7_SUBGRAPH_CAPTURE_CRASH",
                280,
                0.50,
                ("entangle_residual",),
            ),
            (
                "Host_Conformer_ControlFlow",
                "D6_QDQ_SCALE_DRIFT",
                280,
                0.60,
                ("wrap_if_branch", "strip_vi"),
            ),
        ]

    if preset == "stress":
        # 16 large cases (500-800 nodes) with stacked obfuscators
        return [
            (
                "T1_HOMO_STAGE_STACK",
                "D1_CONV_ODD_TILE",
                600,
                0.55,
                ("strip_vi", "inject_io_traps", "inflate_dims"),
            ),
            (
                "T1_HOMO_STAGE_STACK",
                "D2_FUSION_SINK_ESCAPE",
                600,
                0.65,
                ("strip_vi", "entangle_residual", "inject_io_traps"),
            ),
            (
                "T2_SHAPE_SPAGHETTI",
                "D4_DYNAMIC_RESHAPE_VAL",
                560,
                0.55,
                ("strip_vi", "dynamicize_const", "inject_io_traps"),
            ),
            (
                "T3_COUPLED_BRANCHES",
                "D3_ASYM_BROADCAST_3OP",
                600,
                0.60,
                ("strip_vi", "entangle_residual", "fanout_initializer"),
            ),
            (
                "T4_ZERO_VALUE_INFO",
                "D1_CONV_ODD_TILE",
                580,
                0.55,
                ("inject_io_traps", "entangle_residual"),
            ),
            (
                "T5_MULTI_SLOT_ROUTING",
                "D5_SPLIT_NONZERO_SLOT",
                580,
                0.60,
                ("strip_vi", "wrap_if_branch", "inject_io_traps"),
            ),
            (
                "T6_QDQ_SHARED_PARAMS",
                "D6_QDQ_SCALE_DRIFT",
                580,
                0.55,
                ("strip_vi", "fanout_initializer"),
            ),
            (
                "T7_NESTED_SUBGRAPH",
                "D7_SUBGRAPH_CAPTURE_CRASH",
                560,
                0.55,
                ("strip_vi", "entangle_residual"),
            ),
            (
                "T8_DECOY_MINEFIELD",
                "D8_E2E_FP16_ACCUM_OVERFLOW",
                600,
                0.60,
                ("strip_vi", "entangle_residual"),
            ),
            (
                "T8_DECOY_MINEFIELD",
                "D2_FUSION_SINK_ESCAPE",
                600,
                0.50,
                ("strip_vi", "inject_io_traps", "wrap_if_branch"),
            ),
            (
                "Host_ResNetFPN_Det",
                "D2_FUSION_SINK_ESCAPE",
                550,
                0.55,
                ("strip_vi", "entangle_residual", "inject_io_traps"),
            ),
            (
                "Host_ViT_DynamicMask",
                "D3_ASYM_BROADCAST_3OP",
                550,
                0.55,
                ("strip_vi", "dynamicize_const", "inject_io_traps"),
            ),
            (
                "Host_LLM_RoPE_GQA",
                "D8_E2E_FP16_ACCUM_OVERFLOW",
                550,
                0.55,
                ("strip_vi", "entangle_residual"),
            ),
            (
                "Host_ConvNeXt_QDQ",
                "D6_QDQ_SCALE_DRIFT",
                550,
                0.55,
                ("strip_vi", "fanout_initializer", "inflate_dims"),
            ),
            (
                "Host_Conformer_ControlFlow",
                "D5_SPLIT_NONZERO_SLOT",
                550,
                0.55,
                ("strip_vi", "wrap_if_branch", "inject_io_traps"),
            ),
            (
                "Host_Conformer_ControlFlow",
                "D7_SUBGRAPH_CAPTURE_CRASH",
                550,
                0.50,
                ("strip_vi", "entangle_residual"),
            ),
        ]

    raise ValueError(f"Unknown preset {preset!r}. Expected 'quick', 'core', or 'stress'")


def build_preset_suite(preset: str, out_dir: Path, seed: int = 0) -> list[SearchCase]:
    """Generate a verified preset suite ('quick', 'core', or 'stress') into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recipes = _preset_recipes(preset)
    cases: list[SearchCase] = []

    for idx, (host_kind, defect_id, scale_nodes, depth_ratio, obfs) in enumerate(recipes):
        short_host = host_kind.replace("Host_", "H_").split("_")[:2]
        short_def = defect_id.split("_")[0]
        case_id = f"{preset}_{idx + 1:02d}_{short_def}_{'_'.join(short_host)}"
        case = graft_case(
            case_id=case_id,
            host_kind=host_kind,
            defect_id=defect_id,
            out_dir=out_dir,
            scale_nodes=scale_nodes,
            depth_ratio=depth_ratio,
            obfuscations=obfs,
            seed=seed + idx * 31,
        )
        cases.append(case)

    manifest_path = out_dir / "suite_manifest.json"
    manifest_payload = {
        "preset": preset,
        "seed": seed,
        "case_count": len(cases),
        "cases": [c.to_dict() for c in cases],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return cases
