"""Industrial exported-style ONNX host architecture generators (200-600+ nodes).

Pure onnx.helper + numpy implementations (zero external downloads), opset 18, IR 9.
All architectures avoid accidental triggers of D1..D8 prior to defect grafting.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper

from basecase_search.corpus.stress_topos import _GraphBuilder

HOST_ARCH_IDS: tuple[str, ...] = (
    "Host_ResNetFPN_Det",
    "Host_ViT_DynamicMask",
    "Host_LLM_RoPE_GQA",
    "Host_ConvNeXt_QDQ",
    "Host_Conformer_ControlFlow",
)


def _add_bn(gb: _GraphBuilder, inp: str, channels: int) -> str:
    scale = gb.add_const_array(gb.uid("bn_s"), np.ones((channels,), dtype=np.float32))
    bias = gb.add_const_array(gb.uid("bn_b"), np.zeros((channels,), dtype=np.float32))
    mean = gb.add_const_array(gb.uid("bn_m"), np.zeros((channels,), dtype=np.float32))
    var = gb.add_const_array(gb.uid("bn_v"), np.ones((channels,), dtype=np.float32))
    out = gb.uid("bn_out")
    gb.add_node("BatchNormalization", [inp, scale, bias, mean, var], [out], epsilon=1e-5)
    return out


def _add_decomposed_layernorm(
    gb: _GraphBuilder,
    inp: str,
    dim: int,
    axes_last: str,
    eps: str,
    two: str,
) -> str:
    """9-op decomposed LayerNorm (ReduceMean->Sub->Pow->ReduceMean->Add->Sqrt->Div->Mul->Add)."""
    mean = gb.uid("ln_mean")
    gb.add_node("ReduceMean", [inp, axes_last], [mean], keepdims=1)
    diff = gb.uid("ln_diff")
    gb.add_node("Sub", [inp, mean], [diff])
    sq = gb.uid("ln_sq")
    gb.add_node("Pow", [diff, two], [sq])
    var = gb.uid("ln_var")
    gb.add_node("ReduceMean", [sq, axes_last], [var], keepdims=1)
    var_eps = gb.uid("ln_veps")
    gb.add_node("Add", [var, eps], [var_eps])
    std = gb.uid("ln_std")
    gb.add_node("Sqrt", [var_eps], [std])
    norm = gb.uid("ln_norm")
    gb.add_node("Div", [diff, std], [norm])
    gamma = gb.add_const_array(gb.uid("ln_g"), np.ones((dim,), dtype=np.float32))
    beta = gb.add_const_array(gb.uid("ln_b"), np.zeros((dim,), dtype=np.float32))
    scaled = gb.uid("ln_sc")
    gb.add_node("Mul", [norm, gamma], [scaled])
    out = gb.uid("ln_out")
    gb.add_node("Add", [scaled, beta], [out])
    return out


def _build_resnet_fpn_det(scale: int, seed: int) -> onnx.ModelProto:
    """4-stage ResNet backbone + FPN top-down neck + 3 parallel cls/reg detection heads (6 outputs)."""
    gb = _GraphBuilder("host_resnet_fpn_det", seed)
    gb.inputs.append(helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32]))

    # Stem: 3 -> 16, 32x32
    w_stem = gb.add_float_init("w_stem", (16, 3, 3, 3), scale=0.05)
    c_stem = gb.uid("stem_conv")
    gb.add_node("Conv", ["images", w_stem], [c_stem], strides=[1, 1], pads=[1, 1, 1, 1])
    bn_stem = _add_bn(gb, c_stem, 16)
    cur = gb.uid("stem_relu")
    gb.add_node("Relu", [bn_stem], [cur])

    # 4 ResNet stages: channels (16, 32, 48, 64), spatial (32, 16, 8, 4)
    stage_cfgs = [
        (16, 1, scale + 2),
        (32, 2, scale + 2),
        (48, 2, scale + 3),
        (64, 2, scale + 2),
    ]
    cur_c = 16
    stage_feats: list[tuple[str, int]] = []

    for out_c, first_stride, num_blocks in stage_cfgs:
        for blk_idx in range(num_blocks):
            stride = first_stride if blk_idx == 0 else 1
            mid_c = max(16, out_c // 2)
            # Bottleneck: 1x1 -> BN -> Relu -> 3x3(stride) -> BN -> Relu -> 1x1 -> BN
            w1 = gb.add_float_init(gb.uid("w1"), (mid_c, cur_c, 1, 1), scale=0.04)
            c1 = gb.uid("c1")
            gb.add_node("Conv", [cur, w1], [c1])
            b1 = _add_bn(gb, c1, mid_c)
            r1 = gb.uid("r1")
            gb.add_node("Relu", [b1], [r1])

            w2 = gb.add_float_init(gb.uid("w2"), (mid_c, mid_c, 3, 3), scale=0.04)
            c2 = gb.uid("c2")
            gb.add_node("Conv", [r1, w2], [c2], strides=[stride, stride], pads=[1, 1, 1, 1])
            b2 = _add_bn(gb, c2, mid_c)
            r2 = gb.uid("r2")
            gb.add_node("Relu", [b2], [r2])

            w3 = gb.add_float_init(gb.uid("w3"), (out_c, mid_c, 1, 1), scale=0.04)
            c3 = gb.uid("c3")
            gb.add_node("Conv", [r2, w3], [c3])
            b3 = _add_bn(gb, c3, out_c)

            if stride != 1 or cur_c != out_c:
                ws = gb.add_float_init(gb.uid("ws"), (out_c, cur_c, 1, 1), scale=0.04)
                cs = gb.uid("cs")
                gb.add_node("Conv", [cur, ws], [cs], strides=[stride, stride])
                skip = _add_bn(gb, cs, out_c)
            else:
                skip = cur

            added = gb.uid("res_add")
            gb.add_node("Add", [b3, skip], [added])
            out = gb.uid("res_relu")
            gb.add_node("Relu", [added], [out])
            cur = out
            cur_c = out_c
        stage_feats.append((cur, out_c))

    # FPN neck on stages 1 (16x16), 2 (8x8), 3 (4x4) -> C=32
    fpn_c = 32
    upsample_scales = gb.add_const_array(
        "fpn_up_scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
    )
    c3_feat, c3_ch = stage_feats[1]
    c4_feat, c4_ch = stage_feats[2]
    c5_feat, c5_ch = stage_feats[3]

    def _lat(src: str, in_ch: int) -> str:
        wl = gb.add_float_init(gb.uid("w_lat"), (fpn_c, in_ch, 1, 1), scale=0.04)
        out = gb.uid("lat")
        gb.add_node("Conv", [src, wl], [out])
        return out

    p5_lat = _lat(c5_feat, c5_ch)  # 4x4
    p4_lat = _lat(c4_feat, c4_ch)  # 8x8
    p3_lat = _lat(c3_feat, c3_ch)  # 16x16

    p5_up = gb.uid("p5_up")
    gb.add_node("Resize", [p5_lat, "", upsample_scales], [p5_up], mode="nearest")
    p4_merge = gb.uid("p4_merge")
    gb.add_node("Add", [p4_lat, p5_up], [p4_merge])

    p4_up = gb.uid("p4_up")
    gb.add_node("Resize", [p4_merge, "", upsample_scales], [p4_up], mode="nearest")
    p3_merge = gb.uid("p3_merge")
    gb.add_node("Add", [p3_lat, p4_up], [p3_merge])

    fpn_levels = [("p3", p3_merge, 16), ("p4", p4_merge, 8), ("p5", p5_lat, 4)]
    for lvl_name, feat, hw in fpn_levels:
        # Smooth conv
        w_sm = gb.add_float_init(gb.uid("w_sm"), (fpn_c, fpn_c, 3, 3), scale=0.04)
        sm = gb.uid(f"{lvl_name}_sm")
        gb.add_node("Conv", [feat, w_sm], [sm], pads=[1, 1, 1, 1])
        sm_r = gb.uid(f"{lvl_name}_sm_r")
        gb.add_node("Relu", [sm], [sm_r])

        # Cls head (2 conv+relu + final conv -> 8 classes)
        h_cls = sm_r
        for _ in range(2):
            wc = gb.add_float_init(gb.uid("w_cls"), (fpn_c, fpn_c, 3, 3), scale=0.04)
            t = gb.uid("cls_c")
            gb.add_node("Conv", [h_cls, wc], [t], pads=[1, 1, 1, 1])
            tr = gb.uid("cls_r")
            gb.add_node("Relu", [t], [tr])
            h_cls = tr
        w_cls_out = gb.add_float_init(gb.uid("w_cls_o"), (8, fpn_c, 1, 1), scale=0.04)
        cls_out_name = f"cls_{lvl_name}"
        gb.add_node("Conv", [h_cls, w_cls_out], [cls_out_name])
        gb.outputs.append(
            helper.make_tensor_value_info(cls_out_name, TensorProto.FLOAT, [1, 8, hw, hw])
        )

        # Reg head (2 conv+relu + final conv -> 4 box coords)
        h_reg = sm_r
        for _ in range(2):
            wr = gb.add_float_init(gb.uid("w_reg"), (fpn_c, fpn_c, 3, 3), scale=0.04)
            t = gb.uid("reg_c")
            gb.add_node("Conv", [h_reg, wr], [t], pads=[1, 1, 1, 1])
            tr = gb.uid("reg_r")
            gb.add_node("Relu", [t], [tr])
            h_reg = tr
        w_reg_out = gb.add_float_init(gb.uid("w_reg_o"), (4, fpn_c, 1, 1), scale=0.04)
        reg_out_name = f"reg_{lvl_name}"
        gb.add_node("Conv", [h_reg, w_reg_out], [reg_out_name])
        gb.outputs.append(
            helper.make_tensor_value_info(reg_out_name, TensorProto.FLOAT, [1, 4, hw, hw])
        )

    return gb.build_model(infer_shapes=True)


def _build_vit_dynamic_mask(scale: int, seed: int) -> onnx.ModelProto:
    """ViT encoder with dynamic Shape->Gather->Concat reshape chains and decomposed LayerNorm."""
    gb = _GraphBuilder("host_vit_dynamic_mask", seed)
    gb.inputs.append(
        helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 16, 16])
    )

    dim = 32
    num_heads = 4
    head_dim = 8
    seq_len = 16  # 4x4 patches (<=32 so Softmax never triggers D8)

    # Patch embedding: Conv(3->32, k=4, s=4) -> [1, 32, 4, 4] -> Reshape [1, 32, 16] -> Transpose [1, 16, 32]
    w_patch = gb.add_float_init("w_patch", (dim, 3, 4, 4), scale=0.05)
    p_conv = gb.uid("patch_conv")
    gb.add_node("Conv", ["pixel_values", w_patch], [p_conv], strides=[4, 4])
    shp_flat = gb.add_const_array("patch_flat_shp", np.array([1, dim, seq_len], dtype=np.int64))
    p_flat = gb.uid("patch_flat")
    gb.add_node("Reshape", [p_conv, shp_flat], [p_flat])
    p_seq = gb.uid("patch_seq")
    gb.add_node("Transpose", [p_flat], [p_seq], perm=[0, 2, 1])

    pos_emb = gb.add_float_init("pos_emb", (1, seq_len, dim), scale=0.02)
    cur = gb.uid("vit_in")
    gb.add_node("Add", [p_seq, pos_emb], [cur])

    # Dynamic [B, S] extraction chain used across attention layers
    idx0 = gb.add_const_array("idx0", np.array(0, dtype=np.int64))
    idx1 = gb.add_const_array("idx1", np.array(1, dtype=np.int64))
    axes0 = gb.add_const_array("axes0", np.array([0], dtype=np.int64))
    axes_last = gb.add_const_array("axes_last", np.array([-1], dtype=np.int64))
    ln_eps = gb.add_const_array("ln_eps", np.array(1e-5, dtype=np.float32))
    pow_two = gb.add_const_array("pow_two", np.array(2.0, dtype=np.float32))
    c_heads = gb.add_const_array("c_heads", np.array([num_heads], dtype=np.int64))
    c_hdim = gb.add_const_array("c_hdim", np.array([head_dim], dtype=np.int64))
    c_dim = gb.add_const_array("c_dim", np.array([dim], dtype=np.int64))
    attn_scale = gb.add_const_array(
        "attn_scale", np.array(1.0 / np.sqrt(head_dim), dtype=np.float32)
    )
    attn_mask = gb.add_const_array(
        "attn_mask", np.zeros((1, 1, seq_len, seq_len), dtype=np.float32)
    )

    num_layers = max(3, 3 * scale + 1)
    for _ in range(num_layers):
        # Dynamic shape recomputation per layer (realistic PyTorch/FX export)
        shp = gb.uid("dyn_shp")
        gb.add_node("Shape", [cur], [shp])
        b_dim = gb.uid("b_dim")
        s_dim = gb.uid("s_dim")
        gb.add_node("Gather", [shp, idx0], [b_dim], axis=0)
        gb.add_node("Gather", [shp, idx1], [s_dim], axis=0)
        ub = gb.uid("ub")
        us = gb.uid("us")
        gb.add_node("Unsqueeze", [b_dim, axes0], [ub])
        gb.add_node("Unsqueeze", [s_dim, axes0], [us])
        mha_shp = gb.uid("mha_shp")
        gb.add_node("Concat", [ub, us, c_heads, c_hdim], [mha_shp], axis=0)
        out_shp = gb.uid("out_shp")
        gb.add_node("Concat", [ub, us, c_dim], [out_shp], axis=0)

        ln1 = _add_decomposed_layernorm(gb, cur, dim, axes_last, ln_eps, pow_two)

        # Q, K, V projections
        def _proj_heads(src: str, tag: str, shape_t: str) -> str:
            w = gb.add_float_init(gb.uid(f"w_{tag}"), (dim, dim), scale=0.05)
            b = gb.add_float_init(gb.uid(f"b_{tag}"), (dim,), scale=0.01)
            mm = gb.uid(f"{tag}_mm")
            gb.add_node("MatMul", [src, w], [mm])
            ad = gb.uid(f"{tag}_add")
            gb.add_node("Add", [mm, b], [ad])
            rs = gb.uid(f"{tag}_rs")
            gb.add_node("Reshape", [ad, shape_t], [rs])
            tr = gb.uid(f"{tag}_tr")
            gb.add_node("Transpose", [rs], [tr], perm=[0, 2, 1, 3])
            return tr

        q = _proj_heads(ln1, "q", mha_shp)
        k = _proj_heads(ln1, "k", mha_shp)
        v = _proj_heads(ln1, "v", mha_shp)

        kt = gb.uid("kt")
        gb.add_node("Transpose", [k], [kt], perm=[0, 1, 3, 2])
        scores = gb.uid("scores")
        gb.add_node("MatMul", [q, kt], [scores])
        sc_scaled = gb.uid("sc_scaled")
        gb.add_node("Mul", [scores, attn_scale], [sc_scaled])
        sc_masked = gb.uid("sc_masked")
        gb.add_node("Add", [sc_scaled, attn_mask], [sc_masked])
        probs = gb.uid("probs")
        gb.add_node("Softmax", [sc_masked], [probs], axis=-1)
        ctx = gb.uid("ctx")
        gb.add_node("MatMul", [probs, v], [ctx])
        ctx_t = gb.uid("ctx_t")
        gb.add_node("Transpose", [ctx], [ctx_t], perm=[0, 2, 1, 3])
        ctx_flat = gb.uid("ctx_flat")
        gb.add_node("Reshape", [ctx_t, out_shp], [ctx_flat])

        wo = gb.add_float_init(gb.uid("wo"), (dim, dim), scale=0.05)
        bo = gb.add_float_init(gb.uid("bo"), (dim,), scale=0.01)
        o_mm = gb.uid("o_mm")
        gb.add_node("MatMul", [ctx_flat, wo], [o_mm])
        o_add = gb.uid("o_add")
        gb.add_node("Add", [o_mm, bo], [o_add])
        res1 = gb.uid("res1")
        gb.add_node("Add", [cur, o_add], [res1])

        # FFN block
        ln2 = _add_decomposed_layernorm(gb, res1, dim, axes_last, ln_eps, pow_two)
        wf1 = gb.add_float_init(gb.uid("wf1"), (dim, dim * 2), scale=0.05)
        bf1 = gb.add_float_init(gb.uid("bf1"), (dim * 2,), scale=0.01)
        f1 = gb.uid("f1")
        gb.add_node("MatMul", [ln2, wf1], [f1])
        f1a = gb.uid("f1a")
        gb.add_node("Add", [f1, bf1], [f1a])
        f1r = gb.uid("f1r")
        gb.add_node("Relu", [f1a], [f1r])
        wf2 = gb.add_float_init(gb.uid("wf2"), (dim * 2, dim), scale=0.05)
        bf2 = gb.add_float_init(gb.uid("bf2"), (dim,), scale=0.01)
        f2 = gb.uid("f2")
        gb.add_node("MatMul", [f1r, wf2], [f2])
        f2a = gb.uid("f2a")
        gb.add_node("Add", [f2, bf2], [f2a])
        cur = gb.uid("res2")
        gb.add_node("Add", [res1, f2a], [cur])

    gb.add_node("Identity", [cur], ["hidden_states"])
    gb.outputs.append(
        helper.make_tensor_value_info("hidden_states", TensorProto.FLOAT, [1, seq_len, dim])
    )
    return gb.build_model(infer_shapes=True)


def _build_llm_rope_gqa(scale: int, seed: int) -> onnx.ModelProto:
    """Decoder with KV-cache multi-IO, RoPE rotary embeddings, GQA Expand/Reshape, and SwiGLU."""
    gb = _GraphBuilder("host_llm_rope_gqa", seed)
    dim = 32
    q_heads = 4
    kv_heads = 2
    head_dim = 8
    cur_len = 8
    past_len = 4
    total_len = past_len + cur_len  # 12 <= 32

    gb.inputs.append(
        helper.make_tensor_value_info("hidden_in", TensorProto.FLOAT, [1, cur_len, dim])
    )

    axes_last = gb.add_const_array("axes_last", np.array([-1], dtype=np.int64))
    eps = gb.add_const_array("rms_eps", np.array(1e-5, dtype=np.float32))
    two = gb.add_const_array("pow_two", np.array(2.0, dtype=np.float32))
    q_shp = gb.add_const_array("q_shp", np.array([1, cur_len, q_heads, head_dim], dtype=np.int64))
    kv_shp = gb.add_const_array(
        "kv_shp", np.array([1, cur_len, kv_heads, head_dim], dtype=np.int64)
    )
    gqa_unsq_axes = gb.add_const_array("gqa_unsq_axes", np.array([2], dtype=np.int64))
    gqa_exp_shp = gb.add_const_array(
        "gqa_exp_shp",
        np.array([1, kv_heads, q_heads // kv_heads, total_len, head_dim], dtype=np.int64),
    )
    gqa_flat_shp = gb.add_const_array(
        "gqa_flat_shp", np.array([1, q_heads, total_len, head_dim], dtype=np.int64)
    )
    out_shp = gb.add_const_array("out_shp", np.array([1, cur_len, dim], dtype=np.int64))
    attn_scale = gb.add_const_array(
        "attn_scale", np.array(1.0 / np.sqrt(head_dim), dtype=np.float32)
    )

    # RoPE sin/cos tables and slice bounds for half head_dim
    angles = np.linspace(0.0, 1.0, cur_len * (head_dim // 2), dtype=np.float32).reshape(
        1, 1, cur_len, head_dim // 2
    )
    cos_half = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1).astype(np.float32)
    sin_half = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1).astype(np.float32)
    rope_cos = gb.add_const_array("rope_cos", cos_half)
    rope_sin = gb.add_const_array("rope_sin", sin_half)
    sl_s0 = gb.add_const_array("sl_s0", np.array([0], dtype=np.int64))
    sl_e0 = gb.add_const_array("sl_e0", np.array([head_dim // 2], dtype=np.int64))
    sl_s1 = gb.add_const_array("sl_s1", np.array([head_dim // 2], dtype=np.int64))
    sl_e1 = gb.add_const_array("sl_e1", np.array([head_dim], dtype=np.int64))
    sl_ax = gb.add_const_array("sl_ax", np.array([3], dtype=np.int64))

    def _apply_rope(x_t: str) -> str:
        x1 = gb.uid("rope_x1")
        x2 = gb.uid("rope_x2")
        gb.add_node("Slice", [x_t, sl_s0, sl_e0, sl_ax], [x1])
        gb.add_node("Slice", [x_t, sl_s1, sl_e1, sl_ax], [x2])
        nx2 = gb.uid("rope_nx2")
        gb.add_node("Neg", [x2], [nx2])
        rot = gb.uid("rope_rot")
        gb.add_node("Concat", [nx2, x1], [rot], axis=-1)
        m1 = gb.uid("rope_m1")
        m2 = gb.uid("rope_m2")
        gb.add_node("Mul", [x_t, rope_cos], [m1])
        gb.add_node("Mul", [rot, rope_sin], [m2])
        out = gb.uid("rope_out")
        gb.add_node("Add", [m1, m2], [out])
        return out

    def _add_rmsnorm(src: str) -> str:
        sq = gb.uid("rms_sq")
        gb.add_node("Pow", [src, two], [sq])
        mn = gb.uid("rms_mn")
        gb.add_node("ReduceMean", [sq, axes_last], [mn], keepdims=1)
        ve = gb.uid("rms_ve")
        gb.add_node("Add", [mn, eps], [ve])
        sd = gb.uid("rms_sd")
        gb.add_node("Sqrt", [ve], [sd])
        dv = gb.uid("rms_dv")
        gb.add_node("Div", [src, sd], [dv])
        w = gb.add_const_array(gb.uid("rms_w"), np.ones((dim,), dtype=np.float32))
        out = gb.uid("rms_out")
        gb.add_node("Mul", [dv, w], [out])
        return out

    num_layers = max(2, 2 * scale + 1)
    cur = "hidden_in"

    for layer_idx in range(num_layers):
        pk = f"past_k_{layer_idx}"
        pv = f"past_v_{layer_idx}"
        gb.inputs.append(
            helper.make_tensor_value_info(pk, TensorProto.FLOAT, [1, kv_heads, past_len, head_dim])
        )
        gb.inputs.append(
            helper.make_tensor_value_info(pv, TensorProto.FLOAT, [1, kv_heads, past_len, head_dim])
        )

        norm1 = _add_rmsnorm(cur)

        wq = gb.add_float_init(gb.uid("wq"), (dim, q_heads * head_dim), scale=0.05)
        wk = gb.add_float_init(gb.uid("wk"), (dim, kv_heads * head_dim), scale=0.05)
        wv = gb.add_float_init(gb.uid("wv"), (dim, kv_heads * head_dim), scale=0.05)

        q_m = gb.uid("q_m")
        k_m = gb.uid("k_m")
        v_m = gb.uid("v_m")
        gb.add_node("MatMul", [norm1, wq], [q_m])
        gb.add_node("MatMul", [norm1, wk], [k_m])
        gb.add_node("MatMul", [norm1, wv], [v_m])

        q_r = gb.uid("q_r")
        k_r = gb.uid("k_r")
        v_r = gb.uid("v_r")
        gb.add_node("Reshape", [q_m, q_shp], [q_r])
        gb.add_node("Reshape", [k_m, kv_shp], [k_r])
        gb.add_node("Reshape", [v_m, kv_shp], [v_r])

        q_t = gb.uid("q_t")
        k_t = gb.uid("k_t")
        v_t = gb.uid("v_t")
        gb.add_node("Transpose", [q_r], [q_t], perm=[0, 2, 1, 3])
        gb.add_node("Transpose", [k_r], [k_t], perm=[0, 2, 1, 3])
        gb.add_node("Transpose", [v_r], [v_t], perm=[0, 2, 1, 3])

        q_rope = _apply_rope(q_t)
        k_rope = _apply_rope(k_t)

        pres_k = f"present_k_{layer_idx}"
        pres_v = f"present_v_{layer_idx}"
        gb.add_node("Concat", [pk, k_rope], [pres_k], axis=2)
        gb.add_node("Concat", [pv, v_t], [pres_v], axis=2)
        gb.outputs.append(
            helper.make_tensor_value_info(
                pres_k, TensorProto.FLOAT, [1, kv_heads, total_len, head_dim]
            )
        )
        gb.outputs.append(
            helper.make_tensor_value_info(
                pres_v, TensorProto.FLOAT, [1, kv_heads, total_len, head_dim]
            )
        )

        # GQA KV repeat: [1, 2, 12, 8] -> Unsqueeze -> Expand -> Reshape [1, 4, 12, 8]
        def _repeat_kv(src: str, tag: str) -> str:
            u = gb.uid(f"{tag}_u")
            e = gb.uid(f"{tag}_e")
            r = gb.uid(f"{tag}_r")
            gb.add_node("Unsqueeze", [src, gqa_unsq_axes], [u])
            gb.add_node("Expand", [u, gqa_exp_shp], [e])
            gb.add_node("Reshape", [e, gqa_flat_shp], [r])
            return r

        k_rep = _repeat_kv(pres_k, "krep")
        v_rep = _repeat_kv(pres_v, "vrep")

        kt = gb.uid("kt")
        gb.add_node("Transpose", [k_rep], [kt], perm=[0, 1, 3, 2])
        sc = gb.uid("sc")
        gb.add_node("MatMul", [q_rope, kt], [sc])
        sc_s = gb.uid("sc_s")
        gb.add_node("Mul", [sc, attn_scale], [sc_s])
        pr = gb.uid("pr")
        gb.add_node("Softmax", [sc_s], [pr], axis=-1)
        ctx = gb.uid("ctx")
        gb.add_node("MatMul", [pr, v_rep], [ctx])
        ctx_t = gb.uid("ctx_t")
        gb.add_node("Transpose", [ctx], [ctx_t], perm=[0, 2, 1, 3])
        ctx_r = gb.uid("ctx_r")
        gb.add_node("Reshape", [ctx_t, out_shp], [ctx_r])

        wo = gb.add_float_init(gb.uid("wo"), (dim, dim), scale=0.05)
        ao = gb.uid("ao")
        gb.add_node("MatMul", [ctx_r, wo], [ao])
        res1 = gb.uid("res1")
        gb.add_node("Add", [cur, ao], [res1])

        # SwiGLU MLP
        norm2 = _add_rmsnorm(res1)
        wg = gb.add_float_init(gb.uid("wg"), (dim, dim * 2), scale=0.05)
        wu = gb.add_float_init(gb.uid("wu"), (dim, dim * 2), scale=0.05)
        wd = gb.add_float_init(gb.uid("wd"), (dim * 2, dim), scale=0.05)
        gm = gb.uid("gm")
        um = gb.uid("um")
        gb.add_node("MatMul", [norm2, wg], [gm])
        gb.add_node("MatMul", [norm2, wu], [um])
        gs = gb.uid("gs")
        gb.add_node("Sigmoid", [gm], [gs])
        silu = gb.uid("silu")
        gb.add_node("Mul", [gm, gs], [silu])
        gated = gb.uid("gated")
        gb.add_node("Mul", [silu, um], [gated])
        dm = gb.uid("dm")
        gb.add_node("MatMul", [gated, wd], [dm])
        cur = gb.uid("res2")
        gb.add_node("Add", [res1, dm], [cur])

    w_lm = gb.add_float_init("w_lm_head", (dim, dim), scale=0.05)
    gb.add_node("MatMul", [cur, w_lm], ["logits"])
    gb.outputs.append(helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, cur_len, dim]))
    return gb.build_model(infer_shapes=True)


def _build_convnext_qdq(scale: int, seed: int) -> onnx.ModelProto:
    """Dense QDQ ConvNeXt network sharing scale/zp initializers (zp=0 so clean from D6)."""
    gb = _GraphBuilder("host_convnext_qdq", seed)
    gb.inputs.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 16, 16]))

    shared_scale = gb.add_const_array("shared_q_scale", np.array(0.05, dtype=np.float32))
    shared_zp = gb.add_const_array("shared_q_zp", np.array(0, dtype=np.uint8))
    axes_c = gb.add_const_array("axes_c", np.array([1], dtype=np.int64))
    eps = gb.add_const_array("cn_eps", np.array(1e-5, dtype=np.float32))
    two = gb.add_const_array("cn_two", np.array(2.0, dtype=np.float32))

    def _qdq(src: str) -> str:
        q = gb.uid("q")
        dq = gb.uid("dq")
        gb.add_node("QuantizeLinear", [src, shared_scale, shared_zp], [q])
        gb.add_node("DequantizeLinear", [q, shared_scale, shared_zp], [dq])
        return dq

    # Stem 16 -> 32
    cur = _qdq("x")
    w_stem = gb.add_float_init("w_stem", (32, 16, 3, 3), scale=0.04)
    c_stem = gb.uid("c_stem")
    gb.add_node("Conv", [cur, w_stem], [c_stem], pads=[1, 1, 1, 1])
    cur = c_stem

    num_blocks = max(6, 5 * scale + 4)
    for _ in range(num_blocks):
        q1 = _qdq(cur)
        # Depthwise Conv 3x3 (group=32, stride=1, H=W=16 even -> clean from D1)
        wdw = gb.add_float_init(gb.uid("wdw"), (32, 1, 3, 3), scale=0.04)
        dw = gb.uid("dw")
        gb.add_node("Conv", [q1, wdw], [dw], strides=[1, 1], pads=[1, 1, 1, 1], group=32)

        q2 = _qdq(dw)
        # Channel-wise norm ops
        mn = gb.uid("mn")
        gb.add_node("ReduceMean", [q2, axes_c], [mn], keepdims=1)
        df = gb.uid("df")
        gb.add_node("Sub", [q2, mn], [df])
        sq = gb.uid("sq")
        gb.add_node("Pow", [df, two], [sq])
        vr = gb.uid("vr")
        gb.add_node("ReduceMean", [sq, axes_c], [vr], keepdims=1)
        ve = gb.uid("ve")
        gb.add_node("Add", [vr, eps], [ve])
        sd = gb.uid("sd")
        gb.add_node("Sqrt", [ve], [sd])
        nm = gb.uid("nm")
        gb.add_node("Div", [df, sd], [nm])

        q3 = _qdq(nm)
        wp1 = gb.add_float_init(gb.uid("wp1"), (64, 32, 1, 1), scale=0.04)
        pw1 = gb.uid("pw1")
        gb.add_node("Conv", [q3, wp1], [pw1])
        act = gb.uid("act")
        gb.add_node("Relu", [pw1], [act])

        q4 = _qdq(act)
        wp2 = gb.add_float_init(gb.uid("wp2"), (32, 64, 1, 1), scale=0.04)
        pw2 = gb.uid("pw2")
        gb.add_node("Conv", [q4, wp2], [pw2])

        nxt = gb.uid("res")
        gb.add_node("Add", [cur, pw2], [nxt])
        cur = nxt

    qf = _qdq(cur)
    gap = gb.uid("gap")
    gb.add_node("GlobalAveragePool", [qf], [gap])
    flt = gb.uid("flt")
    gb.add_node("Flatten", [gap], [flt], axis=1)
    w_cls = gb.add_float_init("w_cls", (32, 16), scale=0.05)
    gb.add_node("MatMul", [flt, w_cls], ["logits"])
    gb.outputs.append(helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 16]))
    return gb.build_model(infer_shapes=True)


def _build_conformer_controlflow(scale: int, seed: int) -> onnx.ModelProto:
    """Conformer encoder with 4-way Split routing and If subgraphs capturing outer activations."""
    gb = _GraphBuilder("host_conformer_controlflow", seed)
    seq_len = 16
    dim = 32
    gb.inputs.append(
        helper.make_tensor_value_info("audio_feats", TensorProto.FLOAT, [1, seq_len, dim])
    )

    split_4x8 = gb.add_const_array("split_4x8", np.array([8, 8, 8, 8], dtype=np.int64))
    axes_all = gb.add_const_array("axes_all", np.array([0, 1, 2], dtype=np.int64))
    axes_last = gb.add_const_array("axes_last", np.array([-1], dtype=np.int64))
    eps = gb.add_const_array("cf_eps", np.array(1e-5, dtype=np.float32))
    two = gb.add_const_array("cf_two", np.array(2.0, dtype=np.float32))
    half = gb.add_const_array("half_f", np.array(0.5, dtype=np.float32))
    if_scale = gb.add_const_array("if_scale_f", np.array(0.05, dtype=np.float32))
    cond_thresh = gb.add_const_array("cond_thresh", np.array(-1e6, dtype=np.float32))

    num_blocks = max(4, 3 * scale + 2)
    cur = "audio_feats"
    captures: list[str] = []

    for blk_idx in range(num_blocks):
        # FFN half-step
        ln1 = _add_decomposed_layernorm(gb, cur, dim, axes_last, eps, two)
        w1 = gb.add_float_init(gb.uid("w1"), (dim, dim * 2), scale=0.04)
        m1 = gb.uid("m1")
        gb.add_node("MatMul", [ln1, w1], [m1])
        s1 = gb.uid("s1")
        gb.add_node("Sigmoid", [m1], [s1])
        sw = gb.uid("sw")
        gb.add_node("Mul", [m1, s1], [sw])
        w2 = gb.add_float_init(gb.uid("w2"), (dim * 2, dim), scale=0.04)
        m2 = gb.uid("m2")
        gb.add_node("MatMul", [sw, w2], [m2])
        sc = gb.uid("sc")
        gb.add_node("Mul", [m2, half], [sc])
        h1 = gb.uid("h1")
        gb.add_node("Add", [cur, sc], [h1])

        # 4-way Split routing (all slots len=8, even -> clean from D5)
        sp0, sp1, sp2, sp3 = gb.uid("sp0"), gb.uid("sp1"), gb.uid("sp2"), gb.uid("sp3")
        gb.add_node("Split", [h1, split_4x8], [sp0, sp1, sp2, sp3], axis=2)

        b0 = gb.uid("b0")
        gb.add_node("Relu", [sp0], [b0])
        b1_s = gb.uid("b1_s")
        gb.add_node("Sigmoid", [sp1], [b1_s])
        b1 = gb.uid("b1")
        gb.add_node("Mul", [sp1, b1_s], [b1])
        w_s2 = gb.add_float_init(gb.uid("ws2"), (8, 8), scale=0.05)
        b2 = gb.uid("b2")
        gb.add_node("MatMul", [sp2, w_s2], [b2])
        b3 = gb.uid("b3")
        gb.add_node("Tanh", [sp3], [b3])

        cat = gb.uid("cat")
        gb.add_node("Concat", [b0, b1, b2, b3], [cat], axis=2)
        h2 = gb.uid("h2")
        gb.add_node("Add", [h1, cat], [h2])
        captures.append(h2)

        # Every 2nd block, run an If subgraph implicitly capturing previous activations
        if blk_idx % 2 == 1:
            mn_s = gb.uid("mn_s")
            gb.add_node("ReduceMean", [h2, axes_all], [mn_s], keepdims=0)
            cond = gb.uid("cond")
            gb.add_node("Greater", [mn_s, cond_thresh], [cond])

            recent_caps = captures[-min(4, len(captures)) :]
            t_nodes: list[onnx.NodeProto] = []
            acc_t = h2
            for ci, cap in enumerate(recent_caps):
                nxt_t = gb.uid(f"cf_t_{ci}")
                t_nodes.append(helper.make_node("Add", [acc_t, cap], [nxt_t], name=gb.uid("cf_ta")))
                acc_t = nxt_t
            t_act = gb.uid("cf_t_act")
            t_nodes.append(helper.make_node("Relu", [acc_t], [t_act], name=gb.uid("cf_tr")))

            e_nodes: list[onnx.NodeProto] = []
            acc_e = h2
            for ci, cap in enumerate(recent_caps):
                nxt_e = gb.uid(f"cf_e_{ci}")
                e_nodes.append(helper.make_node("Add", [acc_e, cap], [nxt_e], name=gb.uid("cf_ea")))
                acc_e = nxt_e
            e_act = gb.uid("cf_e_act")
            e_nodes.append(helper.make_node("Sigmoid", [acc_e], [e_act], name=gb.uid("cf_es")))

            then_g = helper.make_graph(
                t_nodes,
                gb.uid("cf_then"),
                [],
                [helper.make_tensor_value_info(t_act, TensorProto.FLOAT, [1, seq_len, dim])],
            )
            else_g = helper.make_graph(
                e_nodes,
                gb.uid("cf_else"),
                [],
                [helper.make_tensor_value_info(e_act, TensorProto.FLOAT, [1, seq_len, dim])],
            )
            if_out = gb.uid("cf_if_out")
            gb.add_node("If", [cond], [if_out], then_branch=then_g, else_branch=else_g)
            if_scaled = gb.uid("cf_if_sc")
            gb.add_node("Mul", [if_out, if_scale], [if_scaled])
            cur = gb.uid("cf_merge")
            gb.add_node("Add", [h2, if_scaled], [cur])
        else:
            cur = h2

    gb.add_node("Identity", [cur], ["encoder_out"])
    gb.outputs.append(
        helper.make_tensor_value_info("encoder_out", TensorProto.FLOAT, [1, seq_len, dim])
    )
    return gb.build_model(infer_shapes=True)


def build_industrial_host(host_id: str, scale: int = 2, seed: int = 0) -> onnx.ModelProto:
    """Build a realistic 200-600 node industrial exported ONNX host model."""
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    builders = {
        "Host_ResNetFPN_Det": _build_resnet_fpn_det,
        "Host_ViT_DynamicMask": _build_vit_dynamic_mask,
        "Host_LLM_RoPE_GQA": _build_llm_rope_gqa,
        "Host_ConvNeXt_QDQ": _build_convnext_qdq,
        "Host_Conformer_ControlFlow": _build_conformer_controlflow,
    }
    if host_id not in builders:
        raise ValueError(f"Unknown host_id {host_id!r}. Expected one of {HOST_ARCH_IDS}")
    return builders[host_id](scale, seed)
