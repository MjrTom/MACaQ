# Portions adapted from Diffusers Wan attention, licensed under Apache-2.0.
# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
"""FP32 modulation and residual fusion retaining the reference layer norms."""

import types
import torch
import triton
from diffusers.models.transformers.transformer_wan import (
    WanAttnProcessor,
    WanTransformerBlock,
)
import triton.language as tl
import triton.language.extra.libdevice as lib


@triton.jit
def modulate(
    X,
    E,
    W,
    Y,
    N: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    EB: tl.constexpr,
    ET: tl.constexpr,
    EK: tl.constexpr,
    EC: tl.constexpr,
    KIND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    row = i // C
    col = i % C
    b = row // T
    t = row % T
    e = b * EB + t * ET + col * EC
    shift = tl.load(E + e + KIND * EK, valid, 0).to(tl.float32) + tl.load(
        W + KIND * C + col, valid, 0
    ).to(tl.float32)
    scale = tl.load(E + e + (KIND + 1) * EK, valid, 0).to(tl.float32) + tl.load(
        W + (KIND + 1) * C + col, valid, 0
    ).to(tl.float32)
    value = tl.load(X + i, valid, 0).to(tl.float32)
    out = lib.add_rn(lib.mul_rn(value, lib.add_rn(1.0, scale)), shift)
    tl.store(Y + i, out.to(tl.bfloat16), valid)


@triton.jit
def residual(
    X,
    V,
    E,
    W,
    Y,
    N: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    EB: tl.constexpr,
    ET: tl.constexpr,
    EK: tl.constexpr,
    EC: tl.constexpr,
    KIND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    row = i // C
    col = i % C
    b = row // T
    t = row % T
    gate = tl.load(E + b * EB + t * ET + KIND * EK + col * EC, valid, 0).to(
        tl.float32
    ) + tl.load(W + KIND * C + col, valid, 0).to(tl.float32)
    x = tl.load(X + i, valid, 0).to(tl.float32)
    v = tl.load(V + i, valid, 0).to(tl.float32)
    tl.store(Y + i, lib.add_rn(x, lib.mul_rn(v, gate)).to(tl.bfloat16), valid)


def strides(emb):
    if emb.ndim == 4:
        return emb.stride()
    if emb.ndim == 3:
        b, k, c = emb.stride()
        return b, 0, k, c
    raise ValueError("Unsupported modulation layout")


def apply_mod(norm, emb, table, kind):
    if not norm.is_contiguous():
        norm = norm.contiguous()
    y = torch.empty(norm.shape, device=norm.device, dtype=torch.bfloat16)
    c = norm.shape[-1]
    t = norm.shape[-2]
    modulate[(triton.cdiv(norm.numel(), 1024),)](
        norm,
        emb,
        table,
        y,
        norm.numel(),
        c,
        t,
        *strides(emb),
        kind,
        1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y


def apply_res(x, v, emb, table, kind):
    if not x.is_contiguous():
        x = x.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()
    y = torch.empty_like(x)
    c = x.shape[-1]
    t = x.shape[-2]
    residual[(triton.cdiv(x.numel(), 1024),)](
        x,
        v,
        emb,
        table,
        y,
        x.numel(),
        c,
        t,
        *strides(emb),
        kind,
        1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y


def _block_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
    if (
        hidden_states.dtype != torch.bfloat16
        or hidden_states.device.type != "cuda"
        or temb.dtype != torch.bfloat16
        or temb.ndim not in (3, 4)
        or temb.shape[0] != hidden_states.shape[0]
        or temb.shape[-2:] != (6, hidden_states.shape[-1])
        or (temb.ndim == 4 and temb.shape[1] != hidden_states.shape[1])
        or not self.scale_shift_table.is_contiguous()
    ):
        return self._macaq_original_forward(
            hidden_states, encoder_hidden_states, temb, rotary_emb
        )
    norm = apply_mod(self.norm1(hidden_states.float()), temb, self.scale_shift_table, 0)
    value = self.attn1(norm, None, None, rotary_emb)
    hidden_states = apply_res(hidden_states, value, temb, self.scale_shift_table, 2)
    norm = self.norm2(hidden_states.float()).type_as(hidden_states)
    hidden_states = hidden_states + self.attn2(norm, encoder_hidden_states, None, None)
    norm = apply_mod(self.norm3(hidden_states.float()), temb, self.scale_shift_table, 3)
    return apply_res(hidden_states, self.ffn(norm), temb, self.scale_shift_table, 5)


@triton.jit
def rotate_qk(
    Q,
    K,
    COS,
    SIN,
    YQ,
    YK,
    N: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    token = (i // (H * (D // 2))) % T
    pair = i % (D // 2)
    c = tl.load(COS + token * D + pair * 2, valid, 0).to(tl.float32)
    s = tl.load(SIN + token * D + pair * 2 + 1, valid, 0).to(tl.float32)
    q1 = tl.load(Q + 2 * i, valid, 0).to(tl.float32)
    q2 = tl.load(Q + 2 * i + 1, valid, 0).to(tl.float32)
    k1 = tl.load(K + 2 * i, valid, 0).to(tl.float32)
    k2 = tl.load(K + 2 * i + 1, valid, 0).to(tl.float32)
    qa = lib.add_rn(lib.mul_rn(q1, c), -lib.mul_rn(q2, s))
    qb = lib.add_rn(lib.mul_rn(q1, s), lib.mul_rn(q2, c))
    ka = lib.add_rn(lib.mul_rn(k1, c), -lib.mul_rn(k2, s))
    kb = lib.add_rn(lib.mul_rn(k1, s), lib.mul_rn(k2, c))
    tl.store(YQ + 2 * i, qa.to(tl.bfloat16), valid)
    tl.store(YQ + 2 * i + 1, qb.to(tl.bfloat16), valid)
    tl.store(YK + 2 * i, ka.to(tl.bfloat16), valid)
    tl.store(YK + 2 * i + 1, kb.to(tl.bfloat16), valid)


def rotary(query, key, freqs):
    if (
        query.shape != key.shape
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
    ):
        raise ValueError("Expected matching BF16 query and key layouts")
    if not query.is_contiguous():
        query = query.contiguous()
    if not key.is_contiguous():
        key = key.contiguous()
    cos, sin = freqs
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError("Expected FP32 rotary tables")
    cos = cos.contiguous()
    sin = sin.contiguous()
    b, t, h, d = query.shape
    yq = torch.empty_like(query)
    yk = torch.empty_like(key)
    n = query.numel() // 2
    rotate_qk[(triton.cdiv(n, 1024),)](
        query,
        key,
        cos,
        sin,
        yq,
        yk,
        n,
        t,
        h,
        d,
        1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return yq, yk


class RotaryProcessor(WanAttnProcessor):
    def __init__(self, original):
        self.original = original
        self._attention_backend = original._attention_backend
        self._parallel_config = original._parallel_config

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        rotary_emb=None,
    ):
        if (
            rotary_emb is None
            or encoder_hidden_states is not None
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device.type != "cuda"
            or any(f.dtype != torch.float32 for f in rotary_emb)
            or any(
                tuple(f.shape)
                != (1, hidden_states.shape[1], 1, attn.inner_dim // attn.heads)
                for f in rotary_emb
            )
        ):
            return self.original(
                attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb
            )
        from diffusers.models.transformers.transformer_wan import (
            _get_qkv_projections,
            dispatch_attention_fn,
        )

        query, key, value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )
        query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
        key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))
        query, key = rotary(query, key, rotary_emb)
        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        return attn.to_out[1](attn.to_out[0](hidden_states))


def configure_wan_kernels(model, enabled=True):
    """Enable exact modulation and rotary fusion on compatible Wan blocks."""
    for block in model.modules():
        if not isinstance(block, WanTransformerBlock):
            continue
        if not enabled:
            if hasattr(block, "_macaq_original_forward"):
                block.forward = block._macaq_original_forward
                del block._macaq_original_forward
            if isinstance(block.attn1.processor, RotaryProcessor):
                block.attn1.set_processor(block.attn1.processor.original)
            continue
        if not hasattr(block, "_macaq_original_forward"):
            block._macaq_original_forward = block.forward
            block.forward = types.MethodType(_block_forward, block)
        if type(block.attn1.processor) is WanAttnProcessor:
            block.attn1.set_processor(RotaryProcessor(block.attn1.processor))
    return model
