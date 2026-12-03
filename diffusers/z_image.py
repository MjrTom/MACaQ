# Portions adapted from Diffusers Z-Image blocks, licensed under Apache-2.0.
# Copyright 2025 Alibaba Z-Image Team and The HuggingFace Team. All rights reserved.
"""Z-Image paired guidance and exact fused normalization kernels."""

import inspect
import functools
import types
import weakref
import torch
import triton
from diffusers import ZImagePipeline
from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
import triton.language as tl


@triton.jit
def rms_scale(
    X,
    W,
    B,
    S,
    V,
    Y,
    C: tl.constexpr,
    T: tl.constexpr,
    EPS: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    HAS_S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < C
    x = tl.load(X + row * C + col, mask, 0).to(tl.float32)
    var = tl.load(V + row)
    v = x * tl.rsqrt(var + EPS)
    if HAS_W:
        w = tl.load(W + col, mask, 0).to(tl.float32)
        v = (v.to(tl.bfloat16).to(tl.float32) * w).to(tl.bfloat16).to(tl.float32)
        if HAS_B:
            bias = tl.load(B + col, mask, 0).to(tl.float32)
            v = (v + bias).to(tl.bfloat16).to(tl.float32)
    else:
        v = v.to(tl.bfloat16).to(tl.float32)
    if HAS_S:
        scale = tl.load(S + (row // T) * C + col, mask, 0).to(tl.float32)
        v = (v * scale).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row * C + col, v.to(tl.bfloat16), mask)


@triton.jit
def rms_residual(
    X,
    RES,
    W,
    B,
    G,
    V,
    Y,
    C: tl.constexpr,
    T: tl.constexpr,
    EPS: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    HAS_G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < C
    x = tl.load(X + row * C + col, mask, 0).to(tl.float32)
    var = tl.load(V + row)
    v = x * tl.rsqrt(var + EPS)
    if HAS_W:
        w = tl.load(W + col, mask, 0).to(tl.float32)
        v = (v.to(tl.bfloat16).to(tl.float32) * w).to(tl.bfloat16).to(tl.float32)
        if HAS_B:
            bias = tl.load(B + col, mask, 0).to(tl.float32)
            v = (v + bias).to(tl.bfloat16).to(tl.float32)
    else:
        v = v.to(tl.bfloat16).to(tl.float32)
    if HAS_G:
        gate = tl.load(G + (row // T) * C + col, mask, 0).to(tl.float32)
        v = (v * gate).to(tl.bfloat16).to(tl.float32)
    res = tl.load(RES + row * C + col, mask, 0).to(tl.float32)
    tl.store(Y + row * C + col, (res + v).to(tl.bfloat16), mask)


@triton.jit
def square_values(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + idx, idx < N, 0).to(tl.float32)
    tl.store(Y + idx, v * v, idx < N)


def reference_variance(x):
    squared = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    square_values[(triton.cdiv(x.numel(), 4096),)](
        x, squared, x.numel(), 4096, num_warps=4
    )
    return squared.mean(-1, keepdim=True)


def norm_scale(x, norm, scale=None):
    x = x.contiguous()
    c = x.shape[-1]
    t = x.shape[-2]
    y = torch.empty_like(x)
    w = norm.weight
    b = norm.bias
    if scale is not None:
        scale = scale.contiguous()
    variance = reference_variance(x)
    rms_scale[(x.numel() // c,)](
        x,
        w,
        b,
        scale,
        variance,
        y,
        c,
        t,
        norm.eps,
        w is not None,
        b is not None,
        scale is not None,
        triton.next_power_of_2(c),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return y


def norm_residual(value, residual, norm, gate=None):
    value = value.contiguous()
    residual = residual.contiguous()
    c = value.shape[-1]
    t = value.shape[-2]
    out = torch.empty_like(value)
    w = norm.weight
    b = norm.bias
    if gate is not None:
        gate = gate.contiguous()
    variance = reference_variance(value)
    rms_residual[(value.numel() // c,)](
        value,
        residual,
        w,
        b,
        gate,
        variance,
        out,
        c,
        t,
        norm.eps,
        w is not None,
        b is not None,
        gate is not None,
        triton.next_power_of_2(c),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


def block_forward(
    self,
    x,
    attn_mask,
    freqs_cis,
    adaln_input=None,
    noise_mask=None,
    adaln_noisy=None,
    adaln_clean=None,
):
    norms = (self.attention_norm1, self.attention_norm2, self.ffn_norm1, self.ffn_norm2)
    if (
        noise_mask is not None
        or x.dtype != torch.bfloat16
        or x.device.type != "cuda"
        or any(
            (
                (n.weight is not None and n.weight.dtype != torch.bfloat16)
                or (n.bias is not None and n.bias.dtype != torch.bfloat16)
            )
            or (n.bias is not None and n.bias.dtype != torch.bfloat16)
            for n in norms
        )
    ):
        return self._macaq_original_forward(
            x, attn_mask, freqs_cis, adaln_input, noise_mask, adaln_noisy, adaln_clean
        )
    if self.modulation:
        mod = self.adaLN_modulation(adaln_input)
        sm, gm, sf, gf = mod.unsqueeze(1).chunk(4, dim=2)
        gm, gf = gm.tanh(), gf.tanh()
        sm, sf = 1.0 + sm, 1.0 + sf
        attn = self.attention(
            norm_scale(x, self.attention_norm1, sm),
            attention_mask=attn_mask,
            freqs_cis=freqs_cis,
        )
        x = norm_residual(attn, x, self.attention_norm2, gm)
        return norm_residual(
            self.feed_forward(norm_scale(x, self.ffn_norm1, sf)), x, self.ffn_norm2, gf
        )
    attn = self.attention(
        norm_scale(x, self.attention_norm1),
        attention_mask=attn_mask,
        freqs_cis=freqs_cis,
    )
    x = norm_residual(attn, x, self.attention_norm2)
    return norm_residual(
        self.feed_forward(norm_scale(x, self.ffn_norm1)), x, self.ffn_norm2
    )


class Diff4DiffZImagePipeline(ZImagePipeline):
    @functools.wraps(ZImagePipeline.__call__)
    def __call__(self, *args, **kwargs):
        bound = inspect.signature(ZImagePipeline.__call__).bind_partial(
            self, *args, **kwargs
        )
        prompt = bound.arguments.get("prompt")
        embeddings = bound.arguments.get("prompt_embeds")
        count = (
            len(prompt)
            if isinstance(prompt, list)
            else (len(embeddings) if prompt is None and embeddings is not None else 1)
        )
        self._macaq_cfg_batch = count * bound.arguments.get("num_images_per_prompt", 1)
        try:
            return super().__call__(*args, **kwargs)
        finally:
            self._macaq_cfg_batch = None
            context = getattr(self, "_macaq_zimage_context", None)
            if context is not None:
                context["paired"] = False


def configure_zimage_pipeline(pipe, mode="fused"):
    from kernels import DiffusionW4A4Linear, FusedW4A4Linear
    from diff4diff import paired_linear, reference_linear

    if mode not in ("fused", "reference"):
        raise ValueError("kernel must be fused or reference")
    pipe.__class__ = Diff4DiffZImagePipeline
    pipe_ref = weakref.ref(pipe)
    context = {"paired": False}
    pipe._macaq_zimage_context = context
    previous_hook = getattr(pipe, "_macaq_zimage_hook", None)
    if previous_hook is not None:
        previous_hook.remove()

    def track(module, args, kwargs):
        pipeline = pipe_ref()
        batch = (
            getattr(pipeline, "_macaq_cfg_batch", None)
            if pipeline is not None
            else None
        )
        xs = args[0] if args else kwargs.get("x", [])
        context["paired"] = batch is not None and len(xs) == 2 * batch

    pipe._macaq_zimage_hook = pipe.transformer.register_forward_pre_hook(
        track, with_kwargs=True
    )

    class PairedLinear(FusedW4A4Linear):
        def forward(self, x):
            if context["paired"]:
                return (
                    paired_linear(x, self)
                    if mode == "fused"
                    else reference_linear(x, self)
                )
            return (
                super().forward(x)
                if mode == "fused"
                else DiffusionW4A4Linear.forward(self, x)
            )

    for name, module in list(pipe.transformer.named_modules()):
        if not isinstance(module, DiffusionW4A4Linear):
            continue
        if module.activation_precision != "w4a4":
            raise ValueError("Diff4Diff projections require W4A4 activations")
        replacement = PairedLinear(
            module.W_packed,
            module.W_scales,
            module.B_inv_T,
            module.bias,
            32,
            module.out_features,
            module.in_features,
            pre_scale=module.pre_scale,
            svd_down=module.svd_down,
            svd_up=module.svd_up,
        )
        parent, _, leaf = name.rpartition(".")
        setattr(pipe.transformer.get_submodule(parent), leaf, replacement)
    for module in pipe.transformer.modules():
        if not isinstance(module, ZImageTransformerBlock):
            continue
        if mode == "fused" and not hasattr(module, "_macaq_original_forward"):
            module._macaq_original_forward = module.forward
            module.forward = types.MethodType(block_forward, module)
        elif mode == "reference" and hasattr(module, "_macaq_original_forward"):
            module.forward = module._macaq_original_forward
            del module._macaq_original_forward
    return pipe
