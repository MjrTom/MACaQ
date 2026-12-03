"""Diff4Diff activation encoding and fused W4A4 projection kernels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, P, H, A, S, K: tl.constexpr, HALF: tl.constexpr, G: tl.constexpr):
    row = tl.program_id(0)
    g = tl.program_id(1) * G + tl.arange(0, G)
    token = row // 2
    delta = row % 2 == 1
    c = tl.arange(0, 32)
    p = tl.load(
        X + token * K + g[:, None] * 32 + c[None, :], g[:, None] < K // 32, 0
    ).to(tl.float32)
    n = tl.load(
        X + (token + HALF) * K + g[:, None] * 32 + c[None, :], g[:, None] < K // 32, 0
    ).to(tl.float32)
    x = tl.where(delta, p - n, (p + n) * 0.5).to(tl.bfloat16).to(tl.float32)
    pre = tl.load(P + g[:, None] * 32 + c[None, :], g[:, None] < K // 32, 1).to(
        tl.float32
    )
    x = (x * pre).to(tl.bfloat16)
    h = tl.load(H + c[:, None] * 32 + c[None, :]).to(tl.bfloat16)
    rot = tl.dot(x, h, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
    maximum = tl.maximum(tl.max(tl.abs(rot), axis=1), 1e-20)
    exp = tl.minimum(tl.maximum(tl.floor(tl.log2(maximum)) - 2.0, -127.0), 127.0)
    z = tl.abs(rot) / tl.exp2(exp[:, None])
    code = (
        (z >= 0.25).to(tl.int32)
        + (z >= 0.75)
        + (z >= 1.25)
        + (z >= 1.75)
        + (z >= 2.5)
        + (z >= 3.5)
        + (z >= 5.0)
    ) | ((rot < 0).to(tl.int32) << 3)
    half = tl.arange(0, 16)
    lo = tl.gather(code, tl.broadcast_to((half * 2)[None, :], (G, 16)), 1)
    hi = tl.gather(code, tl.broadcast_to((half * 2 + 1)[None, :], (G, 16)), 1)
    tl.store(
        A + row * (K // 2) + g[:, None] * 16 + half[None, :],
        (lo | (hi << 4)).to(tl.uint8),
        g[:, None] < K // 32,
    )
    tl.store(S + row * (K // 32) + g, (exp + 127).to(tl.uint8), g < K // 32)


@triton.jit
def _gemm(
    A,
    W,
    AS,
    WS,
    D,
    U,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    RESIDUAL: tl.constexpr,
    BIAS: tl.constexpr,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 128,
    BK: tl.constexpr = 256,
):
    ri = tl.arange(0, BM)
    row = tl.program_id(0) * BM + ri
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    kb = tl.arange(0, BK // 2)
    ks = tl.arange(0, BK // 32)
    ap = A + row[:, None] * (K // 2) + kb[None, :]
    wp = W + col[:, None] * (K // 2) + kb[None, :]
    asp = AS + row[:, None] * (K // 32) + ks[None, :]
    wsp = WS + col[:, None] * (K // 32) + ks[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // BK):
        a = tl.load(ap, row[:, None] < M, 0)
        w = tl.load(wp, col[:, None] < N, 0)
        asc = tl.load(asp, row[:, None] < M, 127)
        wsc = tl.load(wsp, col[:, None] < N, 127)
        acc = tl.dot_scaled(a, asc, "e2m1", w.T, wsc, "e2m1", acc)
        ap += BK // 2
        wp += BK // 2
        asp += BK // 32
        wsp += BK // 32
    value = acc.to(tl.bfloat16).to(tl.float32)
    mean = tl.gather(value, tl.broadcast_to(((ri // 2) * 2)[:, None], (BM, BN)), 0)
    delta = tl.gather(value, tl.broadcast_to(((ri // 2) * 2 + 1)[:, None], (BM, BN)), 0)
    value = (mean + tl.where(row[:, None] % 2 == 0, 0.5, -0.5) * delta).to(tl.bfloat16)
    original = row // 2 + (row % 2) * (M // 2)
    if RESIDUAL:
        rank = tl.arange(0, R if R >= 16 else 16)
        d = tl.load(
            D + original[:, None] * R + rank[None, :],
            (row[:, None] < M) & (rank[None, :] < R),
            0,
        )
        u = tl.load(
            U + col[:, None] * R + rank[None, :],
            (col[:, None] < N) & (rank[None, :] < R),
            0,
        )
        value = (value.to(tl.float32) + tl.dot(d, u.T)).to(tl.bfloat16)
    if BIAS:
        b = tl.load(B + col, col < N, 0).to(tl.bfloat16)
        value = (value.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)
    tl.store(
        Y + original[:, None] * N + col[None, :],
        value,
        (row[:, None] < M) & (col[None, :] < N),
    )


def paired_linear(x, base):
    if x.ndim != 3 or x.shape[0] % 2 or x.dtype != torch.bfloat16:
        raise ValueError("Expected explicitly paired BF16 [2B,T,K]")
    k = base.in_features
    n = base.out_features
    if k % 256:
        raise ValueError("Input width must be divisible by 256")
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    if not m:
        return x.new_empty((*x.shape[:-1], n))
    if getattr(base, "activation_precision", "w4a4") != "w4a4":
        raise ValueError("Paired path requires W4A4")
    pre = (
        base.pre_scale
        if base.pre_scale is not None
        else torch.ones(k, device=x.device, dtype=x.dtype)
    )
    a = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty((m, k // 32), device=x.device, dtype=torch.uint8)
    _pack[(m, triton.cdiv(k // 32, 16))](
        flat, pre, base.B_inv_T, a, s, k, m // 2, 16, num_warps=4
    )
    down = (
        torch.nn.functional.linear(flat, base.svd_down)
        if base.svd_down is not None
        else None
    )
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    bm, bn, warps = 64, 128, 8
    if m >= 512 and down is not None and down.shape[1] == 16:
        if (k, n) in ((3072, 3072), (3072, 14336)):
            bm = 128
        elif (k, n) == (14336, 3072):
            bm, bn, warps = 128, 64, 4
    if down is not None and down.shape[1] == 32:
        if (k, n) in ((3840, 3840), (3840, 10240), (10240, 3840)):
            if m >= 512:
                bm = 128
            elif k == 10240:
                bm, bn = 128, 64
            else:
                warps = 4
    _gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        a,
        base.W_packed,
        s,
        base.W_scales,
        down,
        base.svd_up,
        base.bias,
        out,
        m,
        n,
        k,
        0 if down is None else down.shape[1],
        down is not None,
        base.bias is not None,
        BM=bm,
        BN=bn,
        num_warps=warps,
        num_stages=3,
    )
    return out.reshape(*x.shape[:-1], n)


def reference_linear(x, base):
    """Unfused implementation of the same mean/difference representation."""
    positive, negative = x.float().chunk(2)
    encoded = torch.cat([(positive + negative) * 0.5, positive - negative]).bfloat16()
    values = base._forward_macaq(encoded.flatten(0, 1), None)
    mean, delta = (
        values.reshape(*encoded.shape[:-1], base.out_features).float().chunk(2)
    )
    result = torch.cat([mean + 0.5 * delta, mean - 0.5 * delta]).bfloat16()
    if base.svd_down is not None:
        down = torch.nn.functional.linear(x.flatten(0, 1), base.svd_down)
        result = torch.addmm(result.flatten(0, 1), down, base.svd_up.T).reshape_as(
            result
        )
    if base.bias is not None:
        result = result + base.bias
    return result


def configure_pipeline(pipe, mode="fused"):
    """Use paired guidance on Wan video and Z-Image image pipelines."""
    import weakref
    from diffusers import WanPipeline, ZImagePipeline
    from kernels import DiffusionW4A4Linear, FusedW4A4Linear
    from wan_diff4diff import Diff4DiffWanPipeline
    from z_image import Diff4DiffZImagePipeline, configure_zimage_pipeline

    if type(pipe) in (ZImagePipeline, Diff4DiffZImagePipeline):
        return configure_zimage_pipeline(pipe, mode)

    if type(pipe) not in (WanPipeline, Diff4DiffWanPipeline):
        raise ValueError(
            "Diff4Diff supports Wan text-to-video and Z-Image text-to-image pipelines"
        )
    if (
        getattr(pipe, "transformer_2", None) is not None
        or pipe.config.boundary_ratio is not None
    ):
        raise ValueError("Diff4Diff requires a single-transformer Wan pipeline")
    if mode not in ("fused", "reference"):
        raise ValueError("kernel must be fused or reference")
    pipe.__class__ = Diff4DiffWanPipeline

    class Diff4DiffLinear(FusedW4A4Linear):
        def forward(self, x):
            pipeline = self._pipeline_ref()
            if pipeline is None or not pipeline.do_classifier_free_guidance:
                return (
                    super().forward(x)
                    if mode == "fused"
                    else DiffusionW4A4Linear.forward(self, x)
                )
            return (
                paired_linear(x, self) if mode == "fused" else reference_linear(x, self)
            )

    for name, module in list(pipe.transformer.named_modules()):
        if not isinstance(module, DiffusionW4A4Linear):
            continue
        if name.endswith((".attn2.to_k", ".attn2.to_v")):
            continue
        if module.activation_precision != "w4a4":
            raise ValueError("Diff4Diff projections require W4A4 activations")
        replacement = Diff4DiffLinear(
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
        replacement._pipeline_ref = weakref.ref(pipe)
        parent, _, leaf = name.rpartition(".")
        setattr(pipe.transformer.get_submodule(parent), leaf, replacement)
    from wan_kernels import configure_wan_kernels

    configure_wan_kernels(pipe.transformer, enabled=mode == "fused")
    return pipe
