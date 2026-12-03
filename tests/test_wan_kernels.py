"""Exact arithmetic and reversible Wan runtime configuration."""

from pathlib import Path
import sys
import unittest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "diffusers"), str(ROOT / "quantize")]
from diffusers.models.transformers.transformer_wan import WanTransformerBlock
from wan_kernels import (
    apply_mod,
    apply_res,
    rotary,
    configure_wan_kernels,
    RotaryProcessor,
)


class ConfigurationTests(unittest.TestCase):
    def test_reversible_and_idempotent(self):
        model = nn.Module()
        block = WanTransformerBlock(128, 256, 1, cross_attn_norm=True)
        model.blocks = nn.ModuleList([block])
        before = set(model.state_dict())
        forward, processor = block.forward, block.attn1.processor
        configure_wan_kernels(model)
        wrapped = block.attn1.processor
        self.assertIsInstance(wrapped, RotaryProcessor)
        configure_wan_kernels(model)
        self.assertIs(block.attn1.processor, wrapped)
        self.assertEqual(set(model.state_dict()), before)
        configure_wan_kernels(model, enabled=False)
        self.assertEqual(block.forward, forward)
        self.assertIs(block.attn1.processor, processor)


@unittest.skipUnless(torch.cuda.is_available(), "Execution device unavailable")
class ArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_grad_enabled(False)
        torch.manual_seed(1203)

    def test_modulation_and_residual(self):
        for length in (1, 35):
            for per_token in (False, True):
                for dtype in (torch.float32, torch.bfloat16):
                    c = 3072
                    shape = (2, length, 12, c) if per_token else (2, 12, c)
                    emb = torch.randn(shape, device="cuda", dtype=torch.bfloat16)[
                        ..., ::2, :
                    ]
                    table = torch.randn(1, 6, c, device="cuda", dtype=dtype)
                    norm = torch.randn(2, length, c, device="cuda", dtype=torch.float32)
                    x = torch.randn_like(norm).bfloat16()
                    value = torch.randn_like(x)
                    mod = emb.float() + (table.unsqueeze(0) if per_token else table)
                    chunks = mod.chunk(6, dim=2 if per_token else 1)
                    if per_token:
                        chunks = [v.squeeze(2) for v in chunks]
                    for start in (0, 3):
                        shift, scale, gate = chunks[start : start + 3]
                        expected = (norm * (1 + scale) + shift).bfloat16()
                        self.assertTrue(
                            torch.equal(apply_mod(norm, emb, table, start), expected)
                        )
                        expected = (x.float() + value.float() * gate).bfloat16()
                        self.assertTrue(
                            torch.equal(
                                apply_res(x, value, emb, table, start + 2), expected
                            )
                        )

    def test_projection_partial_tile(self):
        import triton
        from kernels import DiffusionW4A4Linear
        from diff4diff import paired_linear, _pack, _gemm
        from macaq_mxfp4 import make_hadamard

        m, k, n, rank = 514, 3072, 3072, 16
        base = DiffusionW4A4Linear(
            torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8),
            torch.full((n, k // 32), 117, device="cuda", dtype=torch.uint8),
            make_hadamard(32, device="cuda").bfloat16(),
            torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.01,
            32,
            n,
            k,
            pre_scale=torch.ones(k, device="cuda", dtype=torch.bfloat16),
            svd_down=torch.randn(rank, k, device="cuda", dtype=torch.bfloat16) * 0.01,
            svd_up=torch.randn(n, rank, device="cuda", dtype=torch.bfloat16) * 0.01,
        )
        x = torch.randn(2, m // 2, k, device="cuda", dtype=torch.bfloat16)
        flat = x.flatten(0, 1)
        packed = torch.empty((m, k // 2), device="cuda", dtype=torch.uint8)
        scales = torch.empty((m, k // 32), device="cuda", dtype=torch.uint8)
        _pack[(m, triton.cdiv(k // 32, 16))](
            flat,
            base.pre_scale,
            base.B_inv_T,
            packed,
            scales,
            k,
            m // 2,
            16,
            num_warps=4,
        )
        down = torch.nn.functional.linear(flat, base.svd_down)
        expected = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        _gemm[(triton.cdiv(m, 64), triton.cdiv(n, 128))](
            packed,
            base.W_packed,
            scales,
            base.W_scales,
            down,
            base.svd_up,
            base.bias,
            expected,
            m,
            n,
            k,
            rank,
            True,
            True,
            num_warps=8,
            num_stages=3,
        )
        self.assertTrue(
            torch.equal(paired_linear(x, base), expected.reshape(2, m // 2, n))
        )

    def test_rotary(self):
        for length in (1, 35):
            q = torch.randn(2, length, 3, 128, device="cuda", dtype=torch.bfloat16)
            k = torch.randn_like(q)
            angle = torch.randn(1, length, 1, 64, device="cuda")
            cos = angle.cos().repeat_interleave(2, -1)
            sin = angle.sin().repeat_interleave(2, -1)

            def reference(x):
                a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
                y = torch.empty_like(x)
                y[..., ::2] = a * cos[..., ::2] - b * sin[..., 1::2]
                y[..., 1::2] = a * sin[..., 1::2] + b * cos[..., ::2]
                return y

            a, b = rotary(q, k, (cos, sin))
            self.assertTrue(torch.equal(a, reference(q)))
            self.assertTrue(torch.equal(b, reference(k)))


if __name__ == "__main__":
    unittest.main()
