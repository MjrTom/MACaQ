"""Numerical and checkpoint checks for Diff4Diff and optional SVD corrections."""

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "diffusers"), str(ROOT / "quantize")]
import torch
from torch import nn
import macaq_diffusers as macaq
from kernels import DiffusionW4A4Linear, set_kernel
from diff4diff import paired_linear, reference_linear
from macaq_mxfp4 import (
    make_hadamard,
    mxfp4_rtn_signed_index,
    pack_mxfp4_from_signed_index,
)
from macaq_vllm_mxfp4_dense import rotate_blocks


class WanTransformer3DModel(nn.Module):
    config = {}

    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(nn.Linear(768, 137, dtype=torch.bfloat16))


@unittest.skipUnless(torch.cuda.is_available(), "Execution device unavailable")
class Diff4DiffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_grad_enabled(False)
        torch.manual_seed(612011)
        cls.rotation = make_hadamard(32, device="cuda").bfloat16()
        cls.pre = torch.exp(torch.linspace(-2, 2, 768, device="cuda")).bfloat16()
        weight = torch.randn(137, 768, device="cuda", dtype=torch.bfloat16) * 0.03
        q, e, _ = mxfp4_rtn_signed_index(
            rotate_blocks(weight / cls.pre, cls.rotation).float(), 32
        )
        cls.packed, cls.scales = pack_mxfp4_from_signed_index(q, e, 32)

    def layer(self, rank, bias=True):
        return DiffusionW4A4Linear(
            self.packed,
            self.scales,
            self.rotation,
            torch.randn(137, device="cuda", dtype=torch.bfloat16) * 0.01
            if bias
            else None,
            32,
            137,
            768,
            pre_scale=self.pre,
            svd_down=torch.randn(rank, 768, device="cuda", dtype=torch.bfloat16) * 0.03
            if rank
            else None,
            svd_up=torch.randn(137, rank, device="cuda", dtype=torch.bfloat16) * 0.03
            if rank
            else None,
        )

    def test_fused_projection_and_roundtrip(self):
        for rank in (0, 8, 16, 32, 64):
            for bias in (True, False):
                with self.subTest(rank=rank, bias=bias):
                    base = self.layer(rank, bias)
                    for batch, equal in ((1, False), (3, False), (1, True)):
                        x = torch.randn(
                            batch * 2, 35, 768, device="cuda", dtype=torch.bfloat16
                        )
                        if equal:
                            x[batch:] = x[:batch]
                        expected = reference_linear(x, base)
                        actual = paired_linear(x, base)
                        error = (
                            (actual.float() - expected.float()).square().mean().sqrt()
                        )
                        scale = expected.float().square().mean().sqrt()
                        self.assertLess(float(error / scale), 0.008)
                        if equal:
                            self.assertTrue(torch.equal(actual[:batch], actual[batch:]))
                    toy = WanTransformer3DModel().cuda()
                    toy.blocks[0] = base
                    with tempfile.TemporaryDirectory() as folder:
                        checkpoint = Path(folder) / "model"
                        macaq.save_checkpoint(
                            toy, checkpoint, dict(family="wan", diff4diff=True)
                        )
                        restored = WanTransformer3DModel()
                        manifest = macaq.load_checkpoint(restored, checkpoint)
                        self.assertTrue(manifest["recipe"]["diff4diff"])
                        torch.testing.assert_close(
                            restored.state_dict(),
                            toy.state_dict(),
                            check_device=False,
                            atol=0,
                            rtol=0,
                        )
                    set_kernel(toy, "fused")
                    fused = toy.blocks[0](x)
                    native = base(x)
                    error = (fused.float() - native.float()).square().mean().sqrt()
                    self.assertLess(
                        float(error / native.float().square().mean().sqrt()), 0.008
                    )
                    set_kernel(toy, "reference")
                    torch.testing.assert_close(toy.blocks[0](x), native, atol=0, rtol=0)

    def test_quantize_and_reload(self):
        for rank in (0, 16):
            with self.subTest(rank=rank), tempfile.TemporaryDirectory() as folder:
                model = WanTransformer3DModel().cuda()
                x = torch.randn(2, 5, 768, device="cuda", dtype=torch.bfloat16)
                recipe = macaq.quantize(
                    model,
                    lambda: model.blocks(x),
                    "wan",
                    flips=2,
                    max_rows=8,
                    svd_rank=rank,
                )
                recipe["diff4diff"] = True
                checkpoint = Path(folder) / "model"
                macaq.save_checkpoint(model, checkpoint, recipe)
                restored = WanTransformer3DModel()
                macaq.load_checkpoint(restored, checkpoint)
                restored.cuda()
                self.assertEqual(restored.blocks[0].svd_down is None, rank == 0)
                torch.testing.assert_close(
                    paired_linear(x, model.blocks[0]),
                    paired_linear(x, restored.blocks[0]),
                    atol=0,
                    rtol=0,
                )

    def test_invalid_pair(self):
        with self.assertRaises(ValueError):
            paired_linear(
                torch.zeros(3, 7, 768, device="cuda", dtype=torch.bfloat16),
                self.layer(0),
            )

    def test_svd_reconstruction(self):
        a = torch.randn(96, 8, device="cuda")
        b = torch.randn(8, 128, device="cuda")
        weight = a @ b
        remainder, down, up = macaq.split_svd(weight, 8)
        torch.testing.assert_close(
            remainder + up.float() @ down.float(), weight, atol=1e-4, rtol=1e-4
        )
        self.assertLess(float(remainder.norm() / weight.norm()), 0.01)


if __name__ == "__main__":
    unittest.main()
