"""Z-Image adapter, guidance pairing and exact normalization checks."""

from pathlib import Path
import sys
import unittest
from unittest import mock
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "diffusers"), str(ROOT / "quantize")]
from diffusers import ZImagePipeline
from diffusers.models.normalization import RMSNorm
from kernels import DiffusionW4A4Linear, FusedW4A4Linear
from pipelines import select_pipeline
from z_image import configure_zimage_pipeline, norm_scale, norm_residual


class Root(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = DiffusionW4A4Linear(
            torch.zeros(256, 128, dtype=torch.uint8),
            torch.full((256, 8), 127, dtype=torch.uint8),
            torch.eye(32, dtype=torch.bfloat16),
            None,
            32,
            256,
            256,
        )

    def forward(self, x):
        return self.proj(torch.zeros(len(x), 1, 256, dtype=torch.bfloat16))


class AdapterTests(unittest.TestCase):
    def test_pipeline_selection(self):
        self.assertIs(
            select_pipeline({"_class_name": "ZImagePipeline"}, "z-image"),
            ZImagePipeline,
        )
        with self.assertRaises(ValueError):
            select_pipeline({"_class_name": "ZImagePipeline"}, "z-image", True)

    def test_pairing_with_batch_and_truncation(self):
        flags = []

        def fake_call(pipe, prompt=None, num_images_per_prompt=1, **kwargs):
            pipe.transformer([None] * 4)
            pipe.transformer([None] * 2)

        pipe = ZImagePipeline.__new__(ZImagePipeline)
        pipe.register_modules(transformer=Root())

        def paired(x, base):
            flags.append("paired")
            return x

        def ordinary(module, x):
            flags.append("ordinary")
            return x

        with (
            mock.patch.object(ZImagePipeline, "__call__", fake_call),
            mock.patch("diff4diff.paired_linear", paired),
            mock.patch.object(FusedW4A4Linear, "forward", ordinary),
        ):
            configure_zimage_pipeline(pipe)
            pipe(prompt=["one", "two"])
            pipe.transformer([None] * 4)
            pipe.transformer.proj(torch.zeros(2, 1, 256, dtype=torch.bfloat16))
        self.assertEqual(flags, ["paired", "ordinary", "ordinary", "ordinary"])
        self.assertIsNone(pipe._macaq_cfg_batch)


@unittest.skipUnless(torch.cuda.is_available(), "Execution device unavailable")
class NormalizationTests(unittest.TestCase):
    def test_exact_normalization(self):
        torch.manual_seed(1203)
        with torch.no_grad():
            for length in (1, 35):
                for affine in (False, True):
                    norm = RMSNorm(
                        3840, eps=1e-5, elementwise_affine=affine, bias=affine
                    ).to(device="cuda", dtype=torch.bfloat16)
                    if affine:
                        norm.weight.copy_(torch.randn_like(norm.weight) * 0.1 + 1)
                        norm.bias.copy_(torch.randn_like(norm.bias) * 0.01)
                    x = torch.randn(
                        2, length, 3840, device="cuda", dtype=torch.bfloat16
                    )
                    other = torch.randn_like(x)
                    scale = 1 + torch.randn(
                        2, 1, 3840, device="cuda", dtype=torch.bfloat16
                    )
                    gate = torch.randn_like(scale).tanh()
                    self.assertTrue(
                        torch.equal(norm_scale(x, norm, scale), norm(x) * scale)
                    )
                    self.assertTrue(
                        torch.equal(
                            norm_residual(x, other, norm, gate), other + gate * norm(x)
                        )
                    )


class ZImageTransformer2DModel(nn.Module):
    config = {}

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "proj": nn.Linear(256, 256, bias=False, dtype=torch.bfloat16),
                        "adaLN_modulation": nn.Linear(
                            256, 256, bias=False, dtype=torch.bfloat16
                        ),
                    }
                )
            ]
        )
        self.noise_refiner = nn.Sequential(
            nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        )
        self.context_refiner = nn.Sequential(
            nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        )

    def forward(self, x):
        return self.context_refiner(self.noise_refiner(self.layers[0]["proj"](x)))


@unittest.skipUnless(torch.cuda.is_available(), "Execution device unavailable")
class CheckpointTests(unittest.TestCase):
    def test_quantize_save_reload(self):
        import tempfile
        import macaq_diffusers as macaq

        model = ZImageTransformer2DModel().cuda()
        x = torch.randn(2, 4, 256, device="cuda", dtype=torch.bfloat16)
        names = [n for n, _ in macaq.targets(model, "z-image")]
        self.assertEqual(len(names), 3)
        self.assertFalse(any("adaLN_modulation" in n for n in names))
        recipe = macaq.quantize(
            model, lambda: model(x), "z-image", flips=1, max_rows=8, svd_rank=8
        )
        with tempfile.TemporaryDirectory() as folder:
            macaq.save_checkpoint(model, Path(folder) / "model", recipe)
            other = ZImageTransformer2DModel()
            macaq.load_checkpoint(other, Path(folder) / "model")
            other.cuda()
            torch.testing.assert_close(model(x), other(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
