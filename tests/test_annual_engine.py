"""SM120 regression checks. Use the historical probe tools for full-model comparisons."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from mlm_training_pipeline.annual_train import BATCH, BatchBuffer, precision_health


class PrecisionHealthTests(unittest.TestCase):
    def test_ranges(self):
        net = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
        net[0].weight.data.fill_(0.25)
        net[0].scales_x = {"w": torch.tensor(1.0 / 512)}
        buf = torch.tensor([1, -20], dtype=torch.float16)
        moments = SimpleNamespace(fast=buf, slow=buf)
        opt = SimpleNamespace(muonh=[(None, None, moments, None)])
        result = precision_health(net, opt)
        self.assertEqual(result["fp16_momentum_max"], 20)
        self.assertEqual(result["weight_e4m3_max"], 128)
        self.assertFalse(result["at_limit"])
        net[0].weight.data.fill_(1.0)
        self.assertTrue(precision_health(net, opt)["at_limit"])
        net[0].weight.data.zero_()
        buf.fill_(65504)
        self.assertTrue(precision_health(net, opt)["at_limit"])
        buf.fill_(float("inf"))
        with self.assertRaises(FloatingPointError):
            precision_health(net, opt)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "requires Blackwell SM120",
)
class AnnualEngineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(522)
        self.old = torch.get_deterministic_debug_mode()
        self.addCleanup(torch.set_deterministic_debug_mode, self.old)

    def test_staging_slot(self):
        rng = np.random.default_rng(501)
        data = rng.standard_normal(100000, dtype=np.float32)
        on_gpu, on_cpu = [], []
        slots = {w: BatchBuffer(w, "cuda") for w in BATCH}
        with torch.cuda.stream(torch.cuda.Stream()):
            for width in [510, 510, 7997, 510, 7997, 7997] * 5:
                starts = rng.integers(0, len(data) - width + 1, size=BATCH[width])
                slot = slots[width]
                slot.gather(data, starts)
                on_gpu.append(slot.packed.clone())
                on_cpu.append(data[starts[:, None] + np.arange(width)].reshape(-1))
            torch.cuda.synchronize()
        for a, b in zip(on_gpu, on_cpu, strict=True):
            np.testing.assert_array_equal(a.cpu().numpy(), b)

    def test_rotary_and_local_derivatives(self):
        from mlm_training_pipeline import annual_rope, fast_local
        from mlm_training_pipeline.fast_kernels import _rotate

        for b, s in [(2, 512), (2, 8000)]:
            packed = torch.randn((b * s, 3 * 1792), device="cuda", dtype=torch.bfloat16)
            phase = torch.randn((s, 64), device="cuda")
            c, sn = phase.cos(), phase.sin()
            ref = [
                torch.empty((b, s, 28, 64), device="cuda", dtype=torch.bfloat16) for _ in range(3)
            ]
            _rotate[(b * s * 1792 // 1024,)](
                packed, c, sn, *ref, s, 1792, 64, 512, False, enable_fp_fusion=False
            )
            views = annual_rope.rotate(packed, c, sn, ref[0])
            for expected, got in zip(ref, views, strict=True):
                self.assertEqual(got.stride(1), 5376)
                self.assertTrue(expected.equal(got))
            if s == 512:
                o, lse, *_ = torch.ops.aten._flash_attention_forward(
                    *ref,
                    None,
                    None,
                    s,
                    s,
                    0.0,
                    False,
                    False,
                    window_size_left=64,
                    window_size_right=64,
                )
                do = torch.randn_like(o)
                a = fast_local.gradients(*ref, o, lse, do)
                b = annual_rope.gradients(*views, o, lse, do)
                self.assertTrue(all(x.equal(y) for x, y in zip(a, b, strict=True)))

    def test_unpadded_attention(self):
        from mlm_training_pipeline import annual_padding, fast_fusion
        from mlm_training_pipeline.annual_remat import _flash, _flash_grad

        torch.use_deterministic_algorithms(True)
        b, s, h, d = 2, 7999, 28, 64
        qkv = [torch.randn((b, s + 1, h, d), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        dy = torch.randn_like(qkv[0])
        window = 64
        ref = _flash(qkv, window, 1)
        actual = _flash(qkv, window, 1, True)
        self.assertTrue(ref[0].equal(actual[0]))
        self.assertTrue(actual[0][:, -1].eq(0).all())
        g = _flash_grad(qkv, ref, dy, window, 1)
        unpadded = _flash_grad(qkv, actual, dy, window, 1, True)
        for full, real in zip(g, unpadded, strict=True):
            self.assertTrue(full.equal(F.pad(real, (0, 0, 0, 0, 0, 1))))
        phase = torch.randn((s + 1, d), device="cuda")
        phase[-1].zero_()
        c, sn = phase.cos(), phase.sin()
        scale = torch.tensor(0.001, device="cuda")
        expected = fast_fusion.invrot(*g, c, sn, scale)
        got = annual_padding.gradients(*unpadded, c, sn, scale)
        for a, b in zip(expected, got, strict=True):
            for x, y in zip(a, b, strict=True):
                self.assertTrue(x.view(torch.uint8).equal(y.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
