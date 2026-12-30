"""Bound the effect of widening overflowed projection scales after channel balancing."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mlm_training_pipeline.annual_limits import adjust_weights, balance


def fixture(peaks, device="cpu", width=16):
    layers = []
    for peak in peaks:
        layer = torch.nn.Linear(width, width, bias=False, device=device, dtype=torch.bfloat16)
        layer.weight.data.fill_(3)
        layer.weight.data[5, 7] = peak
        layer.scales_x = {kind: torch.tensor(1.0, device=device) for kind in ("x", "w", "g")}
        layers.append(layer)
    return torch.nn.Sequential(*layers)


class AnnualLimitTests(unittest.TestCase):
    def test_minimal_widening(self):
        net = fixture([1, 448, 450, 896, 900, 3000])
        pointers = [l.scales_x["w"].data_ptr() for l in net]
        before = [l.weight.detach().clone() for l in net]
        changes = adjust_weights(net)
        self.assertEqual(changes.tolist(), [1.0, 1.0, 2.0, 2.0, 4.0, 8.0])
        for i, layer in enumerate(net):
            self.assertEqual(pointers[i], layer.scales_x["w"].data_ptr())
            self.assertTrue(before[i].equal(layer.weight))
            self.assertLessEqual(float(before[i].abs().max() / layer.scales_x["w"]), 448)
            self.assertEqual(layer.scales_x["x"].item(), 1.0)
            self.assertEqual(layer.scales_x["g"].item(), 1.0)
        self.assertTrue(adjust_weights(net).eq(1).all())

    def test_no_encoder_scales(self):
        with self.assertRaises(RuntimeError):
            adjust_weights(torch.nn.Identity())

    def test_checks_live_weights_only_after_balancing(self):
        net = fixture([128])
        scale = net[0].scales_x["w"]
        with patch("mlm_training_pipeline.fast_teleport.apply") as rebalance:
            rebalance.side_effect = lambda *args: net[0].weight.data.fill_(640)
            for step in (25, 49, 51, 1825):
                self.assertIsNone(balance(net, None, [], step, 2480))
            rebalance.assert_not_called()
            self.assertIsNone(balance(net, None, [], 50, 2480, guard=False))
            self.assertEqual(scale.item(), 1.0)
            net[0].weight.data.fill_(128)
            self.assertEqual(balance(net, None, [], 1800, 2480).item(), 2.0)
            self.assertEqual(scale.item(), 2.0)
            self.assertEqual(rebalance.call_count, 2)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "requires Blackwell SM120",
    )
    @torch.no_grad()
    def test_graph_and_resume(self):
        from mlm_training_pipeline.annual_train import buffers, restore, save
        from mlm_training_pipeline.fast_fusion import quantize
        from results.ettin_5090.range_probe import decode

        net = fixture([640], "cuda", 128)
        layer = net[0]
        d = layer.scales_x["w"]
        ptr = d.data_ptr()
        scratch = torch.cuda.Stream()
        scratch.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(scratch):
            quantize(layer.weight, layer.scales_x, "w")
        torch.cuda.current_stream().wait_stream(scratch)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=scratch):
            layouts, _ = quantize(layer.weight, layer.scales_x, "w")

        def read():
            graph.replay()
            return [x.clone() for x in [decode(layouts[0], d), decode(layouts[1], d).T]]

        before = read()
        self.assertEqual(adjust_weights(net).item(), 2.0)
        after = read()
        self.assertEqual(d.data_ptr(), ptr)
        for old, new in zip(before, after, strict=True):
            self.assertGreater(
                float((old - layer.weight).norm()), float((new - layer.weight).norm())
            )
            self.assertTrue(new[0].equal(old[0]))
        opt = SimpleNamespace(masters=[], params=[], state=[], muonh=[])
        # Only a dummy scalar calibration table is persisted.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scales.pt"
            save(
                path,
                signature={},
                tensors=buffers(net, opt, []),
                step=25,
                ema_step=24,
                rng=torch.cuda.get_rng_state(),
            )
            d.fill_(1.0)
            self.assertTrue(read()[0].equal(before[0]))
            self.assertEqual(restore(path, {}, net, opt, []), (25, 24))
            self.assertEqual(d.data_ptr(), ptr)
            for decoded, restored in zip(after, read(), strict=True):
                self.assertTrue(decoded.equal(restored))


if __name__ == "__main__":
    unittest.main()
