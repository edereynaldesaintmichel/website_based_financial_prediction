import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from mlm_training_pipeline import annual_loss as panel
from mlm_training_pipeline.annual_train import activation_health, interval_metrics
from mlm_training_pipeline.fast_model import objective


class Logging(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            lr=1.5e-5,
            muonh=3.5e-5,
            number_lr=1.5e-4,
            warmup=1000,
            decay=0.1,
            steps=100000,
        )
        self.plan = {
            "totals": {"steps": 100000},
            "stages": [{"steps": 16500}, {"steps": 83500}],
        }
        # Deliberately unequal masked counts, including a batch without numbers.
        totals = torch.tensor([[20.0, 3.0, 40.0, 2.0], [8.0, 0.0, 8.0, 0.0]])
        self.stats = torch.cat(
            (
                torch.stack([objective(row) for row in totals])[:, None],
                torch.tensor([[2.0], [0.5]]),
                totals,
            ),
            dim=1,
        )

    def test_losses_rates_and_speed(self):
        metrics = interval_metrics(self.stats, self.args, 1, 32382, 0.5)
        self.assertEqual(metrics["train_loss"], 1.5)
        self.assertEqual(metrics["train_text"], 0.75)
        self.assertEqual(metrics["train_numeric"], 0.75)
        self.assertEqual(metrics["text_targets"], 48)
        self.assertEqual(metrics["numeric_targets"], 2)
        self.assertEqual(metrics["positions_per_second"], 64764)
        self.assertEqual(metrics["ms_per_step"], 250)
        self.assertEqual(metrics["clip_fraction"], 0.5)
        for step, factor in [(1, 0.001), (1000, 1.0), (20100, 1.0), (95001, 0.55)]:
            metrics = interval_metrics(self.stats, self.args, step, 32382, 0.5)
            self.assertAlmostEqual(
                metrics["lr_muonh"], self.args.muonh * factor, places=12
            )
            self.assertAlmostEqual(metrics["lr_body"], self.args.lr * factor, places=12)
            self.assertAlmostEqual(
                metrics["lr_number"], self.args.number_lr * factor, places=12
            )

    def test_display_across_restart(self):
        def old(step):
            return {
                "step": step,
                "train_loss": 2.3,
                "year": 2015,
                "norm": 7,
                "seconds": step * 0.33,
            }

        valid = {
            "step": 10000,
            "year": 2015,
            "historical_dev": {"text": 0.45, "mag": 1.02, "loss": 1.47},
        }
        new = old(10100) | interval_metrics(self.stats, self.args, 10100, 32382, 0.5)
        new["seconds"] = 30
        rows = [old(9900), old(10000), valid, old(10100), old(10200), new]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.jsonl"
            path.write_text("".join(json.dumps(x) + "\n" for x in rows) + '{"step":')
            train, dev = panel.read_rows(path)
        self.assertEqual(len(train), 3)
        self.assertEqual(dev, [valid])
        self.assertAlmostEqual(panel.seconds_per_step(train), 0.25)
        output = panel.render(self.plan, train, dev, 5)
        for value in (
            "16,500",
            "1.02000",
            "0.45000",
            "0.75000",
            "1.50000",
            "3.500e-05",
        ):
            self.assertIn(value, output)
        self.assertNotIn(
            "Training", panel.render(self.plan, train, dev, 5, history=True)
        )
        self.assertIn("3+ minutes", panel.render(self.plan, train, dev, 300))

    def test_legacy_rows(self):
        train = [
            {"year": 2015, "step": 10000, "seconds": 3000, "norm": 3, "train_loss": 1.4}
        ]
        view = panel.render(self.plan, train, [], 0)
        self.assertIn("Awaiting validation", view)
        self.assertNotIn("Numeric", view)

    def test_health_and_failure(self):
        samples = torch.tensor([[[10, 0.55, 100, 30], [30, 1.1, 50, 0]]])
        a = activation_health(samples)
        self.assertEqual(a["block"], 2)
        self.assertEqual(a["over_range"], 1)
        self.assertAlmostEqual(a["zero_fraction"], 0.20)
        old = {
            "step": 90000,
            "year": 2015,
            "seconds": 3000,
            "train_loss": 1.46,
            "norm": 3,
        }
        new = dict(old, step=90100, seconds=32, geglu=a)
        rows = [
            old,
            dict(old, step=95400),
            {"step": 90000, "resumed": True},
            new,
            {"step": 90200, "failure": "Non-finite metrics"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            train, dev = panel.read_rows(path)
        self.assertEqual([r["step"] for r in train], [90000, 90100])
        view = panel.render(self.plan, train, dev, 0)
        self.assertIn("STOPPED", view)
        self.assertIn("WARNING", view)
        self.assertIn("20.00%", view)
        self.assertIn("1/2 projections", view)
        new.update(
            precision={
                "weight_e4m3_max": 396,
                "fp16_momentum_max": 3,
                "at_limit": False,
                "scale_widenings": 0,
            },
            max_norm=8.33,
            clip_fraction=0.95,
            updates=100,
            max_loss=1.65,
        )
        trend = panel.render(self.plan, [old, new], [], 0, health=True)
        for text in ("Health", "FP8 wt", "90,100", "20.00%", "396.0", "8.33", "95%"):
            self.assertIn(text, trend)
        self.assertNotIn("90,000", trend)
        with self.assertRaises(FloatingPointError):
            activation_health(samples * float("nan"))
