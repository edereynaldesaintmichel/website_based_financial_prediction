"""CPU checks for the 130k target policy, context switch, paired masks and live view."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mlm_training_pipeline import annual_focus as focus
from mlm_training_pipeline import annual_loss
from mlm_training_pipeline import annual_masking as masking
from mlm_training_pipeline import annual_validation as validation
from mlm_training_pipeline import annual_windows as windows
from mlm_training_pipeline.annual_roles import classify


class Policies(unittest.TestCase):
    def test_structural_and_financial_numbers(self):
        for left, n, right, role in [
            ("April", 30, ", 2020", "date"),
            ("during fiscal", 2020, "we", "date"),
            ("Item", 7, "Management discussion", "reference"),
            ("Form", 10, "-K", "reference"),
            ("Net income | $", 2023, "|", "prefer"),
            ("Revenue|", 2023, "| 2022|", "ordinary"),
            ("We have", 250, "employees", "prefer"),
        ]:
            with self.subTest(left=left):
                self.assertEqual(classify(left, n, right), role)

    def test_blocked_masks(self):
        roles = np.tile(
            [
                masking.ORDINARY,
                masking.DATE,
                masking.PREFER,
                masking.TEXT,
                masking.REFERENCE,
            ],
            200,
        )
        for seed in range(20):
            p, active, blocked = masking.Selector.select(
                roles, roles == masking.TEXT, 150, np.random.default_rng(seed)
            )
            self.assertEqual(np.unique(p).size, 150)
            self.assertTrue(active.all())
            self.assertTrue((roles[p] < masking.DATE).all())
            self.assertGreater(blocked, 0)
            self.assertLessEqual(int((roles[p] > 0).sum()), 120)

    def test_no_replaceable_target(self):
        roles = np.full(50, masking.DATE)
        p, active, blocked = masking.Selector.select(
            roles, roles == masking.TEXT, 8, np.random.default_rng(1)
        )
        self.assertEqual(blocked, 8)
        self.assertFalse(active.any())
        self.assertEqual(len(set(p)), 8)

    def test_exact_coverage_and_replay(self):
        # The omitted 400-token filing and the two covered filing tails cannot mix.
        sizes = np.array([8500, 400, 2046, 2047, 7010, 9022])
        data = SimpleNamespace(
            sizes=sizes,
            starts=sizes.cumsum() - sizes,
            years=np.array([2013] + [2016] * 5),
        )
        prefix = (np.array([], np.int64),) * 2
        out = windows.pack(data, 2016, prefix, 2701)
        rows = {w: windows.make_groups(data, 2016, w, a, 2701) for w, a in out.items()}
        count, replay = windows.verify(data, 2016, rows, prefix)
        self.assertEqual(count, int(sum(sizes[2:])))
        self.assertGreater(replay, 0)
        self.assertEqual(windows.BATCHES, {2046: 8, 7997: 2})
        self.assertTrue(
            all(
                len(a) in (8, 2)
                for a in windows.WindowStage(2016, rows, 2701).batches()
            )
        )

    def test_paired_targets(self):
        n = windows.LONG
        start = (n - windows.MID) // 2
        packed = np.full((1, n), 56, dtype=np.float32)
        roles = np.zeros_like(packed, dtype=np.uint8)
        packed[0, start + 1] = 3.1
        roles[0, start + 1] = masking.PREFER
        pos = np.array([[1, 2]])
        hide = np.zeros_like(roles, dtype=bool)
        hide[0, pos + start] = True
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "panel.npz"
            np.savez(
                path,
                packed=packed,
                roles=roles,
                positions=pos,
                hide=hide,
                active=np.ones_like(pos, dtype=bool),
            )
            a, b = (validation.panel(path, w) for w in validation.LENGTHS)
        self.assertEqual([a[0].shape[1], b[0].shape[1]], [2048, 7999])
        self.assertTrue(torch.equal(a[0][:, 1:-1], b[0][:, start + 1 : start + 2047]))
        self.assertTrue(torch.equal(a[3] + start, b[3]))
        self.assertEqual(int(a[0][0, 2]), 50284)
        self.assertEqual(float(a[1][0, 2]), 13.0)
        self.assertTrue(a[8][0, 0])
        for x, y in zip(a[4:], b[4:], strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_baseline_and_monitor(self):
        mark = focus.Focus.__new__(focus.Focus)
        mark.packs = {}
        scores = {
            k: dict(text=0.4, mag=1.0, loss=1.4, financial=1.2)
            for k in ("2048", "7999")
        }
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(validation, "score", return_value=scores),
        ):
            path = Path(d)
            log = []
            mark.validate(
                None,
                path,
                lambda **row: log.append(dict(step=130000, **row)),
                2015,
                130000,
                baseline=True,
            )
            self.assertEqual(json.loads((path / "baseline.json").read_text()), log[0])
            logfile = path / "training.jsonl"
            logfile.write_text(json.dumps(log[0]) + "\n" + json.dumps(log[0]) + "\n")
            train, dev = annual_loss.read_rows(logfile)
            self.assertEqual(len(dev), 1)
            output = annual_loss.render({}, train, dev, 0)
            self.assertIn("7999", output)
            self.assertIn("2048", output)
            self.assertIn("baseline", output)

    def test_counts_match_gpu(self):
        mark = focus.Focus.__new__(focus.Focus)
        mark.rows = [(2048, 5, 2, 0, 4), (7999, 1, 0, 0, 2)]
        records = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0, 5.0, 4.0], [1.0, 2.0, 3.0, 4.0, 5.0, 2.0]]
        )
        with self.assertRaises(RuntimeError):
            mark.interval(records.flip(0))
        summary = mark.interval(records)
        self.assertEqual(summary["mask_stats"]["blocked"], 6)
        self.assertEqual(summary["context_train"]["7999"]["nm"], 2)
        self.assertEqual(mark.rows, [])


if __name__ == "__main__":
    unittest.main()
