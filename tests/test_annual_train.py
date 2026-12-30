"""CPU checks for the SEC chronology, masks and rolling recovery file."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from mlm_training_pipeline import annual_data as data
from mlm_training_pipeline import annual_train as train


class Annual(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "shards").mkdir()
        rows = []
        for year in (2025, 2014, 2026, *range(2024, 2014, -1)):
            for n in (509, 510, 511, 7997, 7998, 17002):
                rows.append((year, 1, 1, n))
        rows += [
            (2014, 2, 2, 1200),
            (2015, 2, 2, 1200),
            (2016, 2, 2, 1200),
            (2015, 3, 3, 1200),
            (2014, 1, 3, 1200),
        ]
        manifest, shards = [], []
        for j, (year, cik, parent, n) in enumerate(rows):
            meta = {"adsh": str(j), "filed": f"{year}-03-01", "seq_length": n + 2}
            manifest.append(
                {**meta, "shard": "a", "cik": str(cik), "archive_cik": str(parent)}
            )
            ids = np.full(n + 2, year, "<u2")
            ids[0], ids[-1] = 50281, 50282
            ids[1:-1:5] = 50280
            mask = ids == 50280
            shards.append(
                {
                    **meta,
                    "input_ids": ids.tobytes(),
                    "mask": np.packbits(mask, bitorder="little").tobytes(),
                    "values": np.full(mask.sum(), -3.25, "<f4").tobytes(),
                }
            )
        pq.write_table(pa.Table.from_pylist(manifest), self.root / "manifest.parquet")
        pq.write_table(pa.Table.from_pylist(shards[::-1]), self.root / "shards/a")
        self.data = data.select(self.root, [2], [3])

    def test_schedule(self):
        self.assertEqual(len(self.data.sizes), 55)
        self.assertEqual(self.data.years.max(), 2024)
        for fraction in (0.0, 0.10, 1.0):
            for stage in data.stages(self.data, long_fraction=fraction):
                data.audit(self.data, stage)
                info = stage.summary()
                self.assertEqual(
                    info["replay"] * 4, 0 if stage.year == 2015 else info["content"]
                )
                batches = list(stage.batches())
                self.assertEqual(len(batches), info["steps"])
                actual = 0
                for x, y in zip(batches, stage.batches(), strict=True):
                    np.testing.assert_array_equal(x, y)
                    years = self.data.years[
                        np.searchsorted(self.data.starts, x, side="right") - 1
                    ]
                    self.assertTrue((years <= stage.year).all())
                    if stage.year > 2015:
                        actual += (years < stage.year).sum() * (
                            data.SHORT if len(x) == 32 else data.LONG
                        )
                self.assertEqual(info["replay"], actual)

    def test_calibration(self):
        first = next(data.stages(self.data))
        before = next(first.batches()).copy()
        for width, batch in data.BATCH.items():
            # Enumerate all legal starts independently, including filings with
            # exactly one valid window and gaps occupied by later filings.
            valid = np.concatenate(
                [
                    np.arange(i, i + n - width + 1)
                    for i, n in zip(first.starts, first.sizes, strict=True)
                    if n >= width
                ]
            )
            for seed in (2701, 27):
                sample = train.calibration_starts(first, width, seed)
                rng = np.random.default_rng([seed, width])
                expected = valid[rng.integers(len(valid), size=batch)]
                np.testing.assert_array_equal(sample, expected)
                docs = np.searchsorted(self.data.starts, sample, side="right") - 1
                self.assertTrue((self.data.years[docs] <= 2015).all())
        np.testing.assert_array_equal(before, next(first.batches()))

    def test_cache(self):
        cache = np.empty(self.data.sizes.sum(), np.float32)
        dev = data.fill_cache(self.root, self.data, cache)
        self.assertEqual(set(dev), {2})
        self.assertEqual(dev[2][0][10], 2015)
        self.assertTrue(train.dev_batches(dev, "cpu")[0][-1].any())
        for width, batch in data.BATCH.items():
            pool = train.BatchBuffer(width, "cpu")
            starts = np.resize(self.data.starts[self.data.sizes >= width], batch)
            pool.gather(cache, starts)
            ids, values = pool.get(pool.start)
            self.assertTrue(ids[:, 0].eq(50281).all() and ids[:, -1].eq(50282).all())
            self.assertTrue(values[:, 1].eq(-3.25).all())
            np.testing.assert_array_equal(
                ids[:, 2].numpy(),
                self.data.years[np.searchsorted(self.data.starts, starts)],
            )
            self.assertTrue(values[:, 2].isnan().all())

    def test_annual_rates_and_resume(self):
        opts = SimpleNamespace(
            run="ettin_annual", data=self.root, holdout=self.root, seed=2701
        )
        args, current, original = train.annual_recipe(
            opts, {"totals": {"steps": 1_015_182}}
        )
        self.assertEqual(args.lr, 3.75e-6)
        self.assertEqual(args.number_lr, args.lr)
        self.assertEqual(args.muonh, 8.75e-6)
        self.assertEqual(args.number_head_optimizer, "match")
        self.assertTrue(args.direct_geglu)
        self.assertEqual(original["args"]["number_lr"], 0.00015)
        self.assertNotIn("direct_geglu", original["args"])
        path = self.root / "test.pt"
        net = torch.nn.Identity()
        opt = SimpleNamespace(params=[], masters=[], state=[], muonh=[])
        with patch("torch.cuda.set_rng_state"):

            def resume(signature, step):
                train.save(
                    path,
                    signature=signature,
                    step=step,
                    ema_step=step,
                    tensors={},
                    rng=torch.zeros(1),
                )
                return train.restore(path, current, net, opt, [], original=original)

            self.assertEqual(resume(original, 90000), (90000, 90000))
            self.assertEqual(resume(current, 100000), (100000, 100000))
            with self.assertRaises(ValueError):
                resume(original, 100000)
            with self.assertRaises(ValueError):
                resume({**original, "plan": {}}, 90000)

    def test_resume(self):
        net = torch.nn.Linear(2, 2, bias=False)
        net.scales_x = {"x": torch.ones(1)}
        master = net.weight.detach().clone()
        opt = SimpleNamespace(
            params=[net.weight],
            masters=[master],
            state=[],
            muonh=[
                (
                    net.weight,
                    master,
                    SimpleNamespace(fast=torch.ones(1)),
                    SimpleNamespace(a=torch.ones(1)),
                )
            ],
        )
        ema = [master.clone()]
        state = train.buffers(net, opt, ema)
        path = self.root / "resume.pt"
        train.save(
            path,
            signature="same",
            step=15,
            ema_step=12,
            rng=torch.zeros(1),
            tensors=state,
        )
        ref = master.clone()
        for t in state.values():
            t.zero_()
        with self.assertRaises(ValueError):
            train.restore(path, "changed", net, opt, ema)
        with patch("torch.cuda.set_rng_state") as restore:
            self.assertEqual(train.restore(path, "same", net, opt, ema), (15, 12))
            restore.assert_called_once()
        torch.testing.assert_close(net.weight, ref)
        torch.testing.assert_close(ema[0], ref)
        self.assertEqual(net.scales_x["x"].item(), 1.0)
        self.assertEqual(opt.muonh[0][2].fast.item(), 1.0)
        self.assertEqual(opt.muonh[0][3].a.item(), 1.0)

    def test_plan_only(self):
        with (
            patch.object(train, "catalog", return_value=self.data),
            patch.object(train, "train") as execute,
            patch("builtins.print"),
        ):
            train.main(["--data", str(self.root)])
            execute.assert_not_called()
