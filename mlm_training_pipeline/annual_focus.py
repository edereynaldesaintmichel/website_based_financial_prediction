"""Resume the original SEC run on the two longer contexts with paired validation."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from mlm_training_pipeline import annual_masking as masking
from mlm_training_pipeline import annual_repair as repair
from mlm_training_pipeline import annual_roles
from mlm_training_pipeline import annual_train as train
from mlm_training_pipeline import annual_validation as validation
from mlm_training_pipeline import annual_windows as windows

ROOT = Path("transition130")
OLD = Path("runs/ettin_fp8")
DEST = Path("runs/ettin_context130")
VOCAB = Path("results/ettin_transition/vocab.json")
PANEL = ROOT / "paired.npz"
CUTOFF = 130000


class TargetBuffer(train.BatchBuffer):
    """Stage fixed-shape packed tokens, positions and eligibility before CUDA replay."""

    def __init__(self, width, batch, selector, args, device="cuda"):
        super().__init__(width, device, batch)
        self.selector, self.args = selector, args
        shape = (batch, round((width + 1) * args.rate))
        self.pos = torch.empty(shape, device=device, dtype=torch.long)
        self.active = torch.empty(shape, device=device, dtype=torch.bool)
        self.staging = [
            torch.empty_like(x, device="cpu", pin_memory=self.packed.is_cuda)
            for x in (self.pos, self.active)
        ]

    def stage(self, cache, starts, index):
        values = cache[starts[:, None] + self.cpu_offsets]
        pos, active, counts = self.selector.batch(
            values, self.args.seed, index, self.args.rate
        )
        if self.busy:
            self.pending.synchronize()
        for cpu, gpu, data in zip(
            (self.host, *self.staging),
            (self.packed, self.pos, self.active),
            (values.reshape(-1), pos, active),
            strict=True,
        ):
            cpu.copy_(torch.from_numpy(data))
            gpu.copy_(cpu, non_blocking=True)
        if self.pending is not None:
            self.pending.record()
            self.busy = True
        return counts


class Focus:
    cutoff = CUTOFF

    def __init__(self, previous, plan):
        self.previous = previous
        self.selector = masking.Selector(VOCAB)
        self.stages = list(windows.load(plan, ROOT / "windows"))
        self.packs = {w: validation.panel(PANEL, w) for w in validation.LENGTHS}
        self.rows = []
        self.timers = []
        self.measuring = False

    def calibrate(self, initial, cache, args):
        pools = {}
        for w, b in windows.BATCHES.items():
            pools[b] = TargetBuffer(w, b, self.selector, args)
            pools[b].stage(cache, train.calibration_starts(initial, w, args.seed, b), 0)
        return pools

    def gather(self, pool, cache, offsets, index):
        counts = pool.stage(cache, offsets, index)
        self.rows.append((pool.length, *counts))

    def start_timer(self, index):
        # Time the first 1,000 updates only. Use the existing logging sync.
        self.measuring = index < self.cutoff + 1000
        if self.measuring:
            self.timers.append(
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
            )
            self.timers[-1][0].record()

    def end_timer(self):
        if self.measuring:
            self.timers[-1][1].record()

    def interval(self, records):
        meta = np.asarray(self.rows)
        if len(meta) != len(records) or not np.array_equal(
            records[:, 5].numpy(), meta[:, 4]
        ):
            raise RuntimeError("Actual numeric targets differ from the CPU mask plan")
        contexts = {}
        for length in np.unique(meta[:, 0]):
            mask = meta[:, 0] == length
            loss, _, text, num, nt, nm = records[mask].double().unbind(1)
            contexts[str(length)] = dict(
                updates=len(loss),
                loss=loss.mean().item(),
                text=(text / nt.clamp_min(1)).mean().item(),
                mag=(num / nm.clamp_min(1)).mean().item(),
                nt=int(nt.sum()),
                nm=int(nm.sum()),
            )
        if getattr(self, "timers", None):
            times = np.asarray([a.elapsed_time(b) for a, b in self.timers])
            for length in np.unique(meta[:, 0]):
                values = times[meta[: len(times), 0] == length]
                if len(values):
                    contexts[str(length)].update(
                        graph_ms=float(values.mean()),
                        graph_median_ms=float(np.median(values)),
                    )
            self.timers.clear()
        self.rows.clear()
        _, blocked, preferred, inactive, _ = meta.sum(0).tolist()
        return dict(
            context_train=contexts,
            mask_stats=dict(blocked=blocked, preferred=preferred, inactive=inactive),
        )

    def validate(self, net, dest, log, year, step, baseline=False):
        scores = validation.score(net, self.packs)
        row = dict(year=year, context_dev=scores, baseline=baseline)
        if baseline:
            # The same deterministic evaluation also runs on a retry from the anchor.
            tmp = dest / "baseline.tmp"
            tmp.write_text(
                json.dumps(dict(step=step, **row), allow_nan=False, indent=2)
            )
            tmp.replace(dest / "baseline.json")
        log(**row)
        return scores["2048"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(tail):
    torch.set_num_threads(3)
    opts = SimpleNamespace(
        run=OLD.name,
        data=Path("training_data/sec_corpus"),
        holdout=Path("training_data/fastsec/holdout.npz"),
        seed=2701,
        long_fraction=0.1,
        audit=False,
        watch_scales=True,
        fp8_direct=True,
        fp8_tail=tail,
        resume=True,
    )
    for file, h in (
        ("manifest.parquet", repair.NEW),
        ("SHA256SUMS", repair.CHECKS),
        ("exclude_joint.json", repair.JOINT),
    ):
        repair.check(opts.data / file, h)
    repair.check(
        VOCAB, "f2ae7f4d04b6df5b42d5cfe9f7fdb33bb0f517daebffcb3ed37a9a2bafe9daa5"
    )
    data = train.catalog(opts.data, opts.holdout)
    original = train.plan(opts, data)
    assert original == json.loads((OLD / "plan.json").read_text())
    previous = train.annual_recipe(opts, original)[1]
    cache = np.memmap("repair/sec.bin", mode="r", dtype=np.float32)
    assert cache.size == data.sizes.sum() == original["totals"]["unique"]
    plan = json.loads((ROOT / "windows/windows.json").read_text())
    change = plan["context_change"]
    assert change["step"] == CUTOFF and plan["manifest_sha256"] == repair.NEW
    assert plan["totals"]["unique"] + plan["totals"]["omitted"] == cache.size
    assert change["batch_sizes"] == {"2048": 8, "7999": 2}
    change.update(
        vocab=digest(VOCAB),
        panel=digest(PANEL),
        holdout=digest(opts.holdout),
        roles=digest(annual_roles.__file__),
        masking=digest(masking.__file__),
        windows=digest(windows.__file__),
        validation=digest(validation.__file__),
    )
    validation.verify(PANEL)
    with np.load(PANEL) as panel:
        plan["dev_companies"] = len(panel["company"])
        plan["validation_years"] = sorted({d[:4] for d in panel["date"].tolist()})
    assert plan["validation_years"] == ["2025", "2026"]
    opts.run = DEST.name
    args, signature, _ = train.annual_recipe(opts, plan)
    assert args.rate == 0.15 and args.eval_engine == "flash" and args.hide == 0.8
    focus = Focus(previous, plan)
    return opts, data, cache, plan, args, signature, focus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--fp8-tail", type=int, choices=[3, 7], default=7)
    cli = parser.parse_args()
    opts, data, cache, plan, args, signature, focus = prepare(cli.fp8_tail)
    print("Loaded", Path(train.__file__), plan["totals"], flush=True)
    if not cli.execute:
        anchor = torch.load(
            OLD / "resume.pt", map_location="cpu", weights_only=True, mmap=True
        )
        assert (
            anchor["step"] == anchor["ema_step"] <= CUTOFF
            and anchor["signature"] == focus.previous
        )
        print("CPU preflight OK", anchor["step"], args.batch, args.length, flush=True)
        return
    recovery = DEST / "resume.pt"
    if not recovery.is_file():
        raise FileNotFoundError(recovery)
    saved = torch.load(recovery, map_location="cpu", weights_only=True, mmap=True)
    start = saved["step"]
    if start == CUTOFF:
        assert saved["signature"] == focus.previous
    else:
        assert (
            start > CUTOFF
            and saved["signature"] == signature
            and (DEST / "baseline.json").exists()
        )
    assert start == saved["ema_step"]
    del saved
    path = DEST / "plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        assert start == CUTOFF
        path.write_text(json.dumps(plan, indent=2))
    opts.kernel_probe = (ROOT / "test_kernel").is_file()
    train.train(opts, data, plan, cache, None, DEST, focus=focus)


if __name__ == "__main__":
    main()
