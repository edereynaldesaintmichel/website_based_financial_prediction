"""Fresh SEC pass with the pretrained donor, current GeGLU scales and direct MuonH."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _sample(H, Y, S, D, M: tl.constexpr, N: tl.constexpr):
    i = tl.arange(0, 2048)
    row = (2 * (i // 64) + 1) * M // 64
    j = row * N + ((i // 64) * 37 % (N // 64)) * 64 + i % 64
    nz = tl.load(H + j) != 0.0
    zero = tl.load(Y + j).to(tl.float32) == 0.0
    tl.store(S + 1, tl.load(S) / (tl.load(D) * 448.0))
    tl.store(S + 2, tl.sum(nz.to(tl.int32), 0))
    tl.store(S + 3, tl.sum((nz & zero).to(tl.int32), 0))


def current_product(z, down):
    from mlm_training_pipeline import annual_direct, fast_fp8x

    scale, stats = down["x"], down["current_stats"]
    h = annual_direct.product(z, scale, stats)
    scale.mul_(8.0)
    y = torch.empty_like(h, dtype=torch.float8_e4m3fn)
    fast_fp8x._cast[(h.numel() // 1024,)](h, y, scale, h.numel(), 1024)
    _sample[(1,)](h, y, stats, scale, *h.shape)
    return y


def main():
    from mlm_training_pipeline import annual_repair as r
    from mlm_training_pipeline import annual_train as t

    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--fp8-tail",
        type=int,
        default=0,
        choices=range(28),
        metavar="N",
        help="Retain N final encoder segments instead of replaying them (0-27)."
        " Memory cost is about 0.85 GiB per segment. Default 0.",
    )
    p.set_defaults(
        run="ettin_fp8",
        data=Path("training_data/sec_corpus"),
        holdout=Path("training_data/fastsec/holdout.npz"),
        seed=2701,
        long_fraction=0.10,
        audit=False,
        watch_scales=True,
        fp8_direct=True,
    )
    opts = p.parse_args()
    for file, h in (
        ("manifest.parquet", r.NEW),
        ("SHA256SUMS", r.CHECKS),
        ("exclude_joint.json", r.JOINT),
    ):
        r.check(opts.data / file, h)
    data = t.catalog(opts.data, opts.holdout)
    schedule = t.plan(opts, data)
    cache = np.memmap("repair/sec.bin", mode="r", dtype=np.float32)
    assert cache.size == data.sizes.sum() == schedule["totals"]["unique"]
    with np.load("data/probe_dev.npz") as d:
        dev = dict(zip(d["cik"], zip(d["ids"], d["numbers"], strict=True), strict=True))
    assert len(dev) == 124 and set(dev) == set(data.dev)
    args = t.annual_recipe(opts, schedule)[0]
    print(schedule["totals"], vars(args), "fp8_tail", opts.fp8_tail, flush=True)
    if not opts.execute:
        return
    dest = Path("runs") / opts.run
    if opts.resume:
        assert (
            json.loads((dest / "plan.json").read_text()) == schedule
            and (dest / "resume.pt").is_file()
        )
    else:
        dest.mkdir(exist_ok=False)
        (dest / "plan.json").write_text(json.dumps(schedule, indent=2))
        (dest / "training.jsonl").touch()
    t.train(opts, data, schedule, cache, dev, dest)


if __name__ == "__main__":
    main()
