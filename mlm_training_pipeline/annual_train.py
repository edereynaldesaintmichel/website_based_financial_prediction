"""Plan by default. Only --execute starts the chronological Ettin-1B run."""

import argparse
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from mlm_training_pipeline.annual_data import BATCH, audit, catalog, fill_cache, stages
from mlm_training_pipeline.fast_data import corrupt, training_batch
from mlm_training_pipeline.fast_packed import PackedPool


def settings(opts, steps):
    """Original settings shared with the 5090 benchmarks and the 90k checkpoint."""
    from mlm_training_pipeline.fast_train import parse_args

    # General Ettin donor only. Experimental SEC checkpoints saw later filings.
    return parse_args(
        [
            "--run",
            opts.run,
            "--model",
            "ettin1b",
            "--init",
            "",
            "--data",
            str(opts.data),
            "--holdout",
            str(opts.holdout),
            "--steps",
            str(steps),
            "--seed",
            str(opts.seed),
            "--engine",
            "nv4-fused",
            "--graph",
            "--fast-adam",
            "--fast-polar",
            "--muonh",
            "3.5e-5",
            "--quick-muonh",
            "stack9",
            "--number-head-optimizer",
            "match",
            "--lr",
            "1.5e-5",
            "--number-lr",
            ".00015",
            "--beta2",
            ".98",
            "--ema",
            "90",
            "--warmup",
            "1000",
            "--decay",
            ".1",
            "--length",
            "512",
            "--batch",
            "32",
            "--eval-every",
            "10000",
            "--log-every",
            "100",
        ]
    )


def annual_recipe(opts, schedule):
    """Keep optimizer group order and moments when continuing the original run."""
    args = settings(opts, schedule["totals"]["steps"])
    original = {
        "plan": schedule,
        "args": vars(args).copy(),
        "numpy": str(np.__version__),
    }
    if getattr(opts, "fp8_direct", False):
        args.muonh = 4.375e-6
        args.lr = args.number_lr = 1.875e-6
        args.decay = 0.8
        args.engine = "fp8"
        args.direct_geglu = False
        args.fp8_direct = True
        args.bires = False
        if "context_change" in schedule:
            args.length, args.batch = 2048, 8
        return args, {**original, "args": vars(args).copy()}, None
    args.muonh = 8.75e-6
    args.lr = args.number_lr = 3.75e-6
    args.direct_geglu = True
    return args, {**original, "args": vars(args).copy()}, original


def plan(opts, data):
    rows = []
    for stage in stages(data, opts.seed, opts.long_fraction):
        if opts.audit:
            audit(data, stage)
        rows.append(stage.summary())
    totals = {k: sum(r[k] for r in rows) for k in rows[0] if k != "year"}
    return {
        "seed": opts.seed,
        "long_fraction": opts.long_fraction,
        "dev_companies": len(data.dev),
        "replay_after_2015": 0.25,
        "stages": rows,
        "totals": totals,
        "manifest_sha256": hashlib.sha256(
            (opts.data / "manifest.parquet").read_bytes()
        ).hexdigest(),
    }


def calibration_starts(stage, width, seed, batch_size=None):
    """Sample uniformly among complete historical spans, independently of training."""
    if stage.year != 2015:
        raise ValueError(
            "Only the initial, through-2015 pool can calibrate projection scales"
        )
    count = np.maximum(stage.sizes - width + 1, 0)
    ends = count.cumsum()
    if not len(ends) or not ends[-1]:
        raise ValueError(f"No initial spans of length {width}")
    draw = np.random.default_rng([seed, width]).integers(
        ends[-1], size=batch_size or BATCH[width]
    )
    doc = np.searchsorted(ends, draw, side="right")
    return stage.starts[doc] + draw - ends[doc] + count[doc]


def dev_batches(dev, device, batch_size=2):
    """Use one fixed corruption of the same pre-2016 passages across years."""
    ids, values = (torch.from_numpy(np.stack(column)) for column in zip(*dev.values()))
    gen = torch.Generator().manual_seed(427)
    pos = torch.rand((len(ids), 1022), generator=gen).topk(153).indices + 1
    pack = corrupt(ids.int(), values, pos, torch.ones_like(pos, dtype=torch.bool), gen)
    return [
        tuple(t[i : i + batch_size].to(device) for t in pack)
        for i in range(0, len(ids), batch_size)
    ]


def evaluate(net, val, engine):
    """Avoid a second persistent copy of every EMA weight in autocast's cache."""
    from mlm_training_pipeline.fast_train import evaluate as score

    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        return score(net, val, engine)


class BatchBuffer(PackedPool):
    """Reuse the packed decoder with just one GPU minibatch per context length."""

    def __init__(self, width, device, batch_size=None):
        size = batch_size or BATCH[width]
        self.length = width + 2
        self.offsets = torch.arange(width, device=device)
        self.cpu_offsets = np.arange(width)
        self.packed = torch.empty(size * width, device=device)
        self.start = torch.arange(size, device=device) * width
        self.host = torch.empty_like(
            self.packed, device="cpu", pin_memory=self.packed.is_cuda
        )
        self.pending = torch.cuda.Event() if self.packed.is_cuda else None
        self.busy = False

    def gather(self, cache, starts):
        values = cache[starts[:, None] + self.cpu_offsets]
        # Wait for this staging slot's previous DMA, never the update itself.
        # Read the random file pages first to overlap page faults with compute.
        if self.busy:
            self.pending.synchronize()
        self.host.copy_(torch.from_numpy(values.reshape(-1)))
        self.packed.copy_(self.host, non_blocking=True)
        if self.pending is not None:
            self.pending.record()
            self.busy = True


def training_update(
    net, opt, args, pool, *, mode="optimized", group=4, detailed=False, fp8_tail=0
):
    """One full-size corruption and one globally normalized, clipped update."""
    from mlm_training_pipeline.annual_engine import totals
    from mlm_training_pipeline.fast_model import objective

    net.zero_grad(set_to_none=True)
    if hasattr(pool, "active"):
        ids, values = pool.get(pool.start)
        batch = corrupt(ids, values, pool.pos, pool.active, hide=args.hide)
    else:
        batch = training_batch(pool, pool.start, args.rate, args.hide)
    with torch.autocast("cuda", torch.bfloat16):
        direct = mode == "optimized" and getattr(args, "direct_geglu", False)
        sums = totals(
            net,
            batch,
            mode="direct_geglu" if direct else mode,
            group=group,
            fp8_tail=fp8_tail,
        )
        loss = objective(sums)
    loss.backward()
    if mode in ("optimized", "fp8"):
        from mlm_training_pipeline.annual_streams import update

        norm = update(opt, 2)
    else:
        norm = opt.step()
    stats = torch.stack([loss.detach(), norm])
    return torch.cat((stats, sums.detach())) if detailed else stats


def capture_steps(
    net,
    opt,
    args,
    pools,
    *,
    mode="optimized",
    group=4,
    trace=None,
    detailed=False,
    fp8_tail=0,
):
    """Warm both shapes before capturing. Keep the states outside shared scratch."""

    # Input buffers and all persistent optimizer state belong to the caller.
    # The graph-owned tensors have no inter-replay dependencies. Copy the
    # result vector to caller-owned storage before any subsequent replay.
    def update(pool):
        return training_update(
            net,
            opt,
            args,
            pool,
            mode=mode,
            group=group,
            detailed=detailed,
            fp8_tail=fp8_tail,
        )

    if mode in ("optimized", "serial"):
        from mlm_training_pipeline.annual_plans import prepare

        prepare()
    # Never prepare an active coefficient during calibration or capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for batch, pool in pools.items():
            for i in range(
                2
                if "g" in getattr(net.modernbert.layers[0].attn.Wqkv, "scales_x", {})
                else 3
            ):
                update(pool)
                net.zero_grad(set_to_none=True)
                if trace:
                    trace(f"warm_{batch}_{i}")
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    scratch = torch.cuda.graph_pool_handle()
    graphs = {}
    for batch, pool in pools.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=scratch, stream=stream):
            stats = update(pool)
        net.zero_grad(set_to_none=True)
        graphs[batch] = graph, stats
        if trace:
            trace(f"capture_{batch}")
    return graphs


def buffers(net, opt, ema):
    """All persistent tensors for Stack9, including non-module optimizer state."""
    result = {}
    for i, (master, avg) in enumerate(zip(opt.masters, ema, strict=True)):
        result[f"master.{i}"] = master
        result[f"ema.{i}"] = avg
    for i, (_, _, m, v, _, _) in enumerate(opt.state):
        result[f"adam.{i}.m"] = m
        result[f"adam.{i}.v"] = v
    for i, (_, _, moments, factors) in enumerate(opt.muonh):
        for obj in (moments, factors):
            if obj is None:
                continue
            for key, value in vars(obj).items():
                if torch.is_tensor(value):
                    result[f"matrix.{i}.{key}"] = value
    for name, layer in net.named_modules():
        for key, scale in getattr(layer, "scales_x", {}).items():
            result[f"scale.{name}.{key}"] = scale
    return result


@torch.no_grad()
def precision_health(net, opt):
    """Check the live training weights and scaled FP16 momenta between replays."""
    weights = {}
    for name, layer in net.named_modules():
        scale = getattr(layer, "scales_x", {}).get("w")
        if scale is not None:
            weights[name] = layer.weight.abs().amax().float() / scale
    momenta = [
        v.abs().amax().float()
        for _, _, moments, _ in opt.muonh
        for v in (moments.fast, moments.slow)
        if v.dtype == torch.float16
    ]
    if not weights or not momenta:
        raise RuntimeError("Expected calibrated projections and scaled Stack9 momenta")
    peaks = torch.stack(list(weights.values()) + momenta).cpu()
    if not torch.isfinite(peaks).all():
        raise FloatingPointError("Non-finite projection range")
    value, index = peaks[: len(weights)].max(0)
    moment = peaks[len(weights) :].max()
    return {
        "weight_e4m3_max": float(value),
        "layer": list(weights)[int(index)],
        "fp16_momentum_max": float(moment),
        "at_limit": bool(value >= 448 or moment >= 65504),
    }


def save(path, **payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def restore(path, signature, net, opt, ema, *, original=None, prior_data=None):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    migrate = (
        original is not None
        and saved["step"] == saved["ema_step"] == 90_000
        and saved["signature"] == original
    )
    if prior_data is not None:
        migrate = (
            saved["step"]
            == saved["ema_step"]
            == (
                signature["plan"]["context_change"]["step"]
                if "context_change" in signature["plan"]
                else signature["plan"]["repair"]["prefix_steps"]
            )
            and saved["signature"] == prior_data
        )
    if signature != saved["signature"] and not migrate:
        raise ValueError(
            "Training recipe or data changed since the recovery checkpoint"
        )
    target = buffers(net, opt, ema)
    if target.keys() != saved["tensors"].keys():
        raise ValueError("Optimizer state layout changed")
    for key, dst in target.items():
        src = saved["tensors"][key]
        if (src.shape, src.dtype) != (dst.shape, dst.dtype):
            raise ValueError(f"Incompatible optimizer buffer {key}")
        dst.copy_(src)
    for p, master in zip(opt.params, opt.masters, strict=True):
        p.copy_(master)
    torch.cuda.set_rng_state(saved["rng"])
    return saved["step"], saved["ema_step"]


def activation_health(samples):
    """Per-step measurements from the 27 direct forward projections."""
    if not torch.isfinite(samples).all():
        raise FloatingPointError("Non-finite GeGLU range")
    peaks, usage, nz, lost = samples.unbind(dim=-1)
    return {
        "peak": float(peaks.max()),
        "block": int(peaks.amax(0).argmax()) + 1,
        "max_range_fraction": float(usage.max()),
        "over_range": int((usage > 1).sum()),
        "projections": peaks.numel(),
        "sampled_nonzero": int(nz.sum()),
        "zero_fraction": float(lost.sum() / nz.sum().clamp_min(1)),
    }


def interval_metrics(stats, args, step, positions, elapsed):
    """Summarize the same per-update objective as training, after the log sync."""
    from mlm_training_pipeline.fast_train import schedule as lr_factor

    loss, norm, word_sum, num_sum, nt, nm = stats.double().unbind(dim=1)
    # Equal weight per update, even when the number of masked targets varies.
    text = (word_sum / nt.clamp_min(1)).mean().item()
    numeric = (num_sum / nm.clamp_min(1)).mean().item()
    factor = lr_factor(step - 1, args)  # opt.prepare takes a zero-based index
    return {
        "train_loss": loss.mean().item(),
        "train_text": text,
        "train_numeric": numeric,
        "text_targets": int(nt.sum()),
        "numeric_targets": int(nm.sum()),
        "norm": norm.mean().item(),
        "max_norm": norm.max().item(),
        "max_loss": loss.max().item(),
        "clip_fraction": (norm > 1.0).double().mean().item(),
        "lr_muonh": args.muonh * factor,
        "lr_body": args.lr * factor,
        "lr_number": args.number_lr * factor,
        "updates": len(stats),
        "positions": positions,
        "ms_per_step": elapsed * 1000 / len(stats),
        "positions_per_second": positions / elapsed,
    }


def train(opts, data, schedule, cache, dev, dest, *, continuation=None, focus=None):
    from mlm_training_pipeline.annual_limits import balance
    from mlm_training_pipeline.fast_model import load
    from mlm_training_pipeline.fast_train import build_optimizers

    args, signature, original = annual_recipe(opts, schedule)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_float32_matmul_precision("high")
    net = load(args).train()
    watch = getattr(opts, "watch_scales", False)
    fp8 = getattr(args, "fp8_direct", False)
    if fp8:
        layers = net.modernbert.layers
        monitor = torch.empty((len(layers), 4), device="cuda")
        for j, layer in enumerate(layers):
            layer.mlp.Wo._fp8_stats = monitor[j]
    elif watch and args.direct_geglu:
        layers = net.modernbert.layers
        monitor = torch.empty((len(layers) - 1, 4), device="cuda")
        for j in range(len(layers) - 1):
            layers[j].mlp.Wo._geglu_stats = monitor[j]
    else:
        monitor = None
    opt, _ = build_optimizers(net, args)
    if fp8:
        assert len(opt.muonh) == 115 and not args.init and not args.random_init
        opt.muonh = [(p, master, moments, None) for p, master, moments, _ in opt.muonh]
        torch.cuda.empty_cache()
    ema = [p.clone() for p in opt.masters]
    val = dev_batches(dev, "cuda") if focus is None else None
    pools = {}
    initial = next(stages(data, opts.seed, opts.long_fraction))
    if focus is None:
        for width, batch in BATCH.items():
            if not initial.counts(width)[0]:
                continue
            pool = pools[batch] = BatchBuffer(width, "cuda")
            pool.gather(cache, calibration_starts(initial, width, args.seed))
    else:
        if not opts.resume or continuation is not None or not fp8:
            raise ValueError("Context migration requires an FP8 checkpoint")
        pools = focus.calibrate(initial, cache, args)
    # Activation lifetime is an execution choice, outside the recovery signature.
    fp8_tail = getattr(opts, "fp8_tail", 0)
    enabled = False
    if focus is not None and getattr(opts, "kernel_probe", False):
        from results.ettin_transition.kernel_gate import select_kernel

        enabled = select_kernel(net, opt, ema, pools, focus, dest)
    try:
        graphs = capture_steps(
            net,
            opt,
            args,
            pools,
            detailed=True,
            mode="fp8" if fp8 else "optimized",
            fp8_tail=fp8_tail,
        )
    except Exception:
        if enabled:
            from results.ettin_transition.kernel_gate import retry_reference

            retry_reference(dest)
        raise
    if fp8:
        assert sum("g" in getattr(m, "scales_x", {}) for m in net.modules()) == 112
        assert all(f is None for _, _, _, f in opt.muonh)
        print(
            "Captured FP8 projections=112 GeGLU dynamic=28 MuonH=115 BiRes=0"
            f" retained_segments={fp8_tail}",
            flush=True,
        )
    torch.manual_seed(args.seed + 123)
    recovery = dest / "resume.pt"
    step, ema_step = (
        restore(
            recovery,
            signature,
            net,
            opt,
            ema,
            original=original,
            prior_data=(
                focus.previous
                if focus is not None
                else continuation.previous
                if continuation is not None
                else None
            ),
        )
        if opts.resume
        else (0, 0)
    )
    start = time.monotonic()

    def log(**record):
        line = json.dumps(
            dict(step=step, seconds=time.monotonic() - start, **record), allow_nan=False
        )
        print(line, flush=True)
        with (dest / "training.jsonl").open("a") as f:
            print(line, file=f)

    recent = []
    positions = 0
    samples = []
    if opts.resume:
        log(
            resumed=True,
            local_2048_kernel=enabled,
            lr_body=args.lr,
            lr_number=args.number_lr,
            lr_muonh=args.muonh,
            direct_geglu=args.direct_geglu,
        )
    widened = torch.zeros((), device="cuda", dtype=torch.int32) if watch else None
    if focus is not None:
        # Graph warmup has been discarded and all checkpoint state restored.
        # Score the saved EMA before the first new opt.prepare or graph replay.
        if step == focus.cutoff:
            with opt.full_precision(ema):
                focus.validate(net, dest, log, 2015, step, baseline=True)
        stream = focus.stages
    else:
        stream = stages(data, opts.seed, opts.long_fraction)
    stop = 0
    for stage in stream:
        begin = stop
        if focus is not None:
            if stage.year == 2015:
                begin = focus.cutoff
            stop += schedule["stages"][stage.year - 2015]["steps"]
            batches = stage.batches
        elif stage.year == 2015 and continuation is not None:
            begin = schedule["repair"]["prefix_steps"]
            stop = schedule["stages"][0]["steps"]
            batches = continuation.batches
        else:
            stop += stage.summary()["steps"]
            batches = stage.batches
        if stop <= step:
            continue
        for i, offsets in enumerate(batches(), begin):
            if i < step:
                continue
            if step != i:
                raise RuntimeError("Non-contiguous update schedule")
            if not recent:
                interval_start = time.monotonic()
            pool = pools[len(offsets)]
            if focus is None:
                pool.gather(cache, offsets)
            else:
                focus.gather(pool, cache, offsets, i)
            positions += len(offsets) * pool.length
            if focus is not None:
                focus.start_timer(i)
            opt.prepare(i)
            graph, stats = graphs[len(offsets)]
            graph.replay()
            if focus is not None:
                focus.end_timer()
            recent.append(stats.clone())
            if monitor is not None:
                samples.append(monitor.clone())
            step = i + 1
            boundary = step == stop
            checkpoint = (
                boundary or step % args.eval_every == 0 or (fp8 and step == 1000)
            )
            validate = checkpoint or step % 1000 == 0 or step == 90200
            if checkpoint or step % 8 == 0:
                delta = step - ema_step
                torch._foreach_lerp_(
                    ema, opt.masters, max(delta / step, 1 - math.exp(-delta / args.ema))
                )
                ema_step = step
            changed = balance(net, opt, ema, step, args.steps)
            if watch and changed is not None:
                widened.add_(changed.gt(1).sum(dtype=torch.int32))
            if (
                validate
                or step == 10
                or step % args.log_every == 0
                or (focus is not None and step == focus.cutoff + 10)
            ):
                # One small transfer at the existing log boundary, never per step.
                records = torch.stack(recent).cpu()
                elapsed = time.monotonic() - interval_start
                if not torch.isfinite(records).all():
                    log(failure="Non-finite training loss, gradient or target count")
                    raise FloatingPointError("Non-finite training metrics")
                health = {} if focus is None else focus.interval(records)
                if watch:
                    try:
                        ranges = precision_health(net, opt)
                        if fp8:
                            if (
                                torch.stack(
                                    [state.audit[1] for _, _, state, _ in opt.muonh]
                                )
                                .ne(0)
                                .any()
                                .item()
                            ):
                                raise FloatingPointError(
                                    "Unexpected residual contribution"
                                )
                            health["fp8_direct"] = True
                        if samples:
                            health["geglu"] = activation_health(
                                torch.stack(samples).cpu()
                            )
                            samples.clear()
                    except FloatingPointError as error:
                        log(failure=str(error))
                        raise
                    ranges["scale_widenings"] = int(widened)
                    widened.zero_()
                    health["precision"] = ranges
                log(
                    year=stage.year,
                    **interval_metrics(records, args, step, positions, elapsed),
                    **health,
                )
                recent.clear()
                positions = 0
            if validate:
                with opt.full_precision(ema):
                    if focus is not None:
                        scores = focus.validate(net, dest, log, stage.year, step)
                    else:
                        scores = evaluate(net, val, args.eval_engine)
                        if not all(math.isfinite(v) for v in scores.values()):
                            log(failure="Non-finite validation metrics")
                            raise FloatingPointError("Non-finite validation metrics")
                        log(year=stage.year, historical_dev=scores)
                    if boundary:
                        save(
                            dest / f"through_{stage.year}.pt",
                            model_state_dict=net.state_dict(),
                            val_loss=scores["loss"],
                            global_step=step,
                            args=dict(vars(args), last_year=stage.year),
                            schedule=schedule,
                        )
            if checkpoint:
                save(
                    recovery,
                    signature=signature,
                    step=step,
                    ema_step=ema_step,
                    rng=torch.cuda.get_rng_state(),
                    tensors=buffers(net, opt, ema),
                )
        if step != stop:
            raise RuntimeError("Stage length mismatch")
    if step != args.steps:
        raise RuntimeError("Incomplete annual schedule")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("training_data/sec_corpus"))
    p.add_argument(
        "--holdout", type=Path, default=Path("training_data/fastsec/holdout.npz")
    )
    p.add_argument("--seed", type=int, default=2701)
    p.add_argument("--long-fraction", type=float, default=0.10)
    p.add_argument("--run", default="ettin_annual")
    p.add_argument(
        "--audit", action="store_true", help="Check complete window coverage on CPU"
    )
    p.add_argument(
        "--execute", action="store_true", help="Explicitly enable GPU training"
    )
    p.add_argument(
        "--watch-scales",
        action="store_true",
        help="Log training weight and momentum ranges at validation boundaries",
    )
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args(argv)
    if opts.resume and not opts.execute:
        p.error("--resume requires --execute")
    if not 0 <= opts.long_fraction <= 1:
        p.error("--long-fraction must be between 0 and 1")
    data = catalog(opts.data, opts.holdout)
    schedule = plan(opts, data)
    print(json.dumps(schedule, indent=2), flush=True)
    if not opts.execute:
        return
    if not torch.cuda.is_available():
        p.error("Training requires a CUDA GPU")
    dest = Path("runs") / opts.run
    if opts.resume:
        if not (dest / "resume.pt").exists():
            p.error("No recovery checkpoint")
    else:
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "plan.json").write_text(json.dumps(schedule, indent=2))
    with tempfile.TemporaryDirectory(dir=dest) as directory:
        cache = np.memmap(
            Path(directory) / "sec.bin",
            mode="w+",
            dtype=np.float32,
            shape=(schedule["totals"]["unique"],),
        )
        dev = fill_cache(opts.data, data, cache)
        cache.flush()
        train(opts, data, schedule, cache, dev, dest)


if __name__ == "__main__":
    main()
