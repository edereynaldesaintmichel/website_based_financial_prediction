"""Single-GPU time-to-loss experiments on financial MLM. See FAST_PRETRAIN.md."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from mlm_training_pipeline.fast_data import Pool, evaluation, training_batch
from mlm_training_pipeline.fast_model import load, objective, totals


def metrics(stats):
    text, mag, nt, nm = stats.detach().double().cpu().tolist()
    return {
        "loss": text / nt + mag / nm,
        "text": text / nt,
        "mag": mag / nm,
        "nt": int(nt),
        "nm": int(nm),
    }


@torch.no_grad()
def evaluate(net, batches, engine="flash"):
    net.eval()
    with torch.autocast("cuda", torch.bfloat16):
        sums = torch.stack([totals(net, b, engine) for b in batches]).double().sum(0)
    net.train()
    return metrics(sums)


def check(net, batch, engine):
    # Compare full objective and all parameter gradients before performance measurements.
    grads = []
    for name in ("dense", engine):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            stats = totals(net, batch, name)
        objective(stats).backward()
        g = torch.cat(
            [p.grad.detach().float().flatten() for p in net.parameters() if p.grad is not None]
        )
        grads.append(g)
        print(name, metrics(stats), g.norm().item(), flush=True)
    cosine = torch.nn.functional.cosine_similarity(*grads, dim=0).item()
    print("Gradient cosine", cosine, flush=True)
    net.zero_grad(set_to_none=True)
    if engine in (
        "fp8",
        "fp8x",
        "fp8x-fused",
        "fp8x-max",
        "nv4-backward",
        "nv4",
        "nv4-tuned",
        "nv4-fused",
    ):
        # Calibrate training on its own first batch, independent of this dev check.
        key = "scales" if engine == "fp8" else "scales_x"
        for layer in net.modules():
            scales = getattr(layer, key, None)
            if isinstance(scales, dict):
                scales.clear()
    if not cosine > 0.99:
        message = f"{engine} gradient cosine {cosine:.6f} failed dense parity (> 0.99)."
        if engine in (
            "fp8",
            "fp8x",
            "fp8x-fused",
            "fp8x-max",
            "nv4-backward",
            "nv4",
            "nv4-tuned",
            "nv4-fused",
        ):
            message += (
                " FP8 training is approximate. For its per-batch gradient comparisons run "
                "python -m mlm_training_pipeline.ettin_gradients."
            )
        raise AssertionError(message)


def param_groups(net, args, exclude=()):
    groups = {}
    for n, p in net.named_parameters():
        if not p.requires_grad or id(p) in exclude:
            continue
        key = "ptr" if n.startswith("pointer.") else "num" if n.startswith("number_") else "body"
        groups.setdefault(key, []).append(p)
    lr = {"ptr": args.ptr_lr, "num": args.number_lr, "body": args.lr}
    return [{"params": v, "lr": lr[k], "peak": lr[k]} for k, v in groups.items()]


def matrix_layout(net, *, match_number_head):
    """Map trainable projection weights to MuonH depth, channel role and head size.

    The tied token decoder and the magnitude lookup table are embeddings. Neither
    is a matrix-optimizer target. Frozen weights never get optimizer state.
    """
    layers = net.modernbert.layers
    layout = {}
    for idx, block in enumerate(layers):
        for name, p in block.named_parameters():
            if p.requires_grad and p.ndim == 2:
                layout[p] = (
                    idx / max(1, len(layers) - 1),
                    name.removesuffix(".weight"),
                    block.attn.head_dim,
                )
    if match_number_head:
        for name in ("gate_proj", "val_proj", "decoder"):
            p = getattr(net.number_head, name).weight
            if p.requires_grad:
                layout[p] = (1.0, f"number_head.{name}", 0)
    return layout


def build_optimizers(net, a):
    """Share one matrix selection across PyTorch Muon and the captured optimizers."""
    active = a.muon or a.anvil or a.muonh
    layout = matrix_layout(
        net, match_number_head=bool(active) and a.number_head_optimizer == "match"
    )
    matrices = list(layout)
    if a.fast_adam:
        from mlm_training_pipeline.fast_adam import FastAdamW

        if a.muonh and not matrices:
            raise ValueError("--muonh requires at least one trainable matrix")
        opt = FastAdamW(
            param_groups(net, a),
            matrices,
            a.beta2,
            (schedule(i, a) for i in range(a.steps)),
            muon=a.muon,
            muonh=a.muonh,
            quick_muonh=a.quick_muonh,
            muonh_momentum=getattr(a, "muonh_momentum", "standard"),
            layout=layout,
            seed=a.seed,
            ns_steps=a.ns_steps,
            anvil=a.anvil,
            fast_polar=a.fast_polar,
        )
        return opt, None

    groups = param_groups(net, a, {id(p) for p in matrices} if a.muon else ())
    opt = torch.optim.AdamW(
        groups, weight_decay=0.01, betas=(0.9, a.beta2), fused=a.engine != "dense"
    )
    muon = None
    if a.muon and matrices:
        muon = torch.optim.Muon(
            matrices,
            lr=a.muon,
            weight_decay=0.01,
            adjust_lr_fn="match_rms_adamw",
            ns_steps=a.ns_steps,
        )
    return opt, muon


def schedule(i, a):
    if i < a.warmup:
        return (i + 1) / a.warmup
    if a.decay == 0:
        return 1.0
    fraction = max(0, 1 - (a.steps - i) / (a.steps * a.decay))
    return 0.1 + 0.9 * math.cos(math.pi / 2 * fraction) ** 2


def _save_checkpoints(net, args, dest, step, loss, best):
    """Save the evaluated weights inside the same FP32/EMA validation context."""
    names = []
    if step and args.save and loss < best:
        names.append("best")
    if step and getattr(args, "save_last", False) and step == args.steps:
        names.append("last")
    if names:
        checkpoint = {
            "model_state_dict": net.state_dict(),
            "val_loss": loss,
            "global_step": step,
            "args": vars(args),
        }
        for name in names:
            tmp = dest / f"{name}.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(dest / f"{name}.pt")


def train(a):
    begin = time.perf_counter()
    torch.set_num_threads(3)
    torch.manual_seed(a.seed)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_float32_matmul_precision("high")
    dest = Path("runs") / a.run
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "config.json").write_text(json.dumps(vars(a), indent=2))
    print(vars(a), flush=True)
    log = (dest / "log.jsonl").open("w")

    def report(**kw):
        line = json.dumps(kw)
        print(line, flush=True)
        print(line, file=log, flush=True)

    z = np.load(a.holdout)
    val = evaluation(z, a.split)
    probes = (
        {k: evaluation(np.load(f"data/{k}_val.npz"), a.split) for k in ("wiki", "edu")}
        if a.general
        else {}
    )
    net = load(a)
    if a.random_init:
        report(initial_sha256=net.initial_sha256)
    if a.freeze:
        if not 0 <= a.freeze <= len(net.modernbert.layers):
            raise ValueError("Invalid number of frozen blocks")
        net.modernbert.embeddings.requires_grad_(False)
        net.number_embedder.requires_grad_(False)
        for block in net.modernbert.layers[: a.freeze]:
            block.requires_grad_(False)
    print("Trainable parameters", sum(p.numel() for p in net.parameters() if p.requires_grad))

    def score():
        scores = evaluate(net, val, a.eval_engine)
        scores.update({k: evaluate(net, b, a.eval_engine) for k, b in probes.items()})
        return scores

    if a.check:
        check(net, val[0], "flash" if a.engine == "dense" else a.engine)
    if not a.steps:
        report(step=0, **score())
        return
    if (Path(a.data) / "manifest.parquet").is_file():
        from mlm_training_pipeline.fast_packed import PackedPool

        pool = PackedPool(
            a.data,
            z,
            a.length,
            replay=a.replay,
            fraction=a.fraction,
            first=a.first_year,
            last=a.last_year,
        )
    else:
        pool = Pool(a.data, z, a.length, replay=a.replay, fraction=a.fraction)
    starts = pool.offsets_for(a.seed, a.batch, a.steps + 8, tile=a.tile)
    opt, muon = build_optimizers(net, a)
    params = opt.masters if a.fast_adam else [p for p in net.parameters() if p.requires_grad]
    if a.muonh:
        from mlm_training_pipeline import fast_teleport

    average = [p.detach().clone() for p in params] if a.ema else []
    best = float("inf")

    @torch.no_grad()
    def score_and_save(step, seconds):
        nonlocal best
        scores = score()
        report(step=step, seconds=seconds, wall=time.perf_counter() - begin, **scores)
        if not math.isfinite(scores["loss"]):
            raise ValueError("Validation diverged")
        _save_checkpoints(net, a, dest, step, scores["loss"], best)
        best = min(best, scores["loss"])

    @torch.no_grad()
    def validate(step, seconds):
        if a.fast_adam:
            with opt.full_precision(average):
                score_and_save(step, seconds)
            return
        if average:
            # Preserve the parameter storage addresses captured by the CUDA graph.
            live = [p.detach().clone() for p in params]
            torch._foreach_copy_(params, average)
        score_and_save(step, seconds)
        if average:
            torch._foreach_copy_(params, live)

    validate(0, 0.0)
    offset = starts[0].clone()
    active_count = None
    if a.end_rate:
        # Fixed graph dimensions, gradually decrease the active subset in cooldown.
        f = np.linspace(0, 1, a.steps)
        rates = np.interp(f, [1 - a.decay, 1], [a.rate, a.end_rate])
        counts = torch.tensor(
            np.rint(rates * (a.length - 1)), device=offset.device, dtype=torch.int32
        )
        active_count = counts[0].clone()

    def fb():
        net.zero_grad(set_to_none=True)
        pack = training_batch(pool, offset, a.rate, a.hide, active_count)
        with torch.autocast("cuda", torch.bfloat16):
            stats = totals(net, pack, a.engine)
            loss = (
                objective(stats)
                if a.mag_weight == 1
                else stats[0] / stats[2].clamp_min(1)
                + a.mag_weight * stats[1] / stats[3].clamp_min(1)
            )
        loss.backward()
        norm = (
            opt.step() if a.fast_adam else torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        )
        return torch.stack([loss.detach(), norm])

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    graph = None
    if a.graph:
        # FastAdamW also captures the update. Its zero warmup coefficients
        # prevent any change to weights or moments before the first replay.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fb()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            recorded = fb()
    torch.manual_seed(a.seed + 123)
    seconds = 0.0
    recent = []
    last = 0
    ema_step = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(a.steps):
        if a.fast_adam:
            opt.prepare(i)
        else:
            for group in opt.param_groups:
                group["lr"] = group["peak"] * schedule(i, a)
        offset.copy_(starts[i])
        if active_count is not None:
            active_count.copy_(counts[i])
        if graph is not None:
            graph.replay()
            out = recorded
        else:
            out = fb()
        if not a.fast_adam:
            opt.step()
        if muon is not None:
            muon.param_groups[0]["lr"] = a.muon * schedule(i, a)
            muon.step()
        recent.append(out.clone())
        step = i + 1
        ev = step % a.eval_every == 0 or step == a.steps
        if average and (step % 8 == 0 or ev):
            delta = step - ema_step
            ema_step = step
            with torch.no_grad():
                torch._foreach_lerp_(
                    average, params, max(delta / step, 1 - math.exp(-delta / a.ema))
                )
        if a.muonh:
            fast_teleport.apply(
                net, opt, average, step, a.steps, policy=getattr(a, "teleport", "standard")
            )
        if step == 10 or step % a.log_every == 0 or ev:
            if a.muonh:
                audit = torch.stack([s.audit for _, _, s, _ in opt.muonh])
                ratio = audit[:, 1] / audit[:, 2].clamp_min(1e-12)
                print(
                    "BiRes/direct norm ratio min, mean, max and mean calibration",
                    torch.stack(
                        [ratio.min(), ratio.mean(), ratio.max(), audit[:, 0].mean()]
                    ).tolist(),
                    flush=True,
                )
            loss, norm = torch.stack(recent).mean(0).tolist()
            torch.cuda.synchronize()
            dt = time.perf_counter() - start
            seconds += dt
            rate = (step - last) * a.batch * a.length / dt
            report(
                train_step=step,
                seconds=seconds,
                tps=round(rate),
                train_loss=loss,
                norm=norm,
                gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            if not math.isfinite(loss + norm):
                raise ValueError("Training diverged")
            last = step
            recent = []
            if ev:
                validate(step, seconds)
            torch.cuda.synchronize()
            start = time.perf_counter()


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="base")
    p.add_argument(
        "--random-init", action="store_true", help="Use random model weights with --init ''"
    )
    p.add_argument(
        "--init", default="data/full_model.pt", help="Pass empty string for original pretrained MLM"
    )
    p.add_argument("--data", default="data/train.npz")
    p.add_argument(
        "--first-year",
        type=int,
        default=1993,
        help="First eligible filing year for the SEC parquet reader",
    )
    p.add_argument(
        "--last-year",
        type=int,
        default=2024,
        help="Last eligible filing year for the SEC parquet reader",
    )
    p.add_argument("--replay")
    p.add_argument("--fraction", type=float, default=0.0)
    p.add_argument("--freeze", type=int, default=0)
    p.add_argument("--holdout", default="data/holdout.npz")
    p.add_argument(
        "--engine",
        choices=[
            "dense",
            "sparse",
            "flash",
            "triton",
            "fused",
            "fp8",
            "fp8x",
            "fp8x-fused",
            "fp8x-max",
            "nv4-backward",
            "nv4",
            "nv4-tuned",
            "nv4-fused",
        ],
        default="flash",
    )
    p.add_argument("--eval-engine", choices=["sparse", "flash"], default="flash")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument(
        "--fast-adam",
        action="store_true",
        help="Capture clipping and FP32 AdamW with BF16 encoder weight refresh",
    )
    p.add_argument(
        "--number-head-optimizer",
        choices=("match", "adamw"),
        default="match",
        help=(
            "Use the encoder matrix optimizer and its LR on the three numeric head weights. "
            "Choose adamw for the historical --number-lr behavior."
        ),
    )
    p.add_argument(
        "--fast-polar",
        action="store_true",
        help="Use CUDA 13 BF16 matmuls for Muon, ANVIL or MuonH matrix updates",
    )
    p.add_argument(
        "--anvil",
        type=float,
        default=0.0,
        help="Use the experimental four-step ANVIL matrix update at this peak learning rate",
    )
    p.add_argument(
        "--quick-muonh",
        choices=(
            "full",
            "fused",
            "sym",
            "tile",
            "compact16",
            "fp8full",
            "global8",
            "stack8",
            "stack9",
            "stack9-fp32",
            "rapid64",
            "sprint64",
            "cross256",
        ),
        default="full",
        help="Choose a fused MuonH backend. See OPTIMIZER.md for precision and geometry changes",
    )
    p.add_argument(
        "--muonh",
        type=float,
        default=0.0,
        help="Use the single-GPU MuonH/BiRes adaptation of nanoGPT PR #458 at this peak rate",
    )
    p.add_argument(
        "--muonh-momentum",
        choices=("standard", "single", "dual", "early", "late", "smooth"),
        default="standard",
        help="Use the default two-regime MuonH schedule, a fixed regime or a different transition",
    )
    p.add_argument(
        "--teleport",
        choices=("standard", "off", "gentle"),
        default="standard",
        help="Set the strength of the periodic V/O and GeGLU channel balancing in MuonH",
    )
    for k, v in {
        "batch": 8,
        "length": 1024,
        "steps": 400,
        "eval_every": 100,
        "log_every": 50,
        "seed": 2701,
        "warmup": 40,
        "lr": 5e-5,
        "number_lr": 2e-4,
        "ptr_lr": 8e-4,
        "rate": 0.15,
        "end_rate": 0.0,
        "hide": 0.8,
        "beta2": 0.999,
        "decay": 0.3,
        "ema": 0,
        "muon": 0.0,
        "ns_steps": 5,
        "mag_weight": 1.0,
    }.items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    for k in ["pointer", "graph", "check", "save", "general", "tile"]:
        p.add_argument("--" + k, action="store_true")
    p.add_argument(
        "--save-last",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Save the final evaluated weights as last.pt independently of --save",
    )
    a = p.parse_args(argv)
    if a.engine == "dense" and (a.graph or a.pointer):
        p.error("dense is for eager reference runs")
    if a.fast_adam and a.engine == "dense":
        p.error("--fast-adam requires the sparse training heads")
    if a.anvil and (not a.fast_adam or a.muon or a.anvil < 0):
        p.error("--anvil requires a positive rate and --fast-adam without --muon")
    if a.muonh and (
        not a.fast_adam
        or not a.fast_polar
        or a.muon
        or a.anvil
        or a.muonh < 0
        or not math.isfinite(a.muonh)
    ):
        p.error(
            "--muonh requires a positive rate, --fast-adam and --fast-polar without --muon or --anvil"
        )
    # Omit standard options in the config to preserve historical comparisons.
    for setting in ("muonh_momentum", "teleport"):
        if getattr(a, setting) == "standard":
            delattr(a, setting)
        elif not a.muonh:
            p.error("--" + setting.replace("_", "-") + " requires --muonh")
    if a.quick_muonh != "full" and not a.muonh:
        p.error("--quick-muonh requires --muonh")
    if a.quick_muonh in ("stack8", "stack9", "stack9-fp32") and a.ns_steps != 5:
        p.error("Stack8 and Stack9 are calibrated only for the five-step MuonH reference")
    if a.muonh and not 1 <= a.ns_steps < 100:
        p.error("--muonh requires 1 to 99 polar iterations")
    if a.fast_polar and not (a.fast_adam and (a.muon or a.anvil or a.muonh)):
        p.error("--fast-polar requires --fast-adam with --muon, --muonh or --anvil")
    if a.random_init and a.init:
        p.error("Pass --init '' to use --random-init without a checkpoint")
    if a.check and a.pointer:
        p.error("The dense reference has no pointer")
    if a.split == "test" and a.steps:
        p.error("Use --steps 0 for test, after selecting a checkpoint on dev")
    if not 0 < a.rate <= 1 or not 0 <= a.end_rate <= a.rate or not 0 <= a.hide <= 0.9:
        p.error("Invalid masking configuration")
    if a.end_rate and not 0 < a.decay <= 1:
        p.error("A decreasing mask rate requires a cooldown")
    if (
        a.batch < 1
        or a.length < 3
        or a.length > 8192
        or round((a.end_rate or a.rate) * (a.length - 1)) < 1
    ):
        p.error("Invalid batch dimensions or no targets")
    if min(a.log_every, a.eval_every) < 1 or min(a.steps, a.ema, a.warmup) < 0:
        p.error("Invalid step counts")
    return a


if __name__ == "__main__":
    train(parse_args())
