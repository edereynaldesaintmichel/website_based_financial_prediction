"""Run under the caller's exclusive GPU lock and a 52-second external timeout."""

import argparse
import json
import math
import os
import signal
import statistics
import time
from pathlib import Path

START = time.monotonic()
LIMITS = {
    "relative_l2": 3e-4,
    "edge_relative_l2": 1e-3,
    "peak_relative_error": 0.016,
    "min_time_reduction": 0.10,
    "min_wins": 7,
}
ROUNDS = 9
REPEATS = 16


def accepted(case):
    if not (
        case["forward_exact"] and case["replay_exact"]
        and case["candidate_peak_bytes"] <= case["baseline_peak_bytes"]
        and case["wins"] >= LIMITS["min_wins"]
        and case["time_reduction"] >= LIMITS["min_time_reduction"]
    ):
        return False
    for name in ("dq", "dk", "dv"):
        for metric in ("relative_l2", "edge_relative_l2", "peak_relative_error"):
            value = case[name][metric]
            if not 0 <= value <= LIMITS[metric]:
                return False
    return True


def errors(reference, candidate):
    import torch

    a, b = reference.float(), candidate.float()
    diff = b - a
    left = diff[:, :64].norm() / a[:, :64].norm()
    right = diff[:, -64:].norm() / a[:, -64:].norm()
    values = torch.stack([
        diff.norm() / a.norm(),
        torch.maximum(left, right),
        diff.abs().amax() / a.abs().amax(),
        diff.abs().amax(),
        (a != b).float().mean(),
    ]).tolist()
    if not all(math.isfinite(x) for x in values):
        raise FloatingPointError("Invalid reference or nonfinite attention gradient")
    return dict(zip(
        ("relative_l2", "edge_relative_l2", "peak_relative_error", "abs_max", "mismatch_fraction"),
        values, strict=True,
    ))


def measure(fn, stream):
    """Peak incremental allocation of eager backward and warmed captured replay."""
    import torch

    for _ in range(3):
        fn()
    stream.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    eager = fn()
    stream.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        static = fn()
    graph.replay()
    stream.synchronize()
    return graph, static, eager, peak


def latency(graph):
    import torch

    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(REPEATS):
        graph.replay()
    stop.record()
    stop.synchronize()
    result = 1000 * start.elapsed_time(stop) / REPEATS
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Invalid CUDA event timing")
    return result


def run_case(qkv, stream):
    import torch
    from mlm_training_pipeline import fast_model
    from results.ettin_kernel130.local2048 import SHAPE, supports

    device = torch.device("cuda", torch.cuda.current_device())
    if not supports(*qkv, 64, 0, True, device):
        raise ValueError("Expected a contiguous CUDA BF16 Q/K/V tuple, shape (8,2048,28,64)")
    qkv = tuple(x.detach().requires_grad_(True) for x in qkv)
    g = torch.randn(SHAPE, device=device, dtype=torch.bfloat16)
    y0 = fast_model._attention(*qkv, 64, 0, False)
    y1 = fast_model._attention(*qkv, 64, 0, True)
    if not torch.isfinite(y0).all().item() or not torch.equal(y0, y1):
        raise RuntimeError("Unexpected forward result")
    # Match the trainer's autograd dispatch and CUDA graph scheduling.
    def backward(y):
        return torch.autograd.grad(y, qkv, g, retain_graph=True)

    base, ref, _, base_bytes = measure(lambda: backward(y0), stream)
    new, actual, eager, new_bytes = measure(lambda: backward(y1), stream)
    if not getattr(y1.grad_fn, "used_2048", False):
        raise RuntimeError("Candidate unexpectedly fell back to ATen")
    replay = all(torch.equal(a, b) for a, b in zip(actual, eager, strict=True))
    result = {
        name: errors(a, b)
        for name, a, b in zip(("dq", "dk", "dv"), ref, actual, strict=True)
    }
    # Change the input gradient to catch accidental stale CUDA graph reads.
    g.normal_()
    base.replay()
    new.replay()
    updated = backward(y1)
    replay &= all(torch.equal(a, b) for a, b in zip(actual, updated, strict=True))
    for name, a, b in zip(("dq", "dk", "dv"), ref, actual, strict=True):
        for metric, value in errors(a, b).items():
            result[name][metric] = max(result[name][metric], value)
    for _ in range(8):
        base.replay()
        new.replay()
    timings = [[], []]
    graphs = (base, new)
    for n in range(ROUNDS):
        for index in ((0, 1) if n % 2 == 0 else (1, 0)):
            timings[index].append(latency(graphs[index]))
    ref_us, new_us = map(statistics.median, timings)
    result.update(
        forward_exact=True, replay_exact=replay,
        baseline_peak_bytes=base_bytes, candidate_peak_bytes=new_bytes,
        baseline_us=ref_us, candidate_us=new_us, time_reduction=1 - new_us / ref_us,
        wins=sum(b < a for a, b in zip(*timings, strict=True)),
        baseline_rounds_us=timings[0], candidate_rounds_us=timings[1],
    )
    result["approved"] = accepted(result)
    return result


def run(cli):
    import torch
    from results.ettin_kernel130.local2048 import SHAPE, install

    torch.set_num_threads(2)
    torch.manual_seed(1302048)
    install()
    cases = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cases["synthetic"] = run_case(
            tuple(torch.randn(SHAPE, device="cuda", dtype=torch.bfloat16) for _ in range(3)),
            stream,
        )
        if cli.sample is not None and cli.sample.exists():
            qkv = torch.load(cli.sample, map_location="cuda", weights_only=True)
            if not isinstance(qkv, tuple) or len(qkv) != 3:
                raise ValueError("Malformed Q/K/V sample")
            cases["ema"] = run_case(qkv, stream)
    stream.synchronize()
    ok = all(case["approved"] for case in cases.values())
    return dict(
        approved=ok, recommended=ok, cases=cases, shape=SHAPE, window=64,
        sample_used="ema" in cases, limits=LIMITS, gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), repetitions=REPEATS,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--output", type=Path)
    cli = parser.parse_args()
    if not cli.execute:
        print(json.dumps({"approved": False, "recommended": False, "dry_run": True}))
        return 0
    if cli.output and cli.sample and cli.output.resolve() == cli.sample.resolve():
        parser.error("Refusing to overwrite the sample")

    def timeout(*_):
        raise TimeoutError("Kernel benchmark exceeded 45 s")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(45)
    try:
        result = run(cli)
    except Exception as exc:
        result = dict(approved=False, recommended=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        signal.alarm(0)
    result["elapsed_s"] = time.monotonic() - START
    payload = json.dumps(result, allow_nan=False, sort_keys=True)
    if cli.output:
        tmp = cli.output.with_name(f"{cli.output.name}.{os.getpid()}.tmp")
        with tmp.open("x") as f:
            print(payload, file=f)
        tmp.replace(cli.output)
    print(payload, flush=True)
    return 0 if result["approved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
