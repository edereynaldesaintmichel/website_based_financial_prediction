"""Optional isolated attention benchmark at the migration checkpoint."""

import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import torch

PROBE = Path("transition130/test_kernel")
LOG = Path("logs/kernel130.log")


@torch.no_grad()
def sample(net, pool, path):
    """Collect one real local-attention input on the calibration training batch."""
    from mlm_training_pipeline import fast_model
    from mlm_training_pipeline.fast_data import corrupt

    ids, values = pool.get(pool.start)
    original = fast_model._attention

    def capture(q, k, v, window, extra, tuned=False):
        if window == 64 and not path.exists():
            assert q.shape == (8, 2048, 28, 64) and q.dtype == torch.bfloat16
            torch.save(tuple(t.contiguous().clone() for t in (q, k, v)), path)
        return original(q, k, v, window, extra, tuned)

    was_training = net.training
    net.eval()
    try:
        with (
            torch.random.fork_rng(devices=[0]),
            patch.object(fast_model, "_attention", capture),
            torch.autocast("cuda", torch.bfloat16, cache_enabled=False),
        ):
            batch = corrupt(ids, values, pool.pos, pool.active, hide=pool.args.hide)
            fast_model.encode(net, *batch[:3], "flash")
    finally:
        net.train(was_training)
    if not path.exists():
        raise RuntimeError("No local-attention sample was captured")


def run_probe(net, opt, ema, pools, focus, dest):
    from mlm_training_pipeline.annual_validation import score

    # The nominal CPU recipe and signatures were checked before entering training.
    saved = torch.load(
        dest / "resume.pt", mmap=True, map_location="cpu", weights_only=True
    )
    assert (
        saved["step"] == saved["ema_step"] == focus.cutoff
        and saved["signature"] == focus.previous
    )
    for i, avg in enumerate(ema):
        src = saved["tensors"][f"ema.{i}"]
        assert src.shape == avg.shape and src.dtype == avg.dtype
        avg.copy_(src)
    del saved
    with tempfile.TemporaryDirectory(dir=dest) as d:
        path = Path(d) / "qkv.pt"
        with opt.full_precision(ema):
            before = score(net, focus.packs)
            (dest / "before_kernel.json").write_text(
                json.dumps(before, allow_nan=False, indent=2)
            )
            print("EMA baseline before kernel test", before, flush=True)
            sample(net, pools[8], path)
        torch.cuda.empty_cache()
        cmd = [
            "timeout",
            "--kill-after=1s",
            "52s",
            sys.executable,
            "-P",
            "-u",
            "-m",
            "results.ettin_kernel130.bench",
            "--execute",
            "--sample",
            str(path),
            "--output",
            str(dest / "kernel.json"),
        ]
        with LOG.open("a") as log:
            result = subprocess.run(cmd, stdout=log, stderr=log, timeout=55)
        if result.returncode:
            print(
                "Kernel not accepted. Keeping PyTorch FlashAttention.",
                result.returncode,
                flush=True,
            )
            return False
        decision = json.loads((dest / "kernel.json").read_text())
        return (
            decision.get("approved") is True
            and decision.get("sample_used") is True
            and all(
                decision["cases"][key]["approved"] is True
                for key in ("synthetic", "ema")
            )
        )


def select_kernel(net, opt, ema, pools, focus, dest):
    """Consider the candidate once. Failures leave ordinary attention enabled."""
    if not PROBE.is_file() or os.getenv("SEC_REFERENCE_ATTENTION"):
        return False
    try:
        choice = dest / "kernel_selected.json"
        if not choice.exists():
            start = time.monotonic()
            ok = run_probe(net, opt, ema, pools, focus, dest)
            choice.write_text(
                json.dumps({"approved": ok, "seconds": time.monotonic() - start})
            )
        if json.loads(choice.read_text()).get("approved") is True:
            from results.ettin_kernel130.local2048 import install

            install()
            print("Enabled qualified 2048 local attention backward", flush=True)
            return True
    except Exception:  # noqa: BLE001 -- an optional benchmark must not block training
        traceback.print_exc()
    return False


def retry_reference(dest):
    """Replace this process once, retaining its PID, supervisor and GPU lock."""
    traceback.print_exc()
    (dest / "kernel_selected.json").write_text(
        json.dumps({"approved": False, "capture_failed": True})
    )
    os.environ["SEC_REFERENCE_ATTENTION"] = "1"
    os.execv(sys.executable, sys.orig_argv)
