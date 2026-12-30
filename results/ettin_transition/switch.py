"""One-shot handoff after the atomic 130k save. Run from a persistent host session."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

OLD = Path("runs/ettin_fp8")
NEW = Path("runs/ettin_context130")
OLD_MOD = "results.ettin_fp8_opt.resume_best"
MODULE = "mlm_training_pipeline.annual_focus"
CODE = Path("transition130/code").resolve()
TARGET = 130000
LOCK = Path("/tmp/ettin_gpu.lock")
HOME = Path.home()


def event(*parts):
    print(time.strftime("%F %T %Z"), *parts, flush=True)


def identity(pid):
    proc = Path("/proc") / str(pid)
    parts = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    if parts[-4:] != ["-m", OLD_MOD, "--train", "7"] or not (proc / "cwd").samefile(
        Path.cwd()
    ):
        raise RuntimeError("Different training job. Leaving it alone.")
    if not (proc / "fd/3").samefile(LOCK):
        raise RuntimeError("Expected GPU lock missing")


def get_saved():
    return torch.load(
        OLD / "resume.pt", map_location="cpu", mmap=True, weights_only=True
    )


def env(new):
    overlay = str(CODE) + os.pathsep if new else ""
    return dict(
        os.environ,
        PYTHONPATH=overlay + str(Path.cwd()),
        PYTHONDONTWRITEBYTECODE="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
    )


def check(pid):
    identity(pid)
    if NEW.exists() or (HOME / "loss").resolve() != HOME / "loss-fp8":
        raise RuntimeError("Existing destination or changed dashboard")
    if not (CODE / "mlm_training_pipeline/annual_focus.py").is_file():
        raise FileNotFoundError(CODE)
    subprocess.run(
        [sys.executable, "-P", "-u", "-m", MODULE],
        env=env(True),
        check=True,
        timeout=120,
    )
    prior = get_saved()
    assert prior["step"] == prior["ema_step"] and prior["step"] <= TARGET
    return prior["signature"], {
        k: (v.shape, v.dtype) for k, v in prior["tensors"].items()
    }


def wait_for_anchor(pid, expected, layout):
    seen = None
    while True:
        identity(pid)
        st = (OLD / "resume.pt").stat()
        if (st.st_ino, st.st_mtime_ns) != seen:
            seen = (st.st_ino, st.st_mtime_ns)
            saved = get_saved()
            step = saved["step"]
            event("Committed step", step)
            if not (
                step == saved["ema_step"] <= TARGET and saved["signature"] == expected
            ):
                raise RuntimeError("Unexpected checkpoint. Leaving training untouched")
            if {k: (v.shape, v.dtype) for k, v in saved["tensors"].items()} != layout:
                raise RuntimeError("Recovery tensor layout changed")
            if step == TARGET:
                NEW.mkdir()
                (NEW / "resume.pt").hardlink_to(OLD / "resume.pt")
                assert (NEW / "resume.pt").stat().st_ino == st.st_ino
                return
        time.sleep(1)


def dashboard():
    script = HOME / "loss-context130"
    script.write_text(
        '#!/bin/bash\nexec python3 "$HOME/fastsec/transition130/code/mlm_training_pipeline/annual_loss.py" --run-dir "$HOME/fastsec/runs/ettin_context130" "$@"\n'
    )
    script.chmod(0o755)
    subprocess.run([str(script), "--once"], timeout=12, check=True)
    link = HOME / ".loss-context130.tmp"
    link.symlink_to(script)
    if (HOME / "loss").resolve() == HOME / "loss-fp8":
        link.replace(HOME / "loss")


def launch(fd, new, tail=7):
    cmd = [sys.executable, "-P", "-u", "-m"]
    cmd += (
        [MODULE, "--execute", "--fp8-tail", str(tail)]
        if new
        else [OLD_MOD, "--train", "7"]
    )
    name = "annual_context130" if new else "annual_fp8"
    with Path(f"logs/{name}.log").open("ab") as out:
        proc = subprocess.Popen(
            cmd,
            env=env(new),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            start_new_session=True,
            pass_fds=(fd,),
        )
    event("Started", proc.pid, cmd)
    return proc


def confirm(proc):
    start = time.monotonic()
    path = NEW / "training.jsonl"
    while proc.poll() is None:
        if path.exists():
            for line in path.read_bytes().splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    continue
                row = json.loads(line)
                if row.get("context_train") and row["step"] > TARGET:
                    event("Training verified", row["step"])
                    return True
        if time.monotonic() - start > 600:
            event("Startup timeout")
            return False
        time.sleep(2)
    event("Trainer exited during startup", proc.returncode)
    return False


def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def supervise(pid, execute):
    # Bind the signal to this exact process, even if the PID is later reused.
    pidfd = os.pidfd_open(pid)
    expected, layout = check(pid)
    if not execute:
        event("Dry run OK", len(layout), "buffers")
        return
    wait_for_anchor(pid, expected, layout)
    with LOCK.open("a") as lock:
        identity(pid)
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        event("Stopped previous trainer after save. Waiting for GPU lock")
        fcntl.flock(lock, fcntl.LOCK_EX)
        confirmed = False
        proc = None
        try:
            for tail in (7, 3):
                proc = launch(lock.fileno(), True, tail)
                confirmed = confirm(proc)
                if confirmed:
                    try:
                        dashboard()
                    except Exception:
                        traceback.print_exc()
                    break
                stop(proc)
                log = Path("logs/annual_context130.log")
                with log.open("rb") as f:
                    f.seek(max(0, log.stat().st_size - 4096))
                    if b"out of memory" not in f.read().lower():
                        break
        except Exception:
            traceback.print_exc()
        finally:
            if not confirmed:
                stop(proc)
                event("Falling back to previous code from intact 130k checkpoint")
                proc = launch(lock.fileno(), False)
        # The new process holds the inherited GPU lock independently of this session.
        event("Trainer finished", proc.wait())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    supervise(args.pid, args.execute)
