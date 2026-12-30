#!/usr/bin/env python3
"""Read-only terminal view of annual pretraining. No training imports or GPU access."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from itertools import accumulate
from pathlib import Path


def read_rows(path):
    """Ignore a partial final line and discard superseded rows after a restart."""
    train, dev = [], []
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            step = row["step"]
            if row.get("resumed"):
                for series in (dev, train):
                    while series and series[-1]["step"] > step:
                        series.pop()
                if train:
                    train[-1] = {**train[-1], "restoring": True}
                    train[-1].pop("failure", None)
            elif "failure" in row and train:
                train[-1]["failure"] = row["failure"]
            elif "train_loss" in row:
                for series in (dev, train):
                    while series and series[-1]["step"] >= step:
                        series.pop()
                train.append(row)
            elif "context_dev" in row:
                while dev and dev[-1]["step"] >= step:
                    dev.pop()
                dev.append(row)
            elif "historical_dev" in row:
                dev.append(row)
    return train, dev


def value(x):
    return f"{x:.5f}" if x is not None else "-"


def table(rows, validation):
    split = validation or any("train_text" in row for row in rows)
    columns = ["Step", "Through"]
    if split:
        columns.extend(["Text", "Numeric"])
    columns.append("Combined")
    if not validation:
        columns.append("Grad norm")
    lines = [f"{columns[0]:>10}" + "".join(f"{c:>11}" for c in columns[1:])]
    for row in rows:
        if validation:
            stats = row["historical_dev"]
            vals = [stats["text"], stats["mag"], stats["loss"]]
        else:
            vals = [row["train_loss"], row["norm"]]
            if split:
                vals[:0] = [row.get("train_text"), row.get("train_numeric")]
        lines.append(
            f"{row['step']:>10,}{row['year']:>11}"
            + "".join(f"{value(x):>11}" for x in vals)
        )
    return lines


def seconds_per_step(train):
    # Estimate from recent elapsed times within the same process. This includes
    # validation and save overhead when they fall within the window.
    end = train[-1]
    start = end
    for row in reversed(train[-101:-1]):
        if row["seconds"] >= start["seconds"]:
            break
        start = row
    if start is not end:
        return (end["seconds"] - start["seconds"]) / (end["step"] - start["step"])
    if "ms_per_step" in end:
        return end["ms_per_step"] / 1000
    return end["seconds"] / end["step"]


def duration(seconds):
    minutes = max(1, round(seconds / 60))
    hours, minutes = divmod(minutes, 60)
    if hours >= 24:
        return f"{hours // 24}d {hours % 24}h"
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


def gpu_status():
    """Query the card on the host, independently of the training process."""
    try:
        row = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--format=csv,noheader,nounits",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        util, used, total, temp, power = (float(x) for x in row.strip().split(","))
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    return (
        f"GPU {util:.0f}%   VRAM {used / 1024:.1f}/{total / 1024:.1f} GiB"
        f"   {temp:.0f} C   {power:.0f} W"
    )


def health_lines(row, dev):
    lines = []
    warnings = []
    if "max_norm" in row:
        lines.append(
            f"Health | Last {row['updates']} steps   Peak loss {row['max_loss']:.4f}"
            f"   Grad norm mean {row['norm']:.2f}   max {row['max_norm']:.2f}"
        )
    if "geglu" in row:
        a = row["geglu"]
        precision = "FP8" if row.get("fp8_direct") else "FP4"
        lines.extend(
            [
                (
                    f"GeGLU peak {a['peak']:,.1f} (block {a['block']})"
                    f"   Max range used {a['max_range_fraction']:.1%}"
                ),
                (
                    f"{precision} over range {a['over_range']:,}/{a['projections']:,} projections"
                    f"   Sampled nonzeros → zero {a['zero_fraction']:.2%}"
                ),
            ]
        )
        if a["over_range"]:
            warnings.append(f"GeGLU exceeded the {precision} range")
    if "precision" in row:
        p = row["precision"]
        lines.append(
            f"FP8 weights {p['weight_e4m3_max']:.1f}/448"
            f"   FP16 momentum {p['fp16_momentum_max']:.1f}/65504"
            f"   Scales widened {p['scale_widenings']}"
        )
        if p["at_limit"]:
            warnings.append("Weight or momentum at limit")
    if len(dev) >= 2 and "historical_dev" in dev[-1]:

        def loss(r):
            return r["historical_dev"]["loss"]

        best = min(dev, key=loss)
        delta = loss(dev[-1]) - loss(dev[-2])
        lines.append(
            f"Validation change {delta:+.5f}   Best {loss(best):.5f} at {best['step']:,}"
        )
        if len(dev) >= 3 and loss(dev[-1]) > loss(dev[-2]) > loss(dev[-3]):
            warnings.append("Validation loss rose twice in a row")
    if warnings:
        lines.append("WARNING   " + " | ".join(warnings))
    return lines


def health_table(train, count):
    rows = [r for r in train if "geglu" in r and "precision" in r]
    if not rows:
        return ["Waiting for the first precision measurements..."]
    precision = "FP8" if rows[-1].get("fp8_direct") else "FP4"
    lines = [
        f"Range = max {precision} range used   Over = projections over range",
        "Zero = sampled nonzeros rounded to zero   Clip = gradients clipped",
        "     Step   Range  Over    Zero  FP8 wt  FP16 mom Grad avg Grad max   Clip",
    ]
    for r in rows[-count:]:
        a, p = r["geglu"], r["precision"]
        lines.append(
            f"{r['step']:9,} {a['max_range_fraction']:7.1%} {a['over_range']:5}"
            f" {a['zero_fraction']:7.2%} {p['weight_e4m3_max']:7.1f}"
            f" {p['fp16_momentum_max']:9.1f} {r['norm']:8.2f} {r['max_norm']:8.2f}"
            f" {r['clip_fraction']:6.0%}"
        )
    return lines


def contexts(train, dev, history, height):
    """Only compare losses with the same passages, targets and mask policy."""
    lines = [
        "Validation  |  2025–26 filings, same targets at both lengths",
        "     Step  Length      Text   Numeric  Combined   vs base  Quantity",
    ]
    if dev:
        base = dev[0]["context_dev"]
        count = max(1, min(4, (height - 6) // 4))
        for row in dev if history else dev[-count:]:
            for length, score in row["context_dev"].items():
                diff = score["loss"] - base[length]["loss"]
                delta = "baseline" if row.get("baseline") else f"{diff:+.5f}"
                lines.append(
                    f"{row['step']:9,} {length:>7} {score['text']:9.5f}"
                    f" {score['mag']:9.5f} {score['loss']:9.5f} {delta:>9} {score['financial']:9.5f}"
                )
    if not history and train:
        m = train[-1]["mask_stats"]
        lines.extend(
            [
                "",
                f"Training  |  {m['blocked']:,} date/reference masks skipped, "
                f"{m['preferred']:,} likely quantities selected",
                "     Step  Length      Text   Numeric  Combined    Steps   Numbers",
            ]
        )
        rows = []
        for row in train[-10:]:
            for length, score in sorted(row["context_train"].items()):
                rows.append(
                    f"{row['step']:9,} {length:>7} {score['text']:9.5f}"
                    f" {score['mag']:9.5f} {score['loss']:9.5f} {score['updates']:8} {score['nm']:9,}"
                )
        lines.extend(rows[-max(2, height - len(lines)) :])
    return lines


def render(
    plan, train, dev, age, history=False, height=24, gpu="", rates=None, health=False
):
    if not train:
        if dev and "context_dev" in dev[0]:
            return "\n".join(contexts(train, dev, history, height))
        return "Waiting for the first training loss..."
    row = train[-1]
    current = row["step"]
    total = plan["totals"]["steps"]
    title = f"Ettin-1B   {current:,} / {total:,} steps   ({current / total:.2%})"
    if row.get("fp8_direct"):
        title += "   FP8   MuonH without BiRes"
    title += f"   Last log {age}s ago"
    lines = [title]
    last = dev[-1]["step"] if dev else 0
    pace = seconds_per_step(train)
    if "failure" in row:
        lines.append("STOPPED   " + row["failure"])
    elif last == total:
        lines.append("Final validation recorded")
    else:
        boundary = next(
            x for x in accumulate(s["steps"] for s in plan["stages"]) if x > last
        )
        period = 1000 if "geglu" in row else 10000
        target = min((last // period + 1) * period, boundary)
        if "geglu" in row and last == 90000:
            target = min(target, 90200)
        if age >= 180:
            lines.append(
                "No fresh log for 3+ minutes. Check ~/fastsec/logs/annual*.log"
            )
        elif row.get("restoring"):
            lines.append(
                "Restarted. Waiting for new metrics. Values below are historical."
            )
        elif current >= target:
            lines.append("Awaiting validation results")
        else:
            lines.append(
                f"Next validation {target:,} (~{duration((target - current) * pace)})"
                f"   Remaining ~{duration((total - current) * pace)}"
            )
    if not history:
        if "positions_per_second" in row:
            lines.append(
                f"{row['positions_per_second']:,.0f} positions/s"
                f"   {row['ms_per_step']:.1f} ms/step"
                f"   Gradients clipped {row['clip_fraction']:.0%}"
            )
        else:
            lines.append(f"Recent speed {1000 * pace:.1f} ms/step")
        if "lr_muonh" in row:
            rates = row
        elif rates and not rates["first"] <= current <= rates["last"]:
            rates = None
        if rates:
            lines.append(
                f"LR   MuonH {rates['lr_muonh']:.3e}"
                f"   AdamW body {rates['lr_body']:.3e}"
                f"   AdamW numeric {rates['lr_number']:.3e}"
            )
        if gpu:
            lines.append(gpu)
        lines.extend(health_lines(row, dev))
        if health:
            lines.append("")
            lines.extend(health_table(train, max(1, height - len(lines) - 6)))
            return "\n".join(lines)
    if "context_change" in plan:
        lines.extend(contexts(train, dev, history, height - len(lines) - 2))
        return "\n".join(lines)
    lines.extend(["", "Validation   |   Combined = text + numeric"])
    if dev:
        limit = max(1, min(5, (height - len(lines) - 8) // 2))
        lines.extend(table(dev if history else dev[-limit:], True))
    else:
        lines.append("Waiting for the first validation...")
    if not history:
        count = max(1, min(10, height - len(lines) - 6))
        lines.extend(["", "Training   |   Grad norm before clipping"])
        lines.extend(table(train[-count:], False))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Print a snapshot and exit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--health",
        action="store_true",
        help="Show recent precision and gradient measurements",
    )
    mode.add_argument(
        "--history", action="store_true", help="Print all validation results"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs" / "ettin_annual",
    )
    args = parser.parse_args()
    live = sys.stdout.isatty() and not (args.once or args.history)
    plan = json.loads((args.run_dir / "plan.json").read_text())
    path = args.run_dir / "training.jsonl"
    rates_path = args.run_dir / "plateau_rates.json"
    rates = json.loads(rates_path.read_text()) if rates_path.exists() else None
    gpu = ""
    refresh_gpu = 0
    version = None
    try:
        while True:
            stat = path.stat()
            key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if key != version:
                train, dev = read_rows(path)
                version = key
            age = max(0, int(time.time() - stat.st_mtime))
            if not args.history and time.monotonic() >= refresh_gpu:
                gpu = gpu_status()
                refresh_gpu = time.monotonic() + 15
            view = render(
                plan,
                train,
                dev,
                age,
                args.history,
                shutil.get_terminal_size().lines,
                gpu,
                rates,
                health=args.health,
            )
            if not live:
                print(view)
                return
            print(
                "\033[H\033[2J"
                + view
                + "\n\nCtrl+C exits this view. Training continues.",
                flush=True,
            )
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
