"""Stream the compressed SEC corpus into an exact 4-byte per token device buffer."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from mlm_training_pipeline.fast_data import Pool


def index(root, banned, length, first, last):
    files = {}
    cols = ["shard", "cik", "archive_cik", "adsh", "filed", "seq_length"]
    for batch in pq.ParquetFile(root / "manifest.parquet").iter_batches(8192, columns=cols):
        for shard, cik, parent, key, date, n in zip(
            *[column.to_pylist() for column in batch.columns], strict=True
        ):
            if n < length or not first <= int(date[:4]) <= last:
                continue
            if int(cik) in banned or (parent and int(parent) in banned):
                continue
            files.setdefault(shard, {})[key] = n - 2
    if not files:
        raise ValueError("No eligible financial filings")
    return files


def stream(root, files):
    for name, lookup in files.items():
        remain = lookup.copy()
        for batch in pq.ParquetFile(root / "shards" / name).iter_batches(
            128, columns=["adsh", "input_ids", "mask", "values"]
        ):
            parts = []
            for key, raw, bits, nums in zip(*[c.to_pylist() for c in batch.columns], strict=True):
                n = remain.pop(key, None)
                if n is None:
                    continue
                t = np.frombuffer(raw, "<u2")
                if len(t) != n + 2 or t[0] != 50281 or t[-1] != 50282:
                    raise ValueError(f"Invalid filing {key}")
                mask = np.unpackbits(
                    np.frombuffer(bits, "u1"), count=n + 2, bitorder="little"
                ).view(bool)[1:-1]
                vals = np.frombuffer(nums, "<f4")
                # A number is always a placeholder plus a log magnitude in [-12,12].
                # All other token IDs, including literal UNK, are exact integers >=16.
                if not (t[1:-1][mask] == 50280).all() or not (np.abs(vals) <= 12).all():
                    raise ValueError(f"Invalid magnitude encoding in {key}")
                x = t[1:-1].astype(np.float32)
                x += 16
                x[mask] = vals
                parts.append(x)
            if parts:
                yield parts
        if remain:
            raise ValueError(f"Missing {len(remain)} filings in {name}")


class PackedPool(Pool):
    def __init__(
        self, path, heldout, length, device="cuda", replay=None, fraction=0.0, first=1993, last=2024
    ):
        if not 0 <= fraction < 1 or bool(replay) != bool(fraction):
            raise ValueError("Specify both a replay cache and its fraction in (0,1)")
        self.fraction = fraction
        self.length = length
        self.offsets = torch.arange(length - 2, device=device)
        self.groups = []
        banned = set(heldout["cik"].tolist())
        root = Path(path)
        files = index(root, banned, length, first, last)
        total = sum(sum(v.values()) for v in files.values())
        extra = 0
        if replay:
            with np.load(replay) as z:
                if banned.intersection(z["cik"]):
                    raise ValueError("Holdout issuer in replay")
                extra = int(z["lengths"].sum())
        print(
            f"Allocating {(total + extra) * 4 / 2**30:.2f} GiB for {total:,} SEC and {extra:,} replay tokens",
            flush=True,
        )
        self.packed = torch.empty(total + extra, device=device, dtype=torch.float32)
        i = 0
        lengths = []
        for parts in stream(root, files):
            x = torch.from_numpy(np.concatenate(parts))
            self.packed[i : i + len(x)].copy_(x)
            lengths.extend(map(len, parts))
            i += len(x)
        if i != total:
            raise ValueError("Shard length mismatch")
        self.group(np.array(lengths, np.int64), 0)
        if replay:
            with np.load(replay) as z:
                v = z["numbers"]
                t = z["ids"].astype(np.float32)
                nums = ~np.isnan(v)
                if not (np.abs(v[nums]) <= 12).all() or not (t[nums] == 50280).all():
                    raise ValueError("Bad replay cache")
                self.packed[i:].copy_(torch.from_numpy(np.where(nums, v, t + 16)))
                self.group(z["lengths"], i)

    def group(self, lengths, base):
        start = base + np.cumsum(lengths) - lengths
        counts = np.maximum(lengths - self.length + 3, 0)
        ends = np.cumsum(counts)
        if not ends[-1]:
            raise ValueError("No valid windows")
        self.groups.append((start, counts, ends))

    def get(self, start):
        packed = self.packed[start[:, None] + self.offsets]
        num = packed < 16
        t = torch.where(num, 50280, packed.int() - 16)
        v = torch.where(num, packed, float("nan"))
        t = torch.nn.functional.pad(t, (1, 1), value=50282)
        t[:, 0] = 50281
        return t, torch.nn.functional.pad(v, (1, 1), value=float("nan"))
