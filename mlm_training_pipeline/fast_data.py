"""Cache SEC-only training spans. Exclude every CIK in both holdout splits."""

import argparse
import re
from pathlib import Path

import numpy as np
import torch


def cache(src, holdout, dst):
    val = np.load(holdout)
    banned = set(val["cik"].tolist())
    docs = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    ids, values, companies, lengths = [], [], [], []
    for doc in docs:
        match = re.fullmatch(
            r"(\d+)_\d{4}-\d\d-\d\d(?:_[\d-]+)?\.md", Path(doc["source_file"]).name
        )
        if not match or int(match[1]) in banned:
            continue
        t = doc["input_ids"].numpy()
        if len(t) < 1024:
            continue
        assert t[0] == 50281 and (t[-1] == 50282 or len(t) == 128000)
        num = doc["is_number_mask"].numpy().astype(bool)
        x = np.where(num, doc["number_values"].numpy(), np.nan)
        assert np.isfinite(x[num]).all() and (t[num] == 50280).all()
        ids.append(t[1:-1].astype(np.int32))
        values.append(x[1:-1].astype(np.float32))
        lengths.append(len(t) - 2)
        companies.append(int(match[1]))
    assert not banned.intersection(companies) and len(ids) > 0
    print("train docs / CIKs / tokens", len(ids), len(set(companies)), sum(lengths), flush=True)
    np.savez(
        dst, ids=np.concatenate(ids), numbers=np.concatenate(values), lengths=lengths, cik=companies
    )


class Pool:
    def __init__(self, path, heldout, length, device="cuda", replay=None, fraction=0.0):
        if not 0 <= fraction < 1 or bool(replay) != bool(fraction):
            raise ValueError("Specify both a replay cache and its fraction in (0,1)")
        self.fraction = fraction
        self.length = length
        self.offsets = torch.arange(length - 2, device=device)
        self.groups = []
        chunks = []
        total = 0
        for src in [path] + ([replay] if replay else []):
            files = sorted(Path(src).glob("part*.npz")) if Path(src).is_dir() else [src]
            sizes = []
            for file in files:
                with np.load(file) as z:
                    if np.intersect1d(heldout["cik"], z["cik"]).size:
                        raise ValueError(f"Holdout issuer in {file}")
                    sizes.append(z["lengths"])
                    chunks.append((file, int(z["lengths"].sum())))
            lengths = np.concatenate(sizes)
            start = total + np.cumsum(lengths) - lengths
            counts = np.maximum(lengths - length + 3, 0)
            ends = np.cumsum(counts)
            if not ends[-1]:
                raise ValueError(f"No valid windows of length {length} in {src}")
            self.groups.append((start, counts, ends))
            total += int(lengths.sum())
            print(f"Pool {src} {lengths.sum():,} tokens {len(ends)} docs")
        self.ids = torch.empty(total, dtype=torch.int32, device=device)
        self.numbers = torch.empty(total, dtype=torch.float32, device=device)
        i = 0
        for file, n in chunks:
            with np.load(file) as z:
                for key, dst in [("ids", self.ids), ("numbers", self.numbers)]:
                    x = torch.from_numpy(z[key])
                    assert x.shape == (n,)
                    dst[i : i + n].copy_(x)
            i += n

    def offsets_for(self, seed, batch, steps, tile=False):
        # Uniform over valid starts, excluding every cross-document window.
        def draw(r, group, size):
            start, counts, ends = group
            idx = r.integers(ends[-1], size=size)
            doc = np.searchsorted(ends, idx, side="right")
            return start[doc] + idx - ends[doc] + counts[doc]

        rng = np.random.default_rng(seed)
        if tile:
            # Shuffle nonoverlapping full windows. Split each document's short
            # remainder at random between its beginning and end for each pass.
            start, counts, _ = self.groups[0]
            width = self.length - 2
            n = np.maximum(counts - 1 + width, 0) // width
            first = np.cumsum(n) - n
            local = np.arange(n.sum()) - np.repeat(first, n)
            offsets = np.empty(steps * batch, dtype=np.int64)
            for i in range(0, offsets.size, len(local)):
                shift = rng.integers((counts - 1) % width + 1)
                epoch = np.repeat(start + shift, n) + local * width
                rng.shuffle(epoch)
                offsets[i : i + len(local)] = epoch[: offsets.size - i]
            offsets = offsets.reshape(steps, batch)
        else:
            offsets = draw(rng, self.groups[0], (steps, batch))
        if self.fraction:
            r = np.random.default_rng(seed + 712)
            replace = r.random(offsets.shape) < self.fraction
            offsets[replace] = draw(r, self.groups[1], replace.sum())
            print(f"Replay windows {replace.sum()}/{replace.size}", flush=True)
        return torch.from_numpy(offsets).to(self.offsets.device)

    def get(self, start):
        indices = start[:, None] + self.offsets
        tokens = self.ids[indices]
        values = self.numbers[indices]
        tokens = torch.nn.functional.pad(tokens, (1, 1), value=50282)
        tokens[:, 0] = 50281
        return tokens, torch.nn.functional.pad(values, (1, 1), value=float("nan"))


def corrupt(ids, values, pos, active, generator=None, hide=0.8):
    """Both prediction heads receive the same 80/10/10 corruption decisions."""
    isnum = ~values.isnan()
    raw = values.nan_to_num()
    text = ids.gather(1, pos)
    target = raw.gather(1, pos)
    numeric = isnum.gather(1, pos)
    r = torch.rand(pos.shape, device=pos.device, generator=generator)
    masked = (r < hide) & active
    random = (r >= hide) & (r < hide + 0.1) & active
    rnd = torch.randint(50368, pos.shape, device=pos.device, dtype=ids.dtype, generator=generator)
    noise = torch.rand(pos.shape, device=pos.device, generator=generator) * 24 - 12
    token = torch.where(masked, 50284, torch.where(random & ~numeric, rnd, text))
    value = torch.where(numeric & masked, 13.0, torch.where(random & numeric, noise, target))
    return (
        ids.scatter(1, pos, token),
        raw.scatter(1, pos, value),
        isnum,
        pos,
        text.long(),
        target,
        active & ~numeric,
        active & numeric,
    )


def training_batch(pool, start, rate=0.15, hide=0.8, active_count=None):
    ids, values = pool.get(start)
    k = round((pool.length - 1) * rate)
    pos = (
        torch.rand((len(start), pool.length - 1), device=start.device)
        .topk(k, sorted=active_count is not None)
        .indices
        + 1
    )
    active = (
        torch.ones_like(pos, dtype=torch.bool)
        if active_count is None
        else (torch.arange(k, device=start.device) < active_count).expand_as(pos)
    )
    return corrupt(ids, values, pos, active, hide=hide)


def evaluation(z, split, batch=8, device="cuda", replica=0):
    """Freeze corruptions over the entire set before splitting into minibatches."""
    assert split in ("dev", "test")
    i = int(split == "test")
    ids = torch.tensor(np.split(z["ids"], 2)[i], dtype=torch.int32)
    values = torch.from_numpy(np.split(z["numbers"], 2)[i])
    g = torch.Generator().manual_seed(427 + i + 1000 * replica)
    mask = torch.rand(ids.shape, generator=g) < 0.15
    mask[:, 0] = False
    mask &= ids != 50283
    # Unique padding locations ensure masked inputs cannot be overwritten by scatter.
    n = int(mask.sum(1).max())
    pos = torch.argsort(mask.int(), descending=True, stable=True)[:, :n].contiguous()
    active = mask.gather(1, pos)
    packed = corrupt(ids, values, pos, active, generator=g)
    return [tuple(t[j : j + batch].to(device) for t in packed) for j in range(0, len(ids), batch)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("holdout", type=Path)
    p.add_argument("dst", type=Path)
    a = p.parse_args()
    cache(a.src, a.holdout, a.dst)
