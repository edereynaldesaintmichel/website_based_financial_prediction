"""Reconstruct the consumed prefix, then cover the remaining filings in order of year."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from mlm_training_pipeline.annual_data import LONG, SHORT, stages
from mlm_training_pipeline.annual_repair import old_batches

MID = 2046
BATCHES = {MID: 8, LONG: 2}


def merged_prefix(data, prefix):
    """Disjoint, half-open prior intervals. Clip at document boundaries during traversal."""
    a, b = prefix
    if not len(a):
        return a, b
    idx = a.argsort()
    a, b = a[idx], b[idx]
    doc = np.searchsorted(data.starts, a, side="right") - 1
    assert (doc >= 0).all() and (data.years[doc] <= 2015).all()
    assert (b <= data.starts[doc] + data.sizes[doc]).all()
    ends = np.maximum.accumulate(b)
    split = np.r_[True, a[1:] >= ends[:-1]]
    return a[split], ends[np.r_[split[1:], True]]


def pack(data, year, prefix, seed):
    """Start at the first unseen token. Allow seen context inside a larger window.

    End fragments use an overlapping window, never a different filing.
    Chunk length choices are independent of numeric content.
    """
    idx = np.flatnonzero(
        (data.years <= 2015 if year == 2015 else data.years == year)
        & (data.sizes >= MID)
    )
    starts, sizes = data.starts[idx], data.sizes[idx]
    # Reuse still-unseen full windows from the original random assignment.
    # Avoid extending a 2k fragment across a previously consumed block.
    reserved = np.empty(0, dtype=np.int64)
    if year == 2015:
        original = next(stages(data, seed))
        old = original.windows(LONG).ravel()
        consumed = prefix[0][prefix[1] - prefix[0] == LONG]
        reserved = np.setdiff1d(old, consumed, assume_unique=False)
        prior = (np.r_[prefix[0], reserved], np.r_[prefix[1], reserved + LONG])
    else:
        prior = prefix
    left, right = merged_prefix(data, prior)
    first = np.searchsorted(left, starts)
    last = np.searchsorted(left, starts + sizes)
    out = {w: [] for w in BATCHES}
    out[LONG] = reserved.tolist()
    rng = np.random.default_rng([seed, year, 130])
    # 10% of positions. Long windows are unavailable close to a filing's end.
    total = int(sizes.sum())
    eligible = int(np.maximum(sizes - LONG + 1, 0).sum())
    fraction = min(1.0, 0.1 * total / max(1, eligible))
    p = fraction * MID / (fraction * MID + (1 - fraction) * LONG)
    if year == 2015:
        p = 0.0053
    choices = iter(rng.random(total // MID + len(idx) * 2))
    for start, length, i, j in zip(
        starts.tolist(), sizes.tolist(), first.tolist(), last.tolist()
    ):
        cursor = start
        end = start + length
        while cursor < end:
            while i < j and left[i] <= cursor:
                cursor = max(cursor, int(right[i]))
                i += 1
            if cursor >= end:
                break
            remaining = end - cursor
            if remaining >= LONG and next(choices) < p:
                width = LONG
            else:
                width = MID
            pos = min(cursor, end - width)
            assert start <= pos <= cursor < pos + width <= end
            out[width].append(pos)
            cursor = pos + width
    return {w: np.array(a, dtype=np.int64) for w, a in out.items()}


def make_groups(data, year, width, offsets, seed):
    rng = np.random.default_rng([seed, year, width, 130])
    group = max(4, BATCHES[width])
    fresh = group if year == 2015 else 3 * group // 4
    rng.shuffle(offsets)
    n = (len(offsets) + fresh - 1) // fresh
    rows = np.empty((n, group), np.int64)
    rows[:, :fresh] = np.resize(offsets, n * fresh).reshape(n, fresh)
    if fresh < group and n:
        prior = data.years < year
        starts = data.starts[prior]
        valid = np.maximum(data.sizes[prior] - width + 1, 0)
        ends = valid.cumsum()
        draw = rng.integers(ends[-1], size=(n, group - fresh))
        doc = np.searchsorted(ends, draw, side="right")
        rows[:, fresh:] = starts[doc] + draw - ends[doc] + valid[doc]
    rng.permuted(rows, axis=1, out=rows)
    return rows.reshape(-1, BATCHES[width])


def verify(data, year, rows, prefix):
    """Independent union check on actual output arrays, including replay boundaries."""
    # Earlier steps may have used very short reports. Count these positions
    # separately. No new windows and no replay can use a report below MID.
    docs = np.searchsorted(data.starts, prefix[0], side="right") - 1
    eligible = data.sizes[docs] >= MID
    first, last = [prefix[0][eligible]], [prefix[1][eligible]]
    replay = 0
    for w, m in rows.items():
        loc = m.ravel()
        d = np.searchsorted(data.starts, loc, side="right") - 1
        assert (d >= 0).all() and (loc + w <= data.starts[d] + data.sizes[d]).all()
        assert (data.years[d] <= year).all()
        current = data.years[d] == year if year > 2015 else np.ones_like(loc, bool)
        if year > 2015:
            assert (current.reshape(-1, max(4, BATCHES[w])).mean(1) == 0.75).all()
        replay += int((~current).sum()) * w
        first.append(loc[current])
        last.append(loc[current] + w)
    a, b = np.concatenate(first), np.concatenate(last)
    order = a.argsort()
    a, b = a[order], b[order]
    stop = np.maximum.accumulate(b)
    coverage = int(np.maximum(0, stop - np.maximum(a, np.r_[0, stop[:-1]])).sum())
    mask = data.years <= year if year == 2015 else data.years == year
    mask = mask & (data.sizes >= MID)
    assert coverage == data.sizes[mask].sum(), (year, coverage, data.sizes[mask].sum())
    return coverage, replay


@dataclass
class WindowStage:
    year: int
    rows: dict
    seed: int

    def batches(self):
        queues = {w: iter(a) for w, a in self.rows.items()}
        order = np.repeat(list(self.rows), [len(a) for a in self.rows.values()])
        np.random.default_rng([self.seed, self.year, 131]).shuffle(order)
        for w in order:
            yield next(queues[w])


def build(data, original, step, directory):
    directory.mkdir(parents=True, exist_ok=True)
    seed = original["seed"]
    assert (
        seed == 2701
        and original["long_fraction"] == 0.1
        and step < original["stages"][0]["steps"]
    )
    result = {**original, "stages": []}
    # The former historical validation count does not describe the paired set.
    result.pop("dev_companies", None)
    transition = dict(
        step=step, files={}, batch_sizes={str(w + 2): b for w, b in BATCHES.items()}
    )
    for year in range(2015, 2025):
        prefix = (
            old_batches(data, step)
            if year == 2015
            else (np.array([], dtype=np.int64),) * 2
        )
        fresh = pack(data, year, prefix, seed)
        rows = {w: make_groups(data, year, w, a, seed) for w, a in fresh.items()}
        unique, replay = verify(data, year, rows, prefix)
        old = prefix[1] - prefix[0]
        length = {w: int((old == w).sum() + a.size) * w for w, a in rows.items()}
        length[SHORT] = int((old == SHORT).sum()) * SHORT
        content = sum(length.values())
        in_year = data.years <= 2015 if year == 2015 else data.years == year
        excluded = in_year & (data.sizes < MID)
        # Count the consumed part of short documents exactly once.
        left, right = merged_prefix(data, prefix)
        tiny = excluded[np.searchsorted(data.starts, left, side="right") - 1]
        prefix_tiny = int((right[tiny] - left[tiny]).sum())
        unique += prefix_tiny
        summary = dict(
            year=year,
            filings=int(in_year.sum()),
            too_short=int(excluded.sum()),
            omitted=int(data.sizes[excluded].sum()) - prefix_tiny,
            unique=unique,
            overlap=content - replay - unique,
            replay=replay,
            content=content,
            long=length[LONG],
            medium=length[MID],
            short=length[SHORT],
            steps=(step if year == 2015 else 0) + sum(len(a) for a in rows.values()),
        )
        print(summary, flush=True)
        for w, arr in rows.items():
            key = f"{year}_{w}.npy"
            np.save(directory / key, arr)
            transition["files"][key] = sha256(arr.tobytes()).hexdigest()
        if year == 2015:
            transition["previous_content"] = int(old.sum())
            transition["previous_long"] = int(old[old == LONG].sum())
            transition["prefix_hash"] = sha256(
                prefix[0].tobytes() + prefix[1].tobytes()
            ).hexdigest()
        result["stages"].append(summary)
    result["totals"] = {
        k: sum(s[k] for s in result["stages"]) for k in summary if k != "year"
    }
    result["context_change"] = transition
    assert (
        result["totals"]["unique"] + result["totals"]["omitted"]
        == original["totals"]["unique"]
    )
    return result


def load(schedule, directory):
    change = schedule["context_change"]
    for s in schedule["stages"]:
        year = s["year"]
        rows = {}
        for w, b in BATCHES.items():
            key = f"{year}_{w}.npy"
            a = np.load(directory / key, mmap_mode="r")
            assert a.ndim == 2 and a.shape[1] == b and a.dtype == np.int64
            assert sha256(a.tobytes()).hexdigest() == change["files"][key]
            rows[w] = a
        assert (
            sum(map(len, rows.values())) + (change["step"] if year == 2015 else 0)
            == s["steps"]
        )
        yield WindowStage(year, rows, schedule["seed"])


if __name__ == "__main__":
    from mlm_training_pipeline.annual_data import catalog

    data = catalog(
        Path("training_data/sec_corpus"), Path("training_data/fastsec/holdout.npz")
    )
    old = json.loads(Path("runs/ettin_fp8/plan.json").read_text())
    folder = Path("transition130/windows")
    schedule = build(data, old, 130000, folder)
    print(
        schedule["totals"],
        schedule["context_change"]["previous_content"],
        schedule["context_change"]["previous_long"],
    )
    (folder / "windows.json").write_text(json.dumps(schedule, indent=2))
