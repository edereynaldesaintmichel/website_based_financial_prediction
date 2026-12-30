"""Chronological SEC windows for one pass through 1993–2024 plus historical replay."""

import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pyarrow.parquet as pq

from SEC_pipeline.corpus_data import unpack

SHORT, LONG = 510, 7997  # Add CLS and SEP after gathering the content.
BATCH = {SHORT: 32, LONG: 2}
HOLDOUT_SHA = "dd360d339ade70a9fa016be4768c265c85b5e9bc1d442b24a5333fcf9db03c4f"


@dataclass
class Catalog:
    files: dict
    dev: dict
    years: np.ndarray
    sizes: np.ndarray
    starts: np.ndarray


def catalog(root, holdout):
    """Only the issuer IDs from the original split are needed. Never read outcomes."""
    if sha256(holdout.read_bytes()).hexdigest() != HOLDOUT_SHA:
        raise ValueError("Expected the original 512-company holdout.npz")
    with np.load(holdout) as z:
        ids = z["cik"].tolist()
    return select(root, ids[:256], ids[256:])


def select(root, dev_ids, test_ids):
    banned = set(dev_ids) | set(test_ids)
    dev_ids = set(dev_ids)
    extra = root / "exclude_joint.json"
    excluded = set(json.loads(extra.read_text())) if extra.is_file() else set()
    dev = {}
    files = defaultdict(dict)
    years, sizes = [], []
    columns = ["shard", "adsh", "filed", "cik", "archive_cik", "seq_length"]
    manifest = pq.ParquetFile(root / "manifest.parquet")
    for rows in manifest.iter_batches(8192, columns=columns):
        for shard, key, date, cik, parent, length in zip(
            *[x.to_pylist() for x in rows.columns]
        ):
            y = int(date[:4])
            if key in excluded or not 1993 <= y <= 2024 or length < SHORT + 2:
                continue
            company = int(cik)
            if company in banned or (parent and int(parent) in banned):
                # Fixed historical forgetting check, no test companies or later years.
                if (
                    company in dev_ids
                    and cik == parent
                    and y <= 2015
                    and length >= 1024
                ):
                    dev[company] = max(dev.get(company, ()), (date, key, shard, length))
                continue
            files[shard][key] = (len(years), date)
            years.append(y)
            sizes.append(length - 2)
    sizes = np.asarray(sizes, dtype=np.int64)
    if sum(map(len, files.values())) != len(years) or not len(years):
        raise ValueError("Duplicate or missing training records")
    return Catalog(files, dev, np.asarray(years), sizes, sizes.cumsum() - sizes)


def fill_cache(root, data, packed):
    """Fill a temporary host array in manifest order, checking shard identities."""
    if packed.shape != (data.sizes.sum(),) or packed.dtype != np.float32:
        raise ValueError("Wrong cache shape or dtype")
    probes = defaultdict(dict)
    for company, (date, key, name, length) in data.dev.items():
        probes[name][key] = (company, date, length)
    dev = {}
    columns = ["adsh", "filed", "seq_length", "input_ids", "mask", "values"]
    for name in sorted(data.files.keys() | probes.keys()):
        wanted = data.files.get(name, {}).copy()
        check = probes[name]
        shard = pq.ParquetFile(root / "shards" / name)
        for batch in shard.iter_batches(64, columns=columns):
            for row in batch.to_pylist():
                key = row["adsh"]
                if key not in wanted and key not in check:
                    continue
                probe = key in check
                if probe:
                    company, date, length = check.pop(key)
                else:
                    i, date = wanted.pop(key)
                    length = data.sizes[i] + 2
                if row["filed"] != date or row["seq_length"] != length:
                    raise ValueError(f"Manifest mismatch for {key}")
                ids, mask, values = unpack(row)
                if (
                    len(ids) != length
                    or ids[0] != 50281
                    or ids[-1] != 50282
                    or mask[0]
                    or mask[-1]
                    or not (ids[mask] == 50280).all()
                    or not (np.abs(values) <= 12).all()
                ):
                    raise ValueError(f"Invalid tokens for {key}")
                if probe:
                    offset = np.random.default_rng(company).integers(1, length - 1022)
                    sl = slice(offset, offset + 1022)
                    dev[company] = (
                        np.r_[50281, ids[sl], 50282],
                        np.pad(
                            np.where(mask[sl], values[sl], np.nan),
                            1,
                            constant_values=np.nan,
                        ),
                    )
                else:
                    start = data.starts[i]
                    packed[start : start + length - 2] = np.where(
                        mask, values, ids + 16
                    )[1:-1]
        if wanted or check:
            raise ValueError(f"Missing rows in {name}")
    return dev


@dataclass
class Stage:
    year: int
    starts: np.ndarray
    sizes: np.ndarray
    long_counts: np.ndarray
    short_counts: np.ndarray
    prior_starts: np.ndarray
    prior_sizes: np.ndarray
    seed: int

    def counts(self, width):
        # Two consecutive long updates form a group of four windows.
        group = max(BATCH[width], 4)
        new = group if self.year == 2015 else group * 3 // 4
        n = int((self.short_counts if width == SHORT else self.long_counts).sum())
        groups = (n + new - 1) // new
        return groups, new, group - new

    def summary(self):
        steps = replay = fresh = long = 0
        for width, batch in BATCH.items():
            groups, new, old = self.counts(width)
            steps += groups * (new + old) // batch
            replay += groups * old * width
            fresh += groups * new * width
            if width == LONG:
                long = groups * (new + old) * width
        unique = int(self.sizes.sum())
        return {
            "year": self.year,
            "filings": len(self.sizes),
            "unique": unique,
            "overlap": fresh - unique,
            "replay": replay,
            "content": fresh + replay,
            "long": long,
            "steps": steps,
        }

    def windows(self, width):
        """Return groups with current windows first and replay last for auditing."""
        groups, new, old = self.counts(width)
        result = np.empty((groups, new + old), dtype=np.int64)
        if not groups:
            return result
        rng = np.random.default_rng([self.seed, self.year, width])
        # Randomize which end of each filing gets its contiguous long windows.
        front = np.random.default_rng([self.seed, self.year, 1]).integers(
            2, size=len(self.sizes)
        )
        span = self.long_counts * LONG
        if width == LONG:
            n = self.long_counts
            starts = self.starts + (1 - front) * (self.sizes - span)
        else:
            n = self.short_counts
            # Shift the last window back inside its report to cover even tiny tails.
            starts = self.starts + np.minimum(front * span, self.sizes - SHORT)
        count = int(n.sum())
        idx = np.arange(count) - np.repeat(n.cumsum() - n, n)
        offsets = np.repeat(starts, n) + idx * width
        del idx
        if width == SHORT:
            last = n.cumsum()[n > 0] - 1
            limit = self.starts + self.sizes - SHORT
            offsets[last] = np.minimum(offsets[last], limit[n > 0])
        rng.shuffle(offsets)
        padded = np.resize(offsets, groups * new)
        result[:, :new] = padded.reshape(groups, new)
        if old:
            # Uniform across valid starts of this width in strictly earlier filings.
            valid = np.maximum(self.prior_sizes - width + 1, 0)
            ends = valid.cumsum()
            if not len(ends) or not ends[-1]:
                raise ValueError(f"No earlier windows of length {width}")
            draw = rng.integers(ends[-1], size=(groups, old))
            doc = np.searchsorted(ends, draw, side="right")
            result[:, new:] = self.prior_starts[doc] + draw - ends[doc] + valid[doc]
        return result

    def batches(self):
        rng = np.random.default_rng([self.seed, self.year, 2])
        queues = {}
        for width in BATCH:
            groups = self.windows(width)
            rng.permuted(groups, axis=1, out=groups)
            queues[width] = iter(groups)
        order = np.repeat(list(BATCH), [self.counts(w)[0] for w in BATCH])
        rng.shuffle(order)
        for width in order:
            yield from next(queues[width]).reshape(-1, BATCH[width])


def stages(data, seed=2701, long_fraction=0.10):
    if not 0 <= long_fraction <= 1:
        raise ValueError("Invalid long-context fraction")
    for year in range(2015, 2025):
        current = data.years <= year if year == 2015 else data.years == year
        prior = data.years < year if year > 2015 else np.zeros_like(current)
        sizes = data.sizes[current]
        if not len(sizes):
            raise ValueError(f"No eligible filings for {year}")
        capacity = sizes // LONG
        probability = min(
            1.0, long_fraction * sizes.sum() / max(1, capacity.sum() * LONG)
        )
        long_counts = np.random.default_rng([seed, year]).binomial(
            capacity, probability
        )
        short_counts = (sizes - long_counts * LONG + SHORT - 1) // SHORT
        yield Stage(
            year,
            data.starts[current],
            sizes,
            long_counts,
            short_counts,
            data.starts[prior],
            data.sizes[prior],
            seed,
        )


def audit(data, stage):
    """Verify the actual offsets before masking without opening any model or labels."""
    intervals = []
    for width in BATCH:
        rows = stage.windows(width)
        _, new, _ = stage.counts(width)
        for offsets, replay in [(rows[:, :new], False), (rows[:, new:], True)]:
            offsets = offsets.flatten()
            offsets.sort()
            if not replay:
                intervals.append((offsets, width))
            for j in range(0, len(offsets), 500000):
                part = offsets[j : j + 500000]
                doc = np.searchsorted(data.starts, part, side="right") - 1
                if np.any(doc < 0) or np.any(
                    part + width > data.starts[doc] + data.sizes[doc]
                ):
                    raise ValueError("Cross-filing window")
                year = data.years[doc]
                valid = (
                    year <= 2015
                    if stage.year == 2015
                    else (year < stage.year if replay else year == stage.year)
                )
                if not valid.all():
                    raise ValueError("Invalid filing year")
    # Insert sorted long windows among short ones. Compute exact union length,
    # discounting duplicate and overlapping ends. All windows are in bounds
    # and in the current set, so equality proves there is no missing content.
    short, long = (pair[0] for pair in intervals)
    starts = np.empty(len(short) + len(long), np.int64)
    is_long = np.zeros(len(starts), bool)
    is_long[np.searchsorted(short, long) + np.arange(len(long))] = True
    starts[is_long] = long
    starts[~is_long] = short
    covered = 0
    end = 0
    for j in range(0, len(starts), 500000):
        chunk = starts[j : j + 500000]
        ends = np.maximum.accumulate(
            chunk + np.where(is_long[j : j + 500000], LONG, SHORT)
        )
        covered += int((ends - np.maximum(chunk, np.r_[end, ends[:-1]])).sum())
        end = ends[-1]
    if covered != stage.sizes.sum():
        raise ValueError(f"Coverage mismatch for {stage.year}")
