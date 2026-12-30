"""Map the pre-repair training prefix to its surviving positions. CPU only."""

import argparse
import json
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mlm_training_pipeline.annual_data import BATCH, LONG, SHORT, catalog, stages

OLD = "ba2229966e5d19c6b029428a5d9a31fb4b97803a3a7c0794ea4bb4e77327d38e"
NEW = "685ee3c2ab821586efc2cc40e046288eef7506ed314e08f19e9ba1c564c916aa"
CHECKS = "6676d4f945dbeb7059746ba2a250ff15fe6311aeeceae21074d75ca6f087f092"
JOINT = "5d2776feb379ac31e007908112ed860a6ccce1ff0d068149a4681d05041feebe"


def check(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected input {path}")


def old_batches(old, step):
    a = []
    b = []
    for starts in islice(next(stages(old)).batches(), step):
        a.append(starts)
        b.append(starts + (SHORT if len(starts) == 32 else LONG))
    if len(a) != step:
        raise ValueError("Not in the initial stage")
    return np.concatenate(a), np.concatenate(b)


def translate(pos, added, cuts):
    """Project half-open boundaries through insertions before numbers and deletions."""
    result = pos + np.searchsorted(added, pos)
    for a, b in cuts:
        result -= np.clip(pos - a, 0, b - a)
    return result


def union(a, b):
    order = a.argsort()
    left = a[order]
    right = np.maximum.accumulate(b[order])
    at = np.r_[True, left[1:] > right[:-1]]
    return left[at], right[np.r_[at[1:], True]]


def remaining(old, new, work, step):
    starts, ends = old_batches(old, step)
    total = int((ends - starts).sum())
    nlong = int((ends - starts == LONG).sum()) * LONG
    order = starts.argsort()
    starts, ends = starts[order], ends[order]
    first = np.searchsorted(starts, old.starts)
    stop = np.searchsorted(starts, old.starts + old.sizes)
    cuts = {
        r["adsh"]: r["intervals"]
        for r in map(
            json.loads, (work / "drop_intervals.jsonl").read_text().splitlines()
        )
    }
    # Compress the new through-2015 positions into one interval per report,
    # using only the documents and positions that survived cleanup.
    a, b = [], []
    unchanged = 0
    matched = 0
    for name, docs in new.files.items():
        if not any(new.years[j] <= 2015 for j, _ in docs.values()):
            continue
        rows = pq.read_table(work / "maps" / name).to_pylist()
        for row in rows:
            key = row["adsh"]
            if key not in docs:
                continue
            j = docs[key][0]
            if new.years[j] > 2015:
                continue
            matched += 1
            if key not in old.files[name]:
                continue
            i = old.files[name][key][0]
            if first[i] == stop[i]:
                continue
            sl = slice(first[i], stop[i])
            ins = np.frombuffer(row["insertions"], "<i4")
            removed = cuts.get(key, [])
            size = old.sizes[i] + len(ins) - sum(z - x for x, z in removed)
            if (
                size != new.sizes[j]
                or old.sizes[i] + 2 != row["old"]
                or old.years[i] != new.years[j]
            ):
                raise ValueError(key)
            s = starts[sl] - old.starts[i]
            e = ends[sl] - old.starts[i]
            if (e > old.sizes[i]).any():
                raise ValueError(key)
            left = translate(s, ins, removed)
            right = translate(e, ins, removed)
            unchanged += int((e - s).sum())
            keep = right > left
            a.append(left[keep] + new.starts[j])
            b.append(right[keep] + new.starts[j])
    use = new.years <= 2015
    if matched != use.sum():
        raise ValueError("Missing map")
    # Use zero-length sentinels to split gaps at every filing boundary.
    sa = np.concatenate(a)
    sb = np.concatenate(b)
    limits = new.starts[use] + new.sizes[use]
    boundaries = np.unique(np.r_[new.starts[use], limits])
    left, right = union(np.r_[sa, boundaries], np.r_[sb, boundaries])
    g = right[:-1]
    z = left[1:]
    doc = np.searchsorted(new.starts, g, side="right") - 1
    use_gap = use[doc]
    g, z, doc = g[use_gap], z[use_gap], doc[use_gap]
    if (z > new.starts[doc] + new.sizes[doc]).any() or (g >= z).any():
        raise ValueError("Gap crosses a document")
    if int((right - left).sum() + (z - g).sum()) != int(new.sizes[use].sum()):
        raise ValueError("Did not account for every surviving position")
    return (
        g,
        z,
        doc,
        sa,
        sb,
        {
            "prefix_steps": step,
            "prefix_positions": total,
            "prefix_long": nlong,
            "excluded_prefix_positions": total - unchanged,
            "covered_after_mapping": int((right - left).sum()),
            "remaining_unique": int((z - g).sum()),
        },
    )


def windows(data, g, z, doc, seed=2701):
    rng = np.random.default_rng([seed, 2015, 314])
    sizes = z - g
    capacity = sizes // LONG
    p = min(1.0, 0.1 * sizes.sum() / max(1, capacity.sum() * LONG))
    nl = rng.binomial(capacity, p)
    tail = sizes - nl * LONG
    ns = (tail + SHORT - 1) // SHORT
    result = {}
    for width, n, base in [(LONG, nl, g), (SHORT, ns, g + nl * LONG)]:
        offsets = (
            np.repeat(base, n)
            + (np.arange(n.sum()) - np.repeat(n.cumsum() - n, n)) * width
        )
        if width == SHORT:
            # Extend the last partial window into already seen content if needed.
            last = n.cumsum()[n > 0] - 1
            offsets[last] = np.maximum(data.starts[doc[n > 0]], z[n > 0] - width)
        rng.shuffle(offsets)
        batch = BATCH[width]
        result[width] = np.resize(offsets, ((len(offsets) + batch - 1) // batch, batch))
    return result


def validate(data, offsets, sa, sb):
    a, b = [sa], [sb]
    for width, v in offsets.items():
        x = np.sort(v.ravel())
        idx = np.searchsorted(data.starts, x, side="right") - 1
        if (
            (idx < 0).any()
            or (data.years[idx] > 2015).any()
            or (x + width > data.starts[idx] + data.sizes[idx]).any()
        ):
            raise ValueError("Invalid year or span")
        a.append(x)
        b.append(x + width)
    u, v = union(np.concatenate(a), np.concatenate(b))
    if (v - u).sum() != data.sizes[data.years <= 2015].sum():
        raise ValueError("Incomplete resume coverage")


def generate(src, dst, work, split, step, out):
    check(src / "manifest.parquet", OLD)
    check(dst / "manifest.parquet", NEW)
    check(dst / "SHA256SUMS", CHECKS)
    check(dst / "exclude_joint.json", JOINT)
    old, new = catalog(src, split), catalog(dst, split)
    g, z, doc, sa, sb, stats = remaining(old, new, work, step)
    offsets = windows(new, g, z, doc)
    validate(new, offsets, sa, sb)
    out.mkdir(exist_ok=True, parents=True)
    for w, v in offsets.items():
        np.save(out / f"{w}.npy", v)
        stats[str(w)] = sha256(v.tobytes()).hexdigest()
    stats["future_steps"] = sum(len(x) for x in offsets.values())
    stats["future_positions"] = sum(w * x.size for w, x in offsets.items())
    stats["future_long"] = LONG * offsets[LONG].size
    (out / "remap.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("training_data/sec_corpus"))
    p.add_argument("--dest", type=Path, default=Path("training_data/sec_repaired"))
    p.add_argument("--work", type=Path, default=Path("repair/bundle"))
    p.add_argument("--out", type=Path, default=Path("repair/schedule"))
    p.add_argument("--step", type=int, required=True)
    args = p.parse_args()
    generate(
        args.source,
        args.dest,
        args.work,
        Path("training_data/fastsec/holdout.npz"),
        args.step,
        args.out,
    )
