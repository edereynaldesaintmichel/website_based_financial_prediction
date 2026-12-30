"""Fixed, paired 2025–26 SEC validation, using only development companies."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from mlm_training_pipeline.annual_data import LONG
from mlm_training_pipeline.annual_masking import DATE, PREFER
from mlm_training_pipeline.annual_windows import MID
from SEC_pipeline.corpus_data import unpack

SEED = 2026130
LENGTHS = (MID, LONG)


def build(root, holdout, selector, dest):
    with np.load(holdout) as z:
        ids = z["cik"]
        wanted = dict(zip(z["adsh"][:256].tolist(), ids[:256].tolist(), strict=True))
        test = set(ids[256:].tolist())
    assert len(wanted) == len(set(wanted.values())) == 256 and not test.intersection(
        wanted.values()
    )
    table = pq.read_table(
        root / "manifest.parquet", filters=[("adsh", "in", list(wanted))]
    )
    groups = defaultdict(dict)
    years = Counter()
    assert table.num_rows == 256
    for r in table.to_pylist():
        key = r["adsh"]
        assert (
            int(r["cik"]) == wanted[key]
            and int(r["archive_cik"] or r["cik"]) not in test
        )
        assert r["filed"][:4] in ("2025", "2026")
        if r["seq_length"] >= LONG + 2:
            groups[r["shard"]][key] = r
            years[r["filed"][:4]] += 1
    samples = []
    for name, keys in sorted(groups.items()):
        batch = pq.read_table(
            root / "shards" / name,
            filters=[("adsh", "in", list(keys))],
            columns=["adsh", "seq_length", "input_ids", "mask", "values"],
            use_threads=False,
        )
        for row in batch.to_pylist():
            key = row["adsh"]
            info = keys.pop(key)
            rng = np.random.default_rng([SEED, wanted[key]])
            ids, mask, values = unpack(row)
            assert len(ids) == info["seq_length"] and (ids[mask] == 50280).all()
            a = int(rng.integers(1, len(ids) - LONG))
            window = slice(a, a + LONG)
            packed = np.where(mask[window], values[window], ids[window] + 16).astype(
                np.float32
            )
            roles, words = selector.roles(packed)
            # An interior view gains context on both sides. No selection on observed losses.
            start = (LONG - MID) // 2
            center = slice(start, start + MID)
            pos, active, _ = selector.select(roles[center], words[center], 307, rng)
            hide = np.zeros(LONG, dtype=bool)
            hide[pos[active] + start] = True
            for side in (slice(0, start), slice(start + MID, LONG)):
                extra, ok, _ = selector.select(
                    roles[side], words[side], round(0.15 * len(roles[side])), rng
                )
                hide[side][extra[ok]] = True
            assert (roles[hide] < DATE).all()
            samples.append(
                (key, wanted[key], info["filed"], a, packed, roles, hide, pos, active)
            )
        assert not keys
    samples.sort(key=lambda r: r[0])
    assert len(samples) == len({r[1] for r in samples}) == sum(years.values())
    cols = (
        "adsh",
        "company",
        "date",
        "offset",
        "packed",
        "roles",
        "hide",
        "positions",
        "active",
    )
    arrays = {k: np.stack(a) for k, a in zip(cols, zip(*samples), strict=True)}
    np.savez(dest, **arrays)
    print("Paired validation", len(samples), years, flush=True)


def panel(path, width):
    """Score exactly the same hidden positions, masking the surrounding text too."""
    assert width in LENGTHS
    with np.load(path) as d:
        start = (LONG - MID) // 2
        sl = slice(start, start + MID) if width == MID else slice(None)
        packed = d["packed"][:, sl]
        roles = d["roles"][:, sl]
        hide = d["hide"][:, sl]
        pos = torch.from_numpy(d["positions"] + (0 if width == MID else start))
        active = torch.from_numpy(d["active"])
    numeric = packed < 16
    assert np.array_equal(numeric, roles > 0)
    raw = torch.from_numpy(np.where(numeric, packed, 0))
    ids = torch.from_numpy(np.where(numeric, 50280, packed - 16).astype(np.int32))
    truth = ids.gather(1, pos).long()
    target = raw.gather(1, pos)
    numbers = torch.from_numpy(numeric)
    isnum = numbers.gather(1, pos)
    preferred = torch.from_numpy(roles == PREFER).gather(1, pos) & active
    masked = torch.from_numpy(hide)
    assert torch.equal(masked.gather(1, pos), active)
    ids[masked] = 50284
    raw[masked & numbers] = 13.0
    pad = torch.nn.functional.pad
    ids = pad(ids, (1, 1), value=50282)
    ids[:, 0] = 50281
    return (
        ids,
        pad(raw, (1, 1)),
        pad(numbers, (1, 1)),
        pos + 1,
        truth,
        target,
        active & ~isnum,
        active & isnum,
        preferred,
    )


def verify(path):
    x, y = [panel(path, w) for w in LENGTHS]
    start = (LONG - MID) // 2
    assert len(x[0]) == 243
    for a, b in zip(x[:3], y[:3]):
        assert torch.equal(a[:, 1:-1], b[:, 1 + start : 1 + start + MID])
    assert torch.equal(x[3] + start, y[3])
    for a, b in zip(x[4:], y[4:]):
        assert torch.equal(a, b)
    for k in (6, 7, 8):
        assert x[k].any()
    print(
        "Paired text / all numeric / high-confidence quantity counts",
        *[int(x[k].sum()) for k in (6, 7, 8)],
    )


@torch.no_grad()
def score(net, packs, engine="flash"):
    from mlm_training_pipeline.fast_model import totals
    from mlm_training_pipeline.fast_train import metrics

    assert engine == "flash"
    was_training = net.training
    net.eval()
    out = {}
    try:
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            for length, pack in packs.items():
                aggregate = []
                step = 2 if length == MID else 1
                for i in range(0, len(pack[0]), step):
                    *batch, prefer = [
                        x[i : i + step].to("cuda", non_blocking=True) for x in pack
                    ]
                    per = totals(net, batch, engine, per_target=True)
                    aggregate.append(
                        torch.cat(
                            [
                                per.double().sum((0, 1)),
                                (per[..., 1] * prefer).double().sum().view(1),
                                prefer.double().sum().view(1),
                            ]
                        )
                    )
                sums = torch.stack(aggregate).sum(0).cpu()
                if not torch.isfinite(sums).all() or not (sums[[2, 3, 5]] > 0).all():
                    raise FloatingPointError("Invalid paired validation results")
                out[str(length + 2)] = dict(
                    **metrics(sums[:4]),
                    financial=float(sums[4] / sums[5]),
                    nf=int(sums[5]),
                )
    finally:
        net.train(was_training)
    return out


if __name__ == "__main__":
    from mlm_training_pipeline.annual_masking import Selector

    path = Path("transition130/paired.npz")
    build(
        Path("training_data/sec_corpus"),
        Path("training_data/fastsec/holdout.npz"),
        Selector("results/ettin_transition/vocab.json"),
        path,
    )
    verify(path)
