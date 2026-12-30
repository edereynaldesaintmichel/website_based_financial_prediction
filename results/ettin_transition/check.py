"""Check the scheduled prefix, new data path and corruption without using CUDA."""

import json
import time
from collections import Counter
from hashlib import sha256
from itertools import islice

import numpy as np
import torch

from mlm_training_pipeline import annual_focus as f
from mlm_training_pipeline.fast_data import corrupt


def prefix(data, change):
    # Check all complete log intervals against the original shuffled order.
    stream = next(f.train.stages(data)).batches()
    lengths = {2: 7999, 32: 512}
    sizes = np.zeros(f.CUTOFF + 1, dtype=np.int64)
    first, last = [], []
    for i, starts in enumerate(islice(stream, f.CUTOFF), 1):
        width = lengths[len(starts)]
        sizes[i] = len(starts) * width
        first.append(starts)
        last.append(starts + width - 2)
    digest = sha256(
        np.concatenate(first).tobytes() + np.concatenate(last).tobytes()
    ).hexdigest()
    assert digest == change["prefix_hash"]
    n = 0
    for line in (f.OLD / "training.jsonl").read_text().splitlines():
        row = json.loads(line)
        end = row["step"]
        if "positions" in row and end <= f.CUTOFF:
            a = end - row["updates"]
            assert row["positions"] == sizes[a + 1 : end + 1].sum(), row
            n += 1
    print("Matching logged intervals", n, flush=True)


def main():
    _, data, cache, plan, args, _, focus = f.prepare(7)
    prefix(data, plan["context_change"])
    buffers = {
        b: f.TargetBuffer(w, b, focus.selector, args, "cpu")
        for w, b in f.windows.BATCHES.items()
    }
    steps = Counter()
    timings = []
    records = []
    torch.manual_seed(78)
    for stage in focus.stages:
        for i, starts in enumerate(
            islice(stage.batches(), 100 if stage.year == 2015 else 12)
        ):
            pool = buffers[len(starts)]
            start = time.monotonic()
            focus.gather(pool, cache, starts, i + f.CUTOFF + stage.year)
            timings.append(time.monotonic() - start)
            steps[pool.length] += 1
            ids, values = pool.get(pool.start)
            masked, v, _, pos, _, target, tm, nm = corrupt(
                ids, values, pool.pos, pool.active
            )
            blocked = []
            for row, packed in enumerate(pool.host.view(len(starts), -1).numpy()):
                roles, _ = focus.selector.roles(packed)
                blocked.append(np.pad(roles >= f.masking.DATE, 1))
                assert len(set(pos[row].tolist())) == pos.shape[1]
            blocked = torch.tensor(np.stack(blocked))
            assert not ((tm | nm) & blocked.gather(1, pos)).any()
            assert torch.equal(masked[blocked], ids[blocked]) and torch.equal(
                v[blocked], values[blocked]
            )
            assert torch.equal(values.gather(1, pos)[nm], target[nm])
            assert (pos >= 1).all() and (pos <= pool.length - 2).all()
            assert (tm | nm).equal(pool.active)
            records.append(
                [
                    1.0,
                    1.0,
                    float(tm.sum()),
                    float(nm.sum()),
                    int(tm.sum()),
                    int(nm.sum()),
                ]
            )
    print("Batches", steps, "CPU ms p50/p95", np.percentile(timings, [50, 95]) * 1000)
    print(focus.interval(torch.tensor(records)))
    assert set(steps) == {2048, 7999}
    print("First 30", [len(a) for a in islice(focus.stages[0].batches(), 30)])
    print("PASS")


if __name__ == "__main__":
    main()
