"""Blind draw directly from the corrected training cache. No model or test targets."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from mlm_training_pipeline.annual_data import catalog

D = Path(__file__).parent


def main():
    data = catalog(
        Path("training_data/sec_corpus"), Path("training_data/fastsec/holdout.npz")
    )
    cache = np.memmap("repair/sec.bin", mode="r", dtype=np.float32)
    assert len(cache) == data.sizes.sum() == 14743544230
    prior = set(json.loads((D / "prior.json").read_text()))
    keys = {i: k for group in data.files.values() for k, (i, _) in group.items()}
    pieces = json.loads((D / "vocab.json").read_text())
    pieces[186] = "|"
    pieces[187] = " / "
    pieces[50285] = pieces[50286] = " # "

    def render(v):
        return " ".join(
            "".join(
                (" " + format(10.0 ** float(x) if x >= -11 else 0, ".6g"))
                if x < 16
                else pieces[int(x) - 16]
                for x in v
            ).split()
        )

    rng = np.random.default_rng(130174)
    rows = []
    for p in rng.integers(0, len(cache), size=32000):
        if cache[p] >= 16:
            continue
        i = np.searchsorted(data.starts, p, side="right") - 1
        start = data.starts[i]
        stop = start + data.sizes[i]
        if keys[i] in prior or p - start < 24 or stop - p <= 24:
            continue
        prior.add(keys[i])
        rows.append(
            dict(
                filing=keys[i],
                position=int(p - start),
                before=render(cache[p - 24 : p]),
                value=format(10.0 ** float(cache[p]) if cache[p] >= -11 else 0, ".7g"),
                after=render(cache[p + 1 : p + 25]),
            )
        )
        if len(rows) == 400:
            break
    assert len(rows) == 400
    with (D / "unseen.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), sha256((D / "unseen.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
