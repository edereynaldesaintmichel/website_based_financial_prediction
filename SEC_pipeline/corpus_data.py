"""Read the compressed SEC corpus on demand or export a subset in documents.pt format.

Requires only numpy, pyarrow and torch. No tokenizer, network or credentials needed.
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DEFAULT_ROOT = Path("training_data/sec_corpus")


def unpack(row):
    n = row["seq_length"]
    ids = np.frombuffer(row["input_ids"], dtype="<u2").astype(np.int32)
    mask = np.unpackbits(np.frombuffer(row["mask"], dtype="u1"), count=n, bitorder="little").view(
        np.bool_
    )
    values = np.zeros(n, dtype=np.float32)
    values[mask] = np.frombuffer(row["values"], dtype="<f4")
    return ids, mask, values


def documents(
    root=DEFAULT_ROOT,
    *,
    years=None,
    forms=None,
    horizon=5,
    labeled_only=False,
    as_of=None,
    limit=None,
    metadata_only=False,
):
    """Yield training documents in stable shard order. Filtering never changes a target."""
    import torch

    root = Path(root)
    if horizon not in (1, 3, 4, 5, 7):
        raise ValueError("Horizon must be 1, 3, 4, 5 or 7")
    if as_of:
        date.fromisoformat(as_of)
    emitted = 0
    column = f"growth_{horizon}y"
    availability = f"available_{horizon}y"
    manifest = pq.ParquetFile(root / "manifest.parquet")
    for group in manifest.iter_batches(
        4096,
        columns=[
            "shard",
            "adsh",
            "filed",
            "form",
            "source_file",
            "seq_length",
            column,
            availability,
        ],
    ):
        selected = {}
        for record in group.to_pylist():
            filed = record["filed"]
            if (years and int(filed[:4]) not in years) or (forms and record["form"] not in forms):
                continue
            if as_of and filed > as_of:
                continue
            rate = record[column]
            if as_of and rate is not None and str(record[availability]) > as_of:
                rate = None
            if rate is None and labeled_only:
                continue
            selected.setdefault(record["shard"], {})[record["adsh"]] = {
                "source_file": record["source_file"],
                "seq_length": record["seq_length"],
                "growth_rate": float("nan") if rate is None else rate,
            }
        for name, lookup in selected.items():
            if metadata_only:
                for item in lookup.values():
                    yield item
                    emitted += 1
                    if limit and emitted >= limit:
                        return
                continue
            shard = pq.ParquetFile(root / "shards" / name)
            for batch in shard.iter_batches(32):
                for row in batch.to_pylist():
                    item = lookup.pop(row["adsh"], None)
                    if item is None:
                        continue
                    ids, mask, values = unpack(row)
                    assert len(ids) == item["seq_length"] and mask.sum() == row["n_numbers"]
                    item.update(
                        input_ids=torch.from_numpy(ids),
                        is_number_mask=torch.from_numpy(mask),
                        number_values=torch.from_numpy(values),
                    )
                    yield item
                    emitted += 1
                    if limit and emitted >= limit:
                        return
            if lookup:
                raise ValueError(f"{name} missing {len(lookup)} indexed filings")


def main():
    import math

    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--years", type=int, nargs="+")
    p.add_argument("--forms", nargs="+")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--labeled-only", action="store_true")
    p.add_argument(
        "--as-of", help="Latest permitted filing and outcome publication date, YYYY-MM-DD"
    )
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help="Only for final training with matching precomputed CLS caches",
    )
    p.add_argument("--output", type=Path, required=True)
    a = vars(p.parse_args())
    out = a.pop("output")
    if out.exists():
        p.error(f"{out} already exists")
    docs = list(documents(**a))
    if not docs:
        p.error("No matching documents")
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".pt.tmp")
    torch.save(docs, tmp)
    tmp.replace(out)
    print(
        f"{len(docs):,} filings, {sum(d['seq_length'] for d in docs):,} tokens, "
        f"{sum(math.isfinite(d['growth_rate']) for d in docs):,} labeled -> {out}"
    )


if __name__ == "__main__":
    main()
