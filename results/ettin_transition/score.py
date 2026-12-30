"""Score a fixed blind set drawn directly from production SEC pretraining inputs."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

from mlm_training_pipeline.annual_roles import classify

D = Path(__file__).parent
LABELS = [
    "2-4 8 10-11 13 15-16 22-23 27 33-34 36-37 40 42-43 46 49-53 57 59 61 80 84 89 95 99 107 109 116 119-120 122-126 129 133-134 139 140 144 150 156-157 161 163 169 171 175 178 180 193-194 197 199-200 202 205-206 210-211 214 216 220-222 234 238-239 241 248-250 252-253 256-257 259 261 264 268 271 274 276 282 285-286 288 293 298 304 307 311 320 323 325-326 333 352 355 357 360-361 364-366 368 370-371 378-379 382 384-385 394 396 399",
    "5 17 19 29 39 44-45 60 64-66 69-71 75 78-79 82 86-88 94 97 103 105 110 112 138 142 145 147 151-152 158 160 168 170 173 177 179 181 184-185 189-190 203-204 207 213 218 223-225 229 240 246 255 263 267 273 284 297 301 303 306 308 312 322 330 336 338 341 343 350 362 372 376 380 383 391",
    "12 21 56 67 198 251 269 300 373 393",
]


def main():
    path = D / "unseen.csv"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "b629eee84b25afafc629c47ff2b3c7e65a0cac9fd3ed6f110251850d4000e4fe"
    )
    labels = {}
    for role, group in zip(["date", "reference", "other"], LABELS):
        for spec in group.split():
            span = spec.split("-")
            for i in range(int(span[0]), int(span[-1]) + 1):
                assert i not in labels and i < 400
                labels[i] = role
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(set(r["filing"] for r in rows)) == 400
    stats = Counter()
    for i, r in enumerate(rows):
        role = labels.get(i, "quantity")
        pred = classify(r["before"], float(r["value"]), r["after"])
        stats[role, pred] += 1
        if role == "quantity" and pred in ("date", "reference"):
            print("lost", i, r)
    for role in ["quantity", "other", "date", "reference"]:
        print(
            role,
            {p: stats[role, p] for p in ["prefer", "ordinary", "date", "reference"]},
        )


if __name__ == "__main__":
    main()
