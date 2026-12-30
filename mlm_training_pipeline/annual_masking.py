"""Choose SEC prediction targets from CPU-side packed windows before CUDA replay."""

import json
from pathlib import Path

import numpy as np

from mlm_training_pipeline.annual_roles import classify

TEXT, ORDINARY, PREFER, DATE, REFERENCE = range(5)
CODES = dict(ordinary=ORDINARY, prefer=PREFER, date=DATE, reference=REFERENCE)


class Selector:
    def __init__(self, path):
        vocab = json.loads(Path(path).read_text())
        assert len(vocab) == 50368
        vocab[186] = "|"
        vocab[187] = " / "
        vocab[50285] = vocab[50286] = " # "
        self.pieces = np.array(vocab, dtype=object)
        self.words = np.array(
            [
                any(c.isalpha() for c in word) and i < 50280
                for i, word in enumerate(vocab)
            ],
            dtype=bool,
        )

    def roles(self, packed):
        """Render exactly the 24 neighboring tokens used for the manual review."""
        numeric = packed < 16
        ids = np.where(numeric, 16, packed).astype(np.int32) - 16
        roles = np.zeros(packed.size, dtype=np.uint8)
        positions = np.flatnonzero(numeric).tolist()
        if positions:
            pieces = self.pieces[ids].tolist()
            values = [10.0**x if x >= -11 else 0.0 for x in packed[numeric].tolist()]
            for p, v in zip(positions, values):
                pieces[p] = " " + format(v, ".6g")
            for p, v in zip(positions, values):
                before = " ".join("".join(pieces[max(0, p - 24) : p]).split())
                after = " ".join("".join(pieces[p + 1 : p + 25]).split())
                roles[p] = CODES[classify(before, float(format(v, ".7g")), after)]
        return roles, self.words[ids] & ~numeric

    @staticmethod
    def select(roles, words, k, rng):
        """Retain random text and quantity targets. Reallocate only blocked masks."""
        pos = rng.choice(len(roles), k, replace=False)
        blocked = roles[pos] >= DATE
        selected = np.zeros(len(roles), dtype=bool)
        selected[pos] = True
        vacant = np.flatnonzero(blocked)
        if vacant.size:
            ok = (roles == ORDINARY) | (roles == PREFER)
            candidates = np.flatnonzero(ok & ~selected)
            room = max(0, int(0.30 * ok.sum()) - int(ok[pos].sum()))
            n = min(room, vacant.size, candidates.size)
            if n:
                weights = np.where(roles[candidates] == PREFER, 2.0, 1.0)
                pos[vacant[:n]] = rng.choice(
                    candidates, n, replace=False, p=weights / weights.sum()
                )
            count = vacant.size - n
            available = np.flatnonzero(words & ~selected)
            m = min(count, available.size)
            if m:
                pos[vacant[n : n + m]] = rng.choice(available, m, replace=False)
            # Fallback to unselected ordinary text. Leave otherwise unfillable
            # positions in the tensor but inactive in BOTH corruption and loss.
            if count > m:
                available = np.flatnonzero((roles == TEXT) & ~words & ~selected)
                more = min(count - m, available.size)
                pos[vacant[n + m : n + m + more]] = rng.choice(
                    available, more, replace=False
                )
        active = roles[pos] < DATE
        return pos, active, int(vacant.size)

    def batch(self, windows, seed, step, rate=0.15):
        rng = np.random.default_rng([seed, step, 782])
        batch, width = windows.shape
        k = round((width + 1) * rate)
        pos = np.empty((batch, k), np.int64)
        active = np.empty_like(pos, dtype=bool)
        counts = np.zeros(4, dtype=np.int64)
        for i, row in enumerate(windows):
            roles, words = self.roles(row)
            p, mask, blocked = self.select(roles, words, k, rng)
            pos[i] = p + 1
            active[i] = mask
            counts += (
                blocked,
                (roles[p] == PREFER).sum(),
                (~mask).sum(),
                ((roles[p] > TEXT) & mask).sum(),
            )
        return pos, active, counts
