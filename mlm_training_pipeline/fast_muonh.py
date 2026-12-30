"""Single-GPU adaptation of jn2clark's open Track 3 proposal (PR #458).

https://github.com/KellerJordan/modded-nanogpt/pull/458
Uses low-rank aspect-matched BiRes, dual momentum, neuron rotation,
cautious tangent fusion and effective-weight reparameterization. The
direct path retains our BF16 polar iteration throughout training. See
results/ettin_speed/POLAR.md for differences from the distributed optimizer.
"""

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from mlm_training_pipeline import fast_bires, fast_muon


@dataclass
class State:
    fast: torch.Tensor
    slow: torch.Tensor
    depth: float
    writer: bool
    qkv: bool
    head_dim: int
    audit: torch.Tensor
    kind: str


def make_state(master, fast, *, depth, kind, head_dim, seed):
    # The gated numeric MLP, like a transformer MLP, reads through its input
    # projections and writes through its decoder. Orient the narrow 128-bin
    # output by channel for the same tall-matrix kernels as the encoder.
    writer = kind.endswith("Wo") or (
        kind == "number_head.decoder" and master.shape[0] <= master.shape[1]
    )
    if writer:
        # The fresh momentum buffer contains zeros. Lay it out by columns
        # without allocating a temporary or changing its logical shape.
        fast = fast.view_as(master.T).T
    state = State(
        fast,
        torch.zeros_like(fast),
        depth,
        writer,
        kind == "attn.Wqkv",
        head_dim,
        master.new_zeros(3),
        kind,
    )
    mlp = kind.startswith(("mlp.", "number_head."))
    return state, fast_bires.make_state(master, mlp=mlp, seed=seed)


def coefficients(lr, i, steps, momentum="standard"):
    """Keep the original depth rotation schedule independent of the momentum experiment."""
    t = i * 2480 / steps
    # The source switches at its first post-warmup square-root decay ratio <= .55.
    boundary = math.ceil(49 + (2480 - 49) * (1 - 0.55) ** 2)
    if momentum == "standard":
        mix = float(t >= boundary)
    elif momentum == "single":
        mix = 0.0
    elif momentum == "dual":
        mix = 1.0
    elif momentum in ("early", "late"):
        mix = float(t >= boundary * (0.5 if momentum == "early" else 2.0))
    elif momentum == "smooth":
        # Cosine interpolation from half to 1.5 times the original switch index.
        progress = min(1.0, max(0.0, t / boundary - 0.5))
        mix = 0.5 - 0.5 * math.cos(math.pi * progress)
    else:
        raise ValueError(f"Unknown MuonH momentum schedule: {momentum}")
    first = (0.95, 0.95, 1.0)
    second = (0.82, 0.98, 0.45)
    if mix == 0.0:
        fast, slow, weight = first
    elif mix == 1.0:
        fast, slow, weight = second
    else:
        fast, slow, weight = (a + (b - a) * mix for a, b in zip(first, second, strict=True))
    cool = min(1.0, max(0.0, (t - 1698) / 450))
    return [
        (1 - 0.035477 * lr, lr, 1.0, lr / 0.02),
        (fast, slow, weight, 1.30 - 0.80 * cool),
    ]


@triton.jit
def _rotate(x, w, ww, strength):
    # Cautious rotation suppresses the outward component and preserves norm.
    d = tl.minimum(tl.sum(x * w, 0) / ww, 0.0) * (2.0 * strength)
    y = x - d * w
    return y * tl.sqrt(tl.sum(x * x, 0) / tl.maximum(tl.sum(y * y, 0), 1e-30))


@triton.jit
def _momentum(W, G, F, S, U, Coef, Clip, Depth, N: tl.constexpr, BLOCK: tl.constexpr, Sums=None):
    c = tl.arange(0, BLOCK)
    ix = tl.program_id(0) * N + c
    mask = c < N
    g = tl.load(G + ix, mask, 0.0).to(tl.float32) * tl.load(Clip)
    w = tl.load(W + ix, mask, 0.0)
    f = tl.load(F + ix, mask, 0.0)
    s = tl.load(S + ix, mask, 0.0)
    f = g + (f - g) * tl.load(Coef + 4)
    s = g + (s - g) * tl.load(Coef + 5)
    if tl.load(Coef + 2) != 0.0:
        tl.store(F + ix, f, mask)
        tl.store(S + ix, s, mask)
    ww = tl.sum(w * w, 0) + 1e-8
    slow = _rotate(s, w, ww, 0.04)
    m = slow + (f - slow) * tl.load(Coef + 6)
    x = _rotate(g + 0.95 * (m - g), w, ww, 0.035 * Depth * tl.load(Coef + 7))
    out = x.to(tl.bfloat16)
    tl.store(U + ix, out, mask)
    if Sums is not None:
        value = out.to(tl.float32)
        tl.store(Sums + tl.program_id(0), tl.sum(value * value, 0))


@triton.jit
def _fuse(W, U, AB, V, Rad, Stats, Coef, Depth, Scale, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    ix = i * N + c
    mask = c < N
    w = tl.load(W + ix, mask, 0.0)
    u = tl.load(U + ix, mask, 0.0).to(tl.float32)
    ab = tl.load(AB + ix, mask, 0.0).to(tl.float32)
    ww = tl.sum(w * w, 0) + 1e-8
    # NorMuon and the post-polar part of Neu-TMuon.
    u = _rotate(u, w, ww, 0.065 * Depth * tl.load(Coef + 7))
    u *= tl.load(Coef + 1) * Scale * tl.sqrt(N / tl.maximum(tl.sum(u * u, 0), 1e-20))
    r = tl.sum(u * w, 0) / ww
    direct = u - r * w
    mixed = tl.where(direct * ab < 0.0, 0.72 * direct - 0.18 * ab, direct)
    tl.store(V + ix, mixed, mask)
    tl.store(Rad + i, tl.where(r < 0.0, 0.5 * r, r))
    tl.store(Stats + 2 * i, tl.sum(mixed * w, 0))
    tl.store(Stats + 2 * i + 1, ww)


@triton.jit
def _project(W, V, AB, Correction, Totals, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    ix = i * N + c
    mask = c < N
    w = tl.load(W + ix, mask, 0.0)
    direct = tl.load(V + ix, mask, 0.0) - tl.load(Correction + i) * w
    ab = tl.load(AB + ix, mask, 0.0).to(tl.float32)
    v = direct + ab
    tl.store(V + ix, v, mask)
    tl.store(Totals + 3 * i, tl.sum(v * v, 0))
    tl.store(Totals + 3 * i + 1, tl.sum(ab * ab, 0))
    tl.store(Totals + 3 * i + 2, tl.sum(direct * direct, 0))


@triton.jit
def _apply(W, V, Rad, Coef, Audit, N: tl.constexpr, BLOCK: tl.constexpr):
    if tl.load(Coef + 2) == 0.0:
        return
    i = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    ix = i * N + c
    mask = c < N
    w = tl.load(W + ix, mask, 0.0)
    v = tl.load(V + ix, mask, 0.0) * tl.load(Audit)
    step = v + w * tl.load(Rad + i)
    out = (w - step) * tl.where(step * w > 0.0, tl.load(Coef), 1.0)
    tl.store(W + ix, out, mask)


def update_matrix(p, master, state, bires, clip, coef, ns_steps, fast_polar):
    """Update a single cached projection and record branch norms before calibration."""
    ab = fast_bires.update(p, master, bires, clip, coef)

    def lanes(x):
        return x.T.contiguous() if state.writer else x

    w, g, ab = lanes(master), lanes(p.grad), lanes(ab)
    u = torch.empty_like(g)
    m, n = w.shape
    block = triton.next_power_of_2(n)
    depth = 1.0 - 0.30 * (2.0 * state.depth - 1.0)
    scale = 0.2 * math.exp(0.3 * (state.depth - 0.5))
    # Writer momenta have transposed strides. In storage order these match
    # the contiguous reader rows or writer columns used by the kernels.
    _momentum[(m,)](w, g, state.fast, state.slow, u, coef, clip, depth, n, block)
    u = fast_muon.polar(u, ns_steps, fast_polar)
    mixed = torch.empty_like(w)
    radial = w.new_empty(m)
    stats = w.new_empty(m, 2)
    totals = w.new_empty(m, 3)
    _fuse[(m,)](w, u, ab, mixed, radial, stats, coef, depth, scale, n, block)
    if state.qkv:
        # Q/K project over whole heads, V projects over neurons.
        qk, v = stats.split([2 * m // 3, m // 3])
        grouped = qk.view(-1, state.head_dim, 2).sum(1)
        stats = torch.cat([grouped.repeat_interleave(state.head_dim, dim=0), v])
    correction = stats[:, 0] / stats[:, 1]
    _project[(m,)](w, mixed, ab, correction, totals, n, block)
    norms = totals.sum(0).sqrt()
    # Use the matched RMS budget of the other Ettin optimizers.
    target = coef[0, 1] * (scale * math.sqrt(m * n))
    state.audit.copy_(norms)
    state.audit[0].copy_((target / norms[0].clamp_min(1e-12)).clamp(0.2, 5.0))
    _apply[(m,)](w, mixed, radial, coef, state.audit, n, block)
    if state.writer:
        master.copy_(w.T)
    p.copy_(master)
