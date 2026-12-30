"""Experimental ANVIL adaptation for unsharded Ettin matrices.

Dual momentum, lane normalization and sign-aware decay follow the nanoGPT
speedrun's ANVIL. The four quintics and Schatten-4 scaling are from FeSens'
open proposal #454. This uses our ordinary FP32 masters, global clipping,
Muon RMS learning-rate scaling and 0.01 decoupled decay. No bank-specific
multipliers, sharding, tied-head changes or compressed parameter storage.

https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/optim/anvil.py
https://github.com/KellerJordan/modded-nanogpt/pull/454
"""

import math

import torch
import triton
import triton.language as tl

# Spectral coefficients by FeSens, METRON-S4. The first Gram matrix is also
# used to compute the normalization, so all four iterations cost 12 GEMMs.
MAPS = (
    (7.775017151621, -20.195650943231, 13.911221575391),
    (3.840920977914, -2.729411406340, 0.496823879409),
    (3.165287260908, -2.266876246176, 0.448736251206),
    (2.269859425581, -1.661139144488, 0.428898680754),
)


def momentum_schedule(i, steps):
    """Rescale the 1,194-step reference's warmup, blending and cooldown by progress."""
    t = 1194 * i / steps
    lookahead = 0.85 + 0.08 * min(t / 240, (1194 - t) / 50, 1.0)
    return (lookahead, lookahead, 1.0) if t < 514 else (lookahead, 0.85, 0.4385)


@triton.jit
def _momentum(Fast, Slow, G, U, Clip, Coef, N, BLOCK: tl.constexpr):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = ix < N
    g = tl.load(G + ix, mask, 0.0).to(tl.float32) * tl.load(Clip)
    f = tl.load(Fast + ix, mask, 0.0)
    s = tl.load(Slow + ix, mask, 0.0)
    f = f + (g - f) * (1.0 - tl.load(Coef + 4))
    s = s + (g - s) * 0.02
    if tl.load(Coef + 2) != 0.0:
        tl.store(Fast + ix, f, mask)
        tl.store(Slow + ix, s, mask)
    v = s + (f - s) * tl.load(Coef + 5)
    u = g + (v - g) * tl.load(Coef + 3)
    tl.store(U + ix, u.to(tl.bfloat16), mask)


def polar(u, fast_polar=False):
    if fast_polar:
        from mlm_training_pipeline.fast_polar import iterate

        return iterate(u, MAPS, schatten4=True)
    tall = u.shape[0] >= u.shape[1]
    for i, (a, b, c) in enumerate(MAPS):
        gram = u.T @ u if tall else u @ u.T
        if i == 0:
            # Fourth root of sum(gram**2) in FP32, with a rounding margin.
            d = torch.linalg.vector_norm(gram, dtype=torch.float32).sqrt() * 1.05 + 1e-6
            u = u / d
            gram = gram / d.square()
        p = torch.addmm(gram, gram, gram, alpha=c, beta=b)
        u = torch.addmm(u, u, p, beta=a) if tall else torch.addmm(u, p, u, beta=a)
    return u


def lane_gain(u, energy, live):
    """Normalize each long-axis index, preserving the matrix's total update norm."""
    dim = 1 if u.shape[0] >= u.shape[1] else 0
    power = torch.linalg.vector_norm(u, dim=dim, dtype=torch.float32).square_() / u.shape[dim]
    energy.lerp_(power, live * 0.1)
    inv = energy.clamp_min(1e-10).rsqrt_()
    ratio = power.sum() / (power * inv.square()).sum().clamp_min(1e-20)
    return inv * ratio.sqrt()


@triton.jit
def _apply(
    P,
    Cache,
    U,
    Slow,
    Gain,
    Coef,
    N,
    Scale,
    C: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.load(Coef + 2) == 0.0:
        return
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = ix < N
    p = tl.load(P + ix, mask, 0.0)
    s = tl.load(Slow + ix, mask, 0.0)
    u = tl.load(U + ix, mask, 0.0).to(tl.float32)
    lane = ix // C if TALL else ix % C
    gain = tl.load(Gain + lane, mask, 0.0)
    decay = tl.where(p * s >= 0.0, tl.load(Coef), 1.0)
    p = p * decay - u * gain * (tl.load(Coef + 1) * Scale)
    tl.store(P + ix, p, mask)
    tl.store(Cache + ix, p.to(tl.bfloat16), mask)


def update_matrix(p, master, fast, slow, energy, clip, coef, fast_polar=False):
    grid = (triton.cdiv(p.numel(), 1024),)
    u = torch.empty_like(p)
    _momentum[grid](fast, slow, p.grad, u, clip, coef, p.numel(), 1024)
    u = polar(u, fast_polar)
    gain = lane_gain(u, energy, coef[0, 2])
    tall = p.shape[0] >= p.shape[1]
    scale = 0.2 * math.sqrt(max(p.shape))
    _apply[grid](master, p, u, slow, gain, coef, p.numel(), scale, p.shape[1], tall, 1024)
