"""Single-GPU adaptation of the bilinear residual branches in nanoGPT PR 458.

The optimizer stores W = W_base + gamma * A @ B.T as its ordinary full
master weight. Each branch contributes the *change* in its product, so
W_base need not be materialized. A and B concatenate independent branches
along the rank axis. Both factors have contiguous rows for channel updates.

Instead of the original multi-GPU covariance matrices, maintain diagonal
second moments of the innovation (gradient minus previous momentum). The
hidden layer's main update and the cautious combination live in the caller.
"""

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_mm import bf16_mm


@dataclass
class BiRes:
    a: torch.Tensor
    b: torch.Tensor
    ma: torch.Tensor
    mb: torch.Tensor
    va: torch.Tensor
    vb: torch.Tensor
    gamma: float
    rank: int


@torch.no_grad()
def make_state(master, *, mlp, seed, rank=64):
    """Use disjoint initial column supports, preserving exactly zero residual."""
    if master.ndim != 2 or master.dtype != torch.float32:
        raise ValueError("BiRes requires an FP32 master matrix")
    if rank < 4 or rank > 256 or rank & (rank - 1):
        raise ValueError("BiRes rank must be a power of two in [4, 256]")
    m, n = master.shape
    branches = 6 if mlp else 3
    # QKV is three separate square maps packed along the row dimension.
    if not mlp and m == 3 * n:
        left = rank // 2
    else:
        left = rank * (3 if m > n else 1 if m < n else 2) // 4
    gen = torch.Generator(device=master.device).manual_seed(int(seed))
    sigma = (master.norm() / math.sqrt(min(m, n))).sqrt()
    slots = torch.arange(branches * rank, device=master.device) % rank

    def factor(rows, active):
        z = torch.randn(
            rows, branches * rank, device=master.device, dtype=torch.float32, generator=gen
        )
        z.mul_((sigma * active) / z.norm(dim=0).clamp_min_(1e-12))
        return z

    a = factor(m, slots < left)
    b = factor(n, slots >= left)
    return BiRes(
        a,
        b,
        torch.zeros_like(a),
        torch.zeros_like(b),
        torch.zeros_like(a),
        torch.zeros_like(b),
        0.28 / math.sqrt(branches),
        rank,
    )


@triton.jit
def _factor(X, M, V, G, Delta, Updated, Clip, Coef, Gamma: tl.constexpr, Rank: tl.constexpr):
    # One branch/neuron per program. Compute the diagonal approximation,
    # separate tangent and radial motion and emit a BF16 product operand.
    i = tl.program_id(0) * Rank + tl.arange(0, Rank)
    x = tl.load(X + i)
    m = tl.load(M + i)
    v = tl.load(V + i)
    g = tl.load(G + i).to(tl.float32) * (Gamma * tl.load(Clip))
    innovation = g - m
    m += 0.05 * innovation
    v = 0.90 * v + 0.10 * innovation * innovation
    u = (m + 0.05 * (g - m)) * tl.rsqrt(v + 1e-20)
    x2 = tl.maximum(tl.sum(x * x, 0), 1e-20)
    u *= tl.sqrt(x2 / tl.maximum(tl.sum(u * u, 0), 1e-20))
    coeff = tl.sum(u * x, 0) / x2
    radial = coeff * x
    brake = tl.where(coeff < 0, 0.5, 1.0)
    rel = tl.load(Coef + 3)
    direction = rel * (0.78 * (u - radial) + 0.28 * brake * radial)
    decay = 0.5 * (1.0 - tl.load(Coef))
    delta = direction + tl.where(direction * x > 0, decay * x, 0.0)
    active = tl.load(Coef + 2) != 0.0
    if active:
        tl.store(X + i, x - delta)
        tl.store(M + i, m)
        tl.store(V + i, v)
    delta = tl.where(active, delta, 0.0)
    tl.store(Delta + i, delta.to(tl.bfloat16))
    if Updated is not None:
        tl.store(Updated + i, (x - delta).to(tl.bfloat16))


@torch.no_grad()
def update(p, master, state, clip, coef, *, transpose=False):
    """Return old minus new residual in weight units, without changing W.

    The caller subtracts this direction alongside its primary update. The
    first coefficient row holds decay, LR, active marker and relative LR.
    """
    if master.shape != p.shape or coef.ndim != 2 or coef.shape[1] < 4:
        raise ValueError("Expected matching matrix shapes and four schedule coefficients")
    a = state.a.bfloat16()
    b = state.b.bfloat16()
    # Evaluate both factor gradients at the same pre-update point.
    ga = bf16_mm(p.grad, b)
    gb = bf16_mm(p.grad.T, a)
    da = torch.empty_like(a)
    db = torch.empty_like(b)
    rank = state.rank
    _factor[(a.numel() // rank,)](
        state.a, state.ma, state.va, ga, da, a, clip, coef[0], state.gamma, rank, num_warps=1
    )
    _factor[(b.numel() // rank,)](
        state.b, state.mb, state.vb, gb, db, None, clip, coef[0], state.gamma, rank, num_warps=1
    )
    # A_old B_old.T - A_new B_new.T = dA B_old.T + A_new dB.T.
    # Computing each small change avoids subtracting nearly equal BF16 matrices.
    if transpose:
        first = bf16_mm(b, da.T, alpha=state.gamma)
        return bf16_mm(db, a.T, first, alpha=state.gamma)
    first = bf16_mm(da, b.T, alpha=state.gamma)
    return bf16_mm(a, db.T, first, alpha=state.gamma)
