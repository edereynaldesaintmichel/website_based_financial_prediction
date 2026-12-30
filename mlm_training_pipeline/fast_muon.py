"""Optional graph-captured Muon update for cached encoder matrices.

Uses PyTorch Muon's Nesterov momentum, BF16 quintic Newton-Schulz iteration
and match_rms_adamw scaling. The two Triton kernels share the global clip
and device schedule with FastAdamW, keeping FP32 momentum and master weights.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _nesterov(M, G, Out, Clip, Coef, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    g = tl.load(G + i, mask, 0.0).to(tl.float32) * tl.load(Clip)
    m = tl.load(M + i, mask, 0.0)
    m = m + (g - m) * 0.05
    # Graph warmup exercises all the matrix products without changing state.
    if tl.load(Coef + 2) != 0.0:
        tl.store(M + i, m, mask)
    tl.store(Out + i, (m + (g - m) * 0.05).to(tl.bfloat16), mask)


@triton.jit
def _apply(P, Cache, Update, Coef, N, Scale, BLOCK: tl.constexpr):
    if tl.load(Coef + 2) == 0.0:
        return
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    p = tl.load(P + i, mask, 0.0)
    update = tl.load(Update + i, mask, 0.0).to(tl.float32)
    p = p * tl.load(Coef) - update * (tl.load(Coef + 1) * Scale)
    tl.store(P + i, p, mask)
    tl.store(Cache + i, p.to(tl.bfloat16), mask)


def polar(u, ns_steps, fast_polar=False):
    if fast_polar:
        from mlm_training_pipeline.fast_polar import iterate

        u.div_(u.norm().clamp_min(1e-7))
        return iterate(u, ((3.4445, -4.775, 2.0315),) * ns_steps)
    transpose = u.size(0) > u.size(1)
    if transpose:
        u = u.T
    u.div_(u.norm().clamp_min(1e-7))
    for _ in range(ns_steps):
        gram = u @ u.T
        poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        u = torch.addmm(u, poly, u, beta=3.4445)
    if transpose:
        u = u.T
    return u.contiguous()


def update_matrix(p, master, momentum, clip, coef, ns_steps, fast_polar=False):
    grid = (triton.cdiv(p.numel(), 1024),)
    u = torch.empty_like(p)
    _nesterov[grid](momentum, p.grad, u, clip, coef, p.numel(), 1024)
    u = polar(u, ns_steps, fast_polar)
    _apply[grid](master, p, u, coef, p.numel(), 0.2 * math.sqrt(max(p.shape)), 1024)
