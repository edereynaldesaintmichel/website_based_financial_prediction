"""Experimental global subspace correction for a striped MuonH update.

A sampled right basis gets one power iteration on the original momentum.
Use inexpensive 64-row polar approximations only on its residual, and restore
the global component after projecting out residual leakage.
"""

import math

import torch
import triton
import triton.language as tl

from mlm_training_pipeline import fast_muon
from mlm_training_pipeline.fast_mm import bf16_mm


@triton.jit
def _gram_transform(G, Out, K: tl.constexpr, STEPS: tl.constexpr):
    idx = tl.arange(0, K)
    offsets = tl.program_id(0) * K * K + idx[:, None] * K + idx[None, :]
    dot = tl.load(G + offsets).to(tl.float32)
    eye = (idx[:, None] == idx[None, :]).to(tl.float32)
    denom = tl.maximum(tl.sum(dot * eye), 1e-20)
    h = dot / denom + 2e-4 * eye
    transform = eye
    for step in tl.static_range(STEPS):
        g = h.to(tl.bfloat16)
        polynomial = (3.4445 * eye - 4.775 * h + 2.0315 * tl.dot(g, g)).to(tl.bfloat16)
        transform = tl.dot(polynomial, transform.to(tl.bfloat16))
        if step + 1 < STEPS:
            t = tl.dot(polynomial, g).to(tl.bfloat16)
            new = tl.dot(t, tl.trans(polynomial))
            h = 0.5 * (new + tl.trans(new))
    tl.store(Out + offsets, (transform * tl.rsqrt(denom)).to(tl.bfloat16))


def stripe(u, steps, k=64):
    m, n = u.shape
    y = u.view(m // k, k, n)
    gram = torch.bmm(y, y.mT)
    proj = torch.empty_like(gram)
    _gram_transform[(gram.shape[0],)](gram, proj, k, steps, num_warps=4)
    return torch.bmm(proj, y).reshape(m, n)


def _basis(x, steps):
    # These inputs are disposable. fast_muon.polar normalizes them in place.
    y = fast_muon.polar(x, steps, True)
    # Refine the quintic's deliberately loose singular-value envelope before
    # using the result as a projector.
    if y.size(0) > y.size(1):
        return bf16_mm(y, bf16_mm(y.T, y), y, alpha=-0.5, beta=1.5)
    return bf16_mm(bf16_mm(y, y.T), y, y, alpha=-0.5, beta=1.5)


def polar(x, steps, rank=256):
    """Approximate a tall BF16 polar factor without forming an n by n Gram."""
    m, n = x.shape
    if m < n or m % 64 or rank < 64 or rank % 64:
        raise ValueError("Cross polar requires tall, 64-row-aligned input and a supported rank")
    if n <= rank:
        # The numeric decoder has just 128 columns in channel order. Its
        # entire range already fits in the subspace. Use the full polar map.
        return fast_muon.polar(x.clone(), steps, True)
    index = torch.arange(rank, device=x.device) * m // rank
    q = _basis(x.index_select(0, index), steps)
    p = _basis(bf16_mm(x, q.T), steps)
    q = _basis(bf16_mm(p.T, x), steps)
    y = bf16_mm(x, q.T)
    u = stripe(bf16_mm(y, q, x, alpha=-1.0), steps)
    p = _basis(y, steps)
    # Stripe outputs have m unit rows, while a tall polar has n unit columns.
    # Match their RMS before the usual MuonH projection and calibration.
    correction = bf16_mm(u, q.T, p, alpha=-1.0, beta=math.sqrt(m / n))
    return bf16_mm(correction, q, u)
