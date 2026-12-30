"""Backward for 512-token bidirectional FlashAttention with 64 neighbors on each side.

Each program owns one 64-position tile and either dQ or both dK and dV.
Every row attends to the whole central tile and one triangle of each
neighbor. Queries and keys have the same window, so the transposed traversal
uses the same masks. No gradient atomics or dQ scratch buffer are needed.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _delta(O, G, D, S: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr):
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    off = i[:, None] * 64 + tl.arange(0, 64)[None, :]
    o = tl.load(O + off).to(tl.float32)
    g = tl.load(G + off).to(tl.float32)
    # Data are BSHD. Match the BHS layout of FlashAttention's logsumexp.
    out = (i // (H * S)) * H * S + (i % H) * S + (i // H) % S
    tl.store(D + out, tl.sum(o * g, 1))


@triton.jit
def _backward(Q, K, V, G, D, L, DQ, DK, DV, S: tl.constexpr, H: tl.constexpr, KV: tl.constexpr):
    t = tl.program_id(0)
    b = t // (S // 64)
    s = t % (S // 64)
    i = tl.arange(0, 64)
    a = (b // H) * S * H * 64 + (b % H) * 64
    ix = a + (s * 64 + i[:, None]) * H * 64 + i[None, :]
    if KV:
        q = tl.load(K + ix)
        g = tl.load(V + ix)
    else:
        q = tl.load(Q + ix)
        g = tl.load(G + ix)
        d0 = tl.load(D + t * 64 + i)
        l0 = tl.load(L + t * 64 + i)
    accum = tl.full((64, 64), 0.0, tl.float32)
    dv = tl.full((64, 64), 0.0, tl.float32)
    for shift in tl.static_range(-1, 2):
        num = tl.maximum(0, tl.minimum(s + shift, S // 64 - 1))
        jx = a + (num * 64 + i[:, None]) * H * 64 + i[None, :]
        if KV:
            k = tl.load(Q + jx)
            v = tl.load(G + jx)
            dn = tl.load(D + b * S + num * 64 + i)
            ln = tl.load(L + b * S + num * 64 + i)
        else:
            k = tl.load(K + jx)
            v = tl.load(V + jx)
        scores = tl.dot(q, tl.trans(k))
        dp = tl.dot(g, tl.trans(v))
        if shift == -1:
            scores = tl.where((i[:, None] <= i[None, :]) & (s > 0), scores, -float("inf"))
        elif shift == 1:
            scores = tl.where((i[:, None] >= i[None, :]) & (s + 1 < S // 64), scores, -float("inf"))
        # FlashAttention returns natural logs. Convert to log2 and apply
        # the standard scale 1 / sqrt(64) to the QK dot products.
        if KV:
            p = tl.exp2(scores * 0.18033688011112042 - ln[None, :] * 1.4426950408889634)
            ds = p * (dp - dn[None, :])
            dv = tl.dot(p.to(tl.bfloat16), v, dv)
        else:
            p = tl.exp2(scores * 0.18033688011112042 - l0[:, None] * 1.4426950408889634)
            ds = p * (dp - d0[:, None])
        accum = tl.dot(ds.to(tl.bfloat16), k, accum)
    if KV:
        tl.store(DK + ix, accum * 0.125)
        tl.store(DV + ix, dv)
    else:
        tl.store(DQ + ix, accum * 0.125)


def gradients(q, k, v, out, lse, do):
    b, s, h, d = q.shape
    if not (d == 64 and s == 512 and lse.shape == (b, h, s) and lse.is_contiguous()):
        raise ValueError("Unsupported attention shape")
    dq, dk, dv = [torch.empty_like(q) for _ in range(3)]
    delta = torch.empty_like(lse)
    g = do.contiguous()
    _delta[(b * s * h // 64,)](out, g, delta, s, h, 64)
    for kv in (False, True):
        _backward[(b * h * s // 64,)](q, k, v, g, delta, lse, dq, dk, dv, s, h, kv, num_warps=4)
    return dq, dk, dv
