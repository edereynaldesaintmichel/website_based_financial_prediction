"""Apply both rotary maps in-place on the replayed projection, leaving V in situ.

The three views are BSHD with a stride of three rows per token. ATen
FlashAttention supports this directly. The short local backward below
uses the same arithmetic as fast_local._backward with strided inputs.
"""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_local import _delta


@triton.jit
def _rope(X, Cos, Sin, S: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i // (H // 2)
    head = (i // 32) % (H // 64)
    base = j * 3 * H + head * 64 + i % 32
    off = (j % S) * 64 + i % 32
    c = tl.load(Cos + off).to(tl.float32)
    s = tl.load(Sin + off).to(tl.float32)
    for p in tl.static_range(2):
        first = X + base + p * H
        a = tl.load(first).to(tl.float32)
        b = tl.load(first + 32).to(tl.float32)
        # Match SM120's original _rotate kernel. Its Q vector operations
        # contract the product with a. K retains the two rounded products.
        if p == 0:
            tl.store(first, tl.fma(a, c, -b * s))
            tl.store(first + 32, tl.fma(a, s, b * c))
        else:
            tl.store(first, a * c - b * s)
            tl.store(first + 32, b * c + a * s)


def rotate(packed, cos, sin, y):
    b, s, heads, d = y.shape
    assert d == 64 and y.numel() % 1024 == 0 and packed.is_contiguous()
    _rope[(y.numel() // 1024,)](packed, cos, sin, s, heads * d, 512, enable_fp_fusion=False)
    return packed.view(b, s, 3, heads, d).unbind(2)


@triton.jit
def _backward(Q, K, V, G, D, L, DQ, DK, DV, S: tl.constexpr, H: tl.constexpr, KV: tl.constexpr):
    t = tl.program_id(0)
    b = t // (S // 64)
    s = t % (S // 64)
    i = tl.arange(0, 64)
    a = (b // H) * S * H * 64 + (b % H) * 64
    ix = a + (s * 64 + i[:, None]) * H * 64 + i[None, :]
    base = (b // H) * S * H * 192 + (b % H) * 64
    packed = base + (s * 64 + i[:, None]) * H * 192 + i[None, :]
    if KV:
        q = tl.load(K + packed)
        g = tl.load(V + packed)
    else:
        q = tl.load(Q + packed)
        g = tl.load(G + ix)
        d0 = tl.load(D + t * 64 + i)
        l0 = tl.load(L + t * 64 + i)
    accum = tl.full((64, 64), 0.0, tl.float32)
    dv = tl.full((64, 64), 0.0, tl.float32)
    for shift in tl.static_range(-1, 2):
        num = tl.maximum(0, tl.minimum(s + shift, S // 64 - 1))
        jx = a + (num * 64 + i[:, None]) * H * 64 + i[None, :]
        kv = base + (num * 64 + i[:, None]) * H * 192 + i[None, :]
        if KV:
            k = tl.load(Q + kv)
            v = tl.load(G + jx)
            dn = tl.load(D + b * S + num * 64 + i)
            ln = tl.load(L + b * S + num * 64 + i)
        else:
            k = tl.load(K + kv)
            v = tl.load(V + kv)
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
    if not all(x.stride() == (s * h * 192, h * 192, 64, 1) for x in (q, k, v)):
        raise ValueError("Expected three views into [batch, sequence, 3, heads, dim]")
    dq, dk, dv = [torch.empty_like(q, memory_format=torch.contiguous_format) for _ in range(3)]
    delta = torch.empty_like(lse)
    g = do.contiguous()
    _delta[(b * s * h // 64,)](out, g, delta, s, h, 64)
    for kv in (False, True):
        _backward[(b * h * s // 64,)](q, k, v, g, delta, lse, dq, dk, dv, s, h, kv, num_warps=4)
    return dq, dk, dv
