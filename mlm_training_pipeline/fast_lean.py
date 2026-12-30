"""Triton kernels for the approximate 32 × 128 MuonH variants.

Momentum and the five local polar products share a single kernel.
Rapid64 also packs both factor deltas into one matrix product and
reconstructs the Q/K projection from sufficient statistics.
"""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline import fast_muonh


@triton.jit
def _rotate_per_tile(x, w, ww, strength):
    coeff = tl.minimum(tl.sum(x * w, 1) / ww, 0.0) * (2.0 * strength)
    y = x - coeff[:, None] * w
    normal = tl.sqrt(tl.sum(x * x, 1) / tl.maximum(tl.sum(y * y, 1), 1e-30))
    return y * normal[:, None]


@triton.jit
def _prepolar(
    W,
    G,
    F,
    S,
    U,
    Coef,
    Clip,
    Depth,
    N,
    M: tl.constexpr,
    K: tl.constexpr,
    STEPS: tl.constexpr,
    Width: tl.constexpr = 0,
    GradStride: tl.constexpr = 0,
):
    if Width:
        # Keep neighbouring channel tiles together in the flattened grid.
        row = tl.program_id(0) // (Width // K) * M + tl.arange(0, M)
        col = tl.program_id(0) % (Width // K) * K + tl.arange(0, K)
        i = row[:, None] * Width + col[None, :]
    else:
        row = tl.program_id(0) * M + tl.arange(0, M)
        col = tl.program_id(1) * K + tl.arange(0, K)
        i = row[:, None] * N + col[None, :]
    if GradStride:
        # Writer gradients are stored across rows. Transpose just this tile.
        raw = tl.trans(tl.load(G + col[:, None] * GradStride + row[None, :]))
    else:
        raw = tl.load(G + i)
    g = raw.to(tl.float32) * tl.load(Clip)
    w = tl.load(W + i)
    f = tl.load(F + i).to(tl.float32)
    s = tl.load(S + i).to(tl.float32)
    f = g + (f - g) * tl.load(Coef + 4)
    s = g + (s - g) * tl.load(Coef + 5)
    if tl.load(Coef + 2) != 0.0:
        tl.store(F + i, f)
        tl.store(S + i, s)
    ww = tl.sum(w * w, 1) + 1e-8
    slow = _rotate_per_tile(s, w, ww, 0.04)
    mid = slow + (f - slow) * tl.load(Coef + 6)
    v = _rotate_per_tile(g + 0.95 * (mid - g), w, ww, 0.035 * Depth * tl.load(Coef + 7))
    xf = v.to(tl.bfloat16).to(tl.float32)
    norm2 = tl.sum(xf * xf)
    x = (xf * tl.rsqrt(tl.maximum(norm2, 1e-20))).to(tl.bfloat16)
    for _ in tl.static_range(STEPS):
        gf = tl.dot(x, tl.trans(x))
        gram = gf.to(tl.bfloat16)
        poly = (tl.dot(gram, gram) * 2.0315 - 4.775 * gf).to(tl.bfloat16)
        x = (tl.dot(poly, x) + x.to(tl.float32) * 3.4445).to(tl.bfloat16)
    tl.store(U + i, x)


def prepolar(w, g, state, u, coef, clip, depth, steps, m=32, k=128):
    rows, cols = u.shape
    if rows % m or cols % k:
        raise ValueError("Fused local polar needs aligned matrix dimensions")
    _prepolar[(rows // m, cols // k)](
        w, g, state.fast, state.slow, u, coef, clip, depth, cols, m, k, steps, num_warps=4
    )


@triton.jit
def _combine_finish(
    W, P, U, AB, Totals, Coef, Audit, Depth, Scale, N: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    ix = i * N + col
    mask = col < N
    w = tl.load(W + ix, mask, 0.0)
    u = tl.load(U + ix, mask, 0.0).to(tl.float32)
    ab = tl.load(AB + ix, mask, 0.0).to(tl.float32)
    ww = tl.sum(w * w, 0) + 1e-8
    u = fast_muonh._rotate(u, w, ww, 0.065 * Depth * tl.load(Coef + 7))
    u *= tl.load(Coef + 1) * Scale * tl.sqrt(N / tl.maximum(tl.sum(u * u, 0), 1e-20))
    r = tl.sum(u * w, 0) / ww
    direct = u - r * w
    mixed = tl.where(direct * ab < 0.0, 0.72 * direct - 0.18 * ab, direct)
    corrected = mixed - (tl.sum(mixed * w, 0) / ww) * w
    v = corrected + ab
    tl.store(Totals + 3 * i, tl.sum(v * v, 0))
    tl.store(Totals + 3 * i + 1, tl.sum(ab * ab, 0))
    tl.store(Totals + 3 * i + 2, tl.sum(corrected * corrected, 0))
    if tl.load(Coef + 2) != 0.0:
        previous = tl.load(Audit)
        step = v * tl.where(previous > 0.0, previous, 1.0) + w * tl.where(r < 0.0, 0.5 * r, r)
        out = (w - step) * tl.where(step * w > 0.0, tl.load(Coef), 1.0)
        tl.store(W + ix, out, mask)
        if P is not None:
            tl.store(P + ix, out.to(tl.bfloat16), mask)


@triton.jit
def _pack_factor(
    X,
    M,
    V,
    G,
    Out,
    Clip,
    Coef,
    Gamma: tl.constexpr,
    Rank: tl.constexpr,
    IsA: tl.constexpr,
    Rows: tl.constexpr,
):
    row = tl.program_id(0) * Rows + tl.arange(0, Rows)
    col = tl.arange(0, Rank)
    ix = row[:, None] * Rank + col[None, :]
    x = tl.load(X + ix)
    m = tl.load(M + ix).to(tl.float32)
    v = tl.load(V + ix).to(tl.float32)
    g = tl.load(G + ix).to(tl.float32) * (Gamma * tl.load(Clip))
    diff = g - m
    m += 0.05 * diff
    v = 0.9 * v + 0.1 * diff * diff
    u = (m + 0.05 * (g - m)) * tl.rsqrt(v + 1.0e-20)
    xx = tl.maximum(tl.sum(x * x, 1), 1.0e-20)
    u *= tl.sqrt(xx / tl.maximum(tl.sum(u * u, 1), 1.0e-20))[:, None]
    coeff = tl.sum(u * x, 1) / xx
    radial = coeff[:, None] * x
    brake = tl.where(coeff < 0.0, 0.5, 1.0)
    direction = tl.load(Coef + 3) * (0.78 * (u - radial) + 0.28 * brake[:, None] * radial)
    decay = 0.5 * (1.0 - tl.load(Coef))
    delta = direction + tl.where(direction * x > 0.0, decay * x, 0.0)
    active = tl.load(Coef + 2) != 0.0
    if active:
        tl.store(X + ix, x - delta)
        tl.store(M + ix, m)
        tl.store(V + ix, v)
    delta = tl.where(active, delta, 0.0)
    output = row[:, None] * Rank * 2 + col[None, :]
    if IsA:
        tl.store(Out + output, delta.to(tl.bfloat16))
        tl.store(Out + output + Rank, (x - delta).to(tl.bfloat16))
    else:
        tl.store(Out + output, x.to(tl.bfloat16))
        tl.store(Out + output + Rank, delta.to(tl.bfloat16))


def packed_operands(p, state, clip, coef):
    from mlm_training_pipeline.fast_mm import bf16_mm

    rank = state.rank
    if rank != 64 or any(f.numel() % 256 for f in (state.a, state.b)):
        raise ValueError("Rapid64 needs complete groups of four rank-64 branches")

    # Delta(A @ B.T) = dA @ B_old.T + A_new @ dB.T.
    # Adjacent columns hold [dA, A_new] and [B_old, dB].
    def transform(x, m, v, g, left):
        out = torch.empty(x.shape[0], x.shape[1] * 2, device=x.device, dtype=torch.bfloat16)
        rows = 256 // rank
        _pack_factor[(x.numel() // 256,)](
            x, m, v, g, out, clip, coef, state.gamma, rank, left, rows, num_warps=2
        )
        return out

    ga = bf16_mm(p.grad, state.b.bfloat16())
    gb = bf16_mm(p.grad.T, state.a.bfloat16())
    a = transform(state.a, state.ma, state.va, ga, True)
    b = transform(state.b, state.mb, state.vb, gb, False)
    return a, b


def packed(p, state, clip, coef, transpose):
    from mlm_training_pipeline.fast_mm import bf16_mm

    a, b = packed_operands(p, state, clip, coef)
    return bf16_mm(b, a.T, alpha=state.gamma) if transpose else bf16_mm(a, b.T, alpha=state.gamma)


@triton.jit
def _head(W, U, AB, V, Rad, Stats, Coef, Depth, Scale, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    ix = i * N + col
    mask = col < N
    w = tl.load(W + ix, mask, 0.0)
    u = tl.load(U + ix, mask, 0.0).to(tl.float32)
    ab = tl.load(AB + ix, mask, 0.0).to(tl.float32)
    ww = tl.sum(w * w, 0) + 1e-8
    u = fast_muonh._rotate(u, w, ww, 0.065 * Depth * tl.load(Coef + 7))
    u *= tl.load(Coef + 1) * Scale * tl.sqrt(N / tl.maximum(tl.sum(u * u, 0), 1e-20))
    r = tl.sum(u * w, 0) / ww
    direct = u - r * w
    mixed = tl.where(direct * ab < 0.0, 0.72 * direct - 0.18 * ab, direct)
    v = mixed + ab
    tl.store(V + ix, v, mask)
    tl.store(Rad + i, tl.where(r < 0.0, 0.5 * r, r))
    tl.store(Stats + 6 * i, tl.sum(mixed * w, 0))
    tl.store(Stats + 6 * i + 1, tl.sum(v * w, 0))
    tl.store(Stats + 6 * i + 2, ww)
    tl.store(Stats + 6 * i + 3, tl.sum(v * v, 0))
    tl.store(Stats + 6 * i + 4, tl.sum(ab * ab, 0))
    tl.store(Stats + 6 * i + 5, tl.sum(mixed * mixed, 0))


@triton.jit
def _head_project(Stats, Totals, Coeff, QKRows: tl.constexpr, Head: tl.constexpr):
    i = tl.program_id(0) * Head + tl.arange(0, Head)
    d = tl.load(Stats + 6 * i)
    v = tl.load(Stats + 6 * i + 1)
    w = tl.load(Stats + 6 * i + 2)
    c = tl.where(i < QKRows, tl.sum(d, 0) / tl.sum(w, 0), d / w)
    tl.store(Coeff + i, c)
    tl.store(Totals + 3 * i, tl.load(Stats + 6 * i + 3) + c * (c * w - 2.0 * v))
    tl.store(Totals + 3 * i + 1, tl.load(Stats + 6 * i + 4))
    tl.store(Totals + 3 * i + 2, tl.load(Stats + 6 * i + 5) + c * (c * w - 2.0 * d))


@triton.jit
def _head_update(W, P, V, Rad, Coeff, Coef, Audit, N: tl.constexpr, BLOCK: tl.constexpr):
    if tl.load(Coef + 2) == 0.0:
        return
    i = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    ix = i * N + col
    mask = col < N
    w = tl.load(W + ix, mask, 0.0)
    v = tl.load(V + ix, mask, 0.0).to(tl.float32)
    step = (v - tl.load(Coeff + i) * w) * tl.load(Audit) + tl.load(Rad + i) * w
    out = (w - step) * tl.where(step * w > 0.0, tl.load(Coef), 1.0)
    tl.store(W + ix, out, mask)
    tl.store(P + ix, out.to(tl.bfloat16), mask)
