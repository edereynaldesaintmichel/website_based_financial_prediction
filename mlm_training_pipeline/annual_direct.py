"""Pack the BF16 GeGLU product into NVFP4 using the current tensor peak."""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline import fast_nv4_fused as nv


@triton.jit
def _product_max(X, H, Peaks, N: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    ix = i + i // N * N
    a = tl.load(X + ix).to(tl.float32)
    b = tl.load(X + ix + N).to(tl.float32)
    g = (
        (a * (0.5 + 0.5 * tl.erf(a * 0.7071067811865476)))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    v = (g * b).to(tl.bfloat16)
    tl.store(H + i, v)
    tl.store(Peaks + pid, tl.max(tl.abs(v.to(tl.float32)), 0))


@triton.jit
def _current_scale(Peaks, D, Stats, K: tl.constexpr, B: tl.constexpr):
    i = tl.arange(0, B)
    peak = tl.max(tl.load(Peaks + i, i < K, 0.0), 0)
    # Power of two: exact rescaling in FP32. 2560 < 448 * 6.
    d = tl.exp2(tl.ceil(tl.log2(tl.maximum(peak / 2560.0, 1.0e-30))))
    tl.store(D, d)
    if Stats is not None:
        tl.store(Stats, peak)
        tl.store(Stats + 1, peak / (d * (448.0 * 6.0)))


@triton.jit
def _sample_zeros(H, Y, Stats, M: tl.constexpr, N: tl.constexpr):
    # Read 64 contiguous values in each of 32 rows spread across the batch.
    i = tl.arange(0, 2048)
    row = (2 * (i // 64) + 1) * M // 64
    j = row * N + ((i // 64) * 37 % (N // 64)) * 64 + i % 64
    nz = tl.load(H + j) != 0.0
    packed = tl.load(Y + j // 2).to(tl.int32)
    zero = ((packed >> ((j % 2) * 4)) & 7) == 0
    tl.store(Stats + 2, tl.sum(nz.to(tl.int32), 0))
    tl.store(Stats + 3, tl.sum((nz & zero).to(tl.int32), 0))


@triton.jit
def _direct(
    H,
    D,
    Y,
    S,
    Z,
    T,
    M: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN
    i = row + tl.arange(0, BM)
    j = col + tl.arange(0, BN)
    x = tl.load(H + i[:, None] * N + j[None, :]).to(tl.float32) / tl.load(D)
    nv._dual(x, Y, S, Z, T, row, col, M, N, BM, BN)


def product(x, scale, stats=None):
    m, n2 = x.shape
    n = n2 // 2
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and n2 % 256 == m % 128 == 0
    h = x.new_empty((m, n))
    size = m * n // 1024
    peaks = x.new_empty(size, dtype=torch.float32)
    _product_max[(size,)](x, h, peaks, n, 1024, num_warps=4)
    _current_scale[(1,)](
        peaks, scale, stats, size, triton.next_power_of_2(size), num_warps=8
    )
    return h


def pack(h, scale, stats=None):
    m, n = h.shape
    y, s, z, t = nv._alloc(h, m, n)
    _direct[(m // 64, n // 128)](h, scale, y, s, z, t, m, n, 64, 128, num_warps=4)
    if stats is not None:
        _sample_zeros[(1,)](h, y, stats, m, n)
    return (y, s), (z, t)
