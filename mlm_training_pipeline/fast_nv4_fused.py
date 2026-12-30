"""Fuse BF16 GeGLU, E4M3 rounding and both NVFP4 layouts on SM120.

Compute eight explicitly ordered E2M1 values per word. A pack=4 operation
on separate byte lanes may silently change the element order when Triton
infers the layout from a BF16 input. The full-size tests check every byte
against the separate operations, including the transposed block scales.
"""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_kernels import _emit as _round8


@triton.jit
def _pack_word(vals, elements: tl.constexpr):
    block = tl.reshape(vals, (elements // 8, 2, 2, 2))
    even, odd = tl.split(block)
    e0, e1 = tl.split(even)
    o0, o1 = tl.split(odd)
    v0, v4 = tl.split(e0)
    v1, v5 = tl.split(o0)
    v2, v6 = tl.split(e1)
    v3, v7 = tl.split(o1)
    return tl.inline_asm_elementwise(
        asm="""{
            .reg .b8 v<4>;
            cvt.rn.satfinite.e2m1x2.f32 v0, $2, $1;
            cvt.rn.satfinite.e2m1x2.f32 v1, $4, $3;
            cvt.rn.satfinite.e2m1x2.f32 v2, $6, $5;
            cvt.rn.satfinite.e2m1x2.f32 v3, $8, $7;
            mov.b32 $0, {v0,v1,v2,v3};
        }""",
        constraints="=r,f,f,f,f,f,f,f,f",
        args=[v0, v1, v2, v3, v4, v5, v6, v7],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _write(x, Y, S, row, col, N: tl.constexpr, Rows: tl.constexpr, Cols: tl.constexpr):
    block = tl.reshape(x, (Rows * Cols // 16, 16))
    peak = tl.max(tl.abs(block), 1)
    scale = tl.maximum(peak * (1 / 6), 1 / 512).to(tl.float8e4nv)
    v = block * (1.0 / scale.to(tl.float32))[:, None]
    i = row + tl.arange(0, Rows)
    q = _pack_word(v, Rows * Cols)
    j = col // 8 + tl.arange(0, Cols // 8)
    dest = Y.to(tl.pointer_type(tl.uint32))
    tl.store(dest + i[:, None] * (N // 8) + j[None, :], tl.reshape(q, (Rows, Cols // 8)))
    k = col // 16 + tl.arange(0, Cols // 16)
    off = (i // 128) * (N * 8) + (i % 32) * 16 + ((i % 128) // 32) * 4
    idx = off[:, None] + (k // 4 * 512 + k % 4)[None, :]
    tl.store(S + idx, tl.reshape(scale, (Rows, Cols // 16)))


@triton.jit
def _dual(
    x,
    Y,
    S,
    Z,
    T,
    row,
    col,
    M: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    _write(x, Y, S, row, col, N, BM, BN)
    _write(tl.trans(x), Z, T, col, row, M, BN, BM)


@triton.jit
def _gl(
    X,
    DY,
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
    row, col = tl.program_id(0) * BM, tl.program_id(1) * BN
    i, j = row + tl.arange(0, BM), col + tl.arange(0, BN)
    ix = i[:, None] * (2 * N) + j[None, :]
    x = tl.load(X + ix).to(tl.float32)
    g = tl.load(X + ix + N).to(tl.float32)
    cdf = 0.5 + 0.5 * tl.erf(x * 0.7071067811865476)
    act = (x * cdf).to(tl.bfloat16).to(tl.float32)
    if DY is not None:
        dy = tl.load(DY + i[:, None] * N + j[None, :]).to(tl.float32)
        dx = cdf + 0.3989422804014327 * x * tl.exp(-0.5 * x * x)
        a = _round8((dy * g).to(tl.bfloat16).to(tl.float32) * dx, D).to(tl.float32)
        b = _round8(dy * act, D).to(tl.float32)
        _dual(a, Y, S, Z, T, row, col, M, 2 * N, BM, BN)
        _dual(b, Y, S, Z, T, row, col + N, M, 2 * N, BM, BN)
    else:
        y = _round8(act * g, D).to(tl.float32)
        _dual(y, Y, S, Z, T, row, col, M, N, BM, BN)


def _alloc(x, m, n):
    if m % 128 or n % 128 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("Expected contiguous, aligned BF16 projection data")
    y = x.new_empty((m, n // 2), dtype=torch.uint8)
    s = x.new_empty((m, n // 16), dtype=torch.float8_e4m3fn)
    z = x.new_empty((n, m // 2), dtype=torch.uint8)
    t = x.new_empty((n, m // 16), dtype=torch.float8_e4m3fn)
    return y, s, z, t


def geglu(x, dy, scale):
    m, n = x.shape
    n //= 2
    if n % 128 or (dy is not None and not dy.is_contiguous()):
        raise ValueError("Expected aligned contiguous GeGLU data")
    bm, bn, w = 64, 128, 4
    y, s, z, t = _alloc(x, m, n if dy is None else 2 * n)
    _gl[(m // bm, n // bn)](x, dy, scale, y, s, z, t, m, n, bm, bn, num_warps=w)
    return (y, s), (z, t)
