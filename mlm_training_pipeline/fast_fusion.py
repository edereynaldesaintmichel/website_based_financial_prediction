"""Merge inverse rotary gradients and BF16 inputs into both NVFP4 layouts.

The intermediate E4M3 rounding is intentional. Each orientation still uses
its own 16-value maxima and its own cuBLASLt block-scale arrangement.
"""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_fp8x import quantize as fp8_quantize
from mlm_training_pipeline.fast_kernels import _emit as _round8
from mlm_training_pipeline.fast_nv4_fused import _alloc, _dual


@triton.jit
def _invrot(
    Q,
    K,
    V,
    Cos,
    Sin,
    D,
    Y,
    Sc,
    Z,
    T,
    M: tl.constexpr,
    H: tl.constexpr,
    Len: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    row, col = tl.program_id(0) * BM, tl.program_id(1) * BN
    i = row + tl.arange(0, BM)
    p = tl.program_id(2)
    if p == 2:
        j = col + tl.arange(0, BN)
        data = _round8(tl.load(V + i[:, None] * H + j[None, :]), D).to(tl.float32)
    else:
        if p == 0:
            pointer = Q
        else:
            pointer = K
        half = tl.arange(0, BN // 2)
        offset = col + (half // 32) * 64 + half % 32
        idx = i[:, None] * H + offset[None, :]
        a = tl.load(pointer + idx).to(tl.float32)
        b = tl.load(pointer + idx + 32).to(tl.float32)
        phase = (i[:, None] % Len) * 64 + (half % 32)[None, :]
        c = tl.load(Cos + phase).to(tl.float32)
        s = -tl.load(Sin + phase).to(tl.float32)
        # In the separate kernel the terms multiplied by b are rounded
        # before the fused add. Letting the compiler pick either order
        # can move a BF16 value across an E4M3 rounding threshold.
        a0 = tl.fma(a, c, -b * s)
        a1 = tl.fma(a, s, b * c)
        r = _round8(a0, D).to(tl.float32)
        t = _round8(a1, D).to(tl.float32)
        parts = tl.reshape(tl.join(r, t), (BM, BN // 64, 32, 2))
        data = tl.reshape(tl.permute(parts, (0, 1, 3, 2)), (BM, BN))
    _dual(data, Y, Sc, Z, T, row, col + p * H, M, 3 * H, BM, BN)


def invrot(q, k, v, cos, sin, scale):
    b, length, heads, d = q.shape
    if d != 64 or not (
        q.shape == k.shape == v.shape
        and q.dtype == k.dtype == v.dtype
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        raise ValueError("Expected contiguous 64-dimensional attention heads")
    if (
        cos.numel() != length * d
        or sin.shape != cos.shape
        or not (cos.is_contiguous() and sin.is_contiguous())
    ):
        raise ValueError("Expected a contiguous rotary table shared across heads")
    m, h = b * length, heads * d
    bm, bn, w = 64, 128, 8
    y, s, z, t = _alloc(q, m, h * 3)
    _invrot[(m // bm, h // bn, 3)](
        q, k, v, cos, sin, scale, y, s, z, t, m, h, length, bm, bn, num_warps=w
    )
    return (y, s), (z, t)


@triton.jit
def _cast2(X, D, Y, S, Z, T, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN
    i = row + tl.arange(0, BM)
    j = col + tl.arange(0, BN)
    x = tl.load(X + i[:, None] * N + j[None, :]).to(tl.float32) / tl.load(D)
    q = tl.maximum(-448.0, tl.minimum(x, 448.0)).to(tl.float8e4nv).to(tl.float32)
    _dual(q, Y, S, Z, T, row, col, M, N, BM, BN)


def quantize(x, scales, key):
    """Round cached BF16 operands once and store both FP4 orientations directly."""
    if x.dtype != torch.bfloat16 or key not in scales or scales[key].device != x.device:
        return fp8_quantize(x, scales, key)
    m, n = x.shape
    d = scales[key]
    y, s, z, t = _alloc(x, m, n)
    bm, bn = 32, 64
    _cast2[(m // bm, n // bn)](x, d, y, s, z, t, m, n, bm, bn, num_warps=2)
    return ((y, s), (z, t)), d
