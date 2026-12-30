"""Skip temporary gradient padding in 7,999-token bidirectional attention.

The projection row at position 7,999 is virtual. Rounding, block scale
selection and both packing layouts still include its exact zero gradient.
"""

import triton
import triton.language as tl

from mlm_training_pipeline.fast_kernels import _emit as _round8
from mlm_training_pipeline.fast_nv4_fused import _alloc, _dual


@triton.jit
def _invrot_padded(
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
    # Each projection has one extra row. FlashAttention never sees it.
    # Its dQ/dK/dV are exact zeros, required by both FP4 orientations.
    valid = i % Len != Len - 1
    src = i - i // Len
    p = tl.program_id(2)
    if p == 2:
        j = col + tl.arange(0, BN)
        data = _round8(tl.load(V + src[:, None] * H + j[None, :], valid[:, None], 0.0), D).to(
            tl.float32
        )
    else:
        if p == 0:
            pointer = Q
        else:
            pointer = K
        half = tl.arange(0, BN // 2)
        offset = col + (half // 32) * 64 + half % 32
        idx = src[:, None] * H + offset[None, :]
        a = tl.load(pointer + idx, valid[:, None], 0.0).to(tl.float32)
        b = tl.load(pointer + idx + 32, valid[:, None], 0.0).to(tl.float32)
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


def gradients(q, k, v, cos, sin, scale):
    b, length, heads, d = q.shape
    if (
        d != 64
        or not q.is_contiguous()
        or not k.is_contiguous()
        or not v.is_contiguous()
        or cos.numel() != (length + 1) * d
    ):
        raise ValueError("Malformed unpadded rotary inputs")
    m, h = b * (length + 1), heads * d
    y, s, z, t = _alloc(q, m, h * 3)
    _invrot_padded[(m // 64, h // 128, 3)](
        q, k, v, cos, sin, scale, y, s, z, t, m, h, length + 1, 64, 128, num_warps=8
    )
    return (y, s), (z, t)


def output(y):
    b, length, heads, d = y.shape
    assert y.is_contiguous()
    padded = y.new_empty((b, length + 1, heads, d))
    padded[:, :length].copy_(y)
    padded[:, length].zero_()
    return padded
