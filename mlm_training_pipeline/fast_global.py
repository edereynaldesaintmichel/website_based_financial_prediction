"""Full-matrix MuonH polar iterations with symmetric BF16 or FP8 products.

The lower-triangle mirroring is inspired by the nanoGPT speedrun
polar_express kernels. See results/ettin_speed/POLAR.md for the probe.
"""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_fp8x import _cast
from mlm_training_pipeline.fast_mm import bf16_mm, fp8_addmm, mm


@triton.jit
def _triangular(
    X,
    Out,
    K,
    Alpha,
    Beta,
    N: tl.constexpr,
    TALL: tl.constexpr,
    B: tl.constexpr,
    BK: tl.constexpr,
    PARTS: tl.constexpr,
):
    t = tl.program_id(0) // PARTS
    stripe = tl.program_id(0) % PARTS
    row = ((tl.sqrt((8 * t + 1).to(tl.float32)) - 1.0) * 0.5 + 1e-6).to(tl.int32)
    col = t - row * (row + 1) // 2
    r = row * B + tl.arange(0, B)
    s = col * B + stripe * (B // PARTS) + tl.arange(0, B // PARTS)
    acc = tl.full((B, B // PARTS), 0.0, tl.float32)
    for i in tl.range(K // BK):
        k = i * BK + tl.arange(0, BK)
        if TALL:
            left = tl.load(X + k[:, None] * N + r[None, :])
            right = tl.load(X + k[:, None] * N + s[None, :])
            acc = tl.dot(tl.trans(left), right, acc)
        else:
            left = tl.load(X + r[:, None] * K + k[None, :])
            right = tl.load(X + s[:, None] * K + k[None, :])
            acc = tl.dot(left, tl.trans(right), acc)
    offsets = r[:, None] * N + s[None, :]
    if Beta != 0.0:
        acc = acc * Alpha + tl.load(X + offsets).to(tl.float32) * Beta
    out = acc.to(tl.bfloat16)
    tl.store(Out + offsets, out)
    if row != col:
        tl.store(Out + s[:, None] * N + r[None, :], tl.trans(out))


def syrk(x, poly=False):
    k, n = x.shape
    if (
        k < n
        or k % 64
        or n % 64
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or (poly and k != n)
    ):
        raise ValueError("Expected aligned contiguous matrix")
    count = n // 64
    out = x.new_empty(n, n)
    _triangular[(count * (count + 1) // 2,)](
        x,
        out,
        k,
        2.0315,
        -4.775 if poly else 0.0,
        n,
        not poly and k > n,
        64,
        64,
        1,
        num_warps=4,
        num_stages=3,
    )
    return out


def _q(x, d):
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _cast[(triton.cdiv(x.numel(), 1024),)](x, out, d, x.numel(), 1024)
    return out


def polar(x, steps, mode):
    x.div_(x.norm().clamp_min(1e-7))
    rows, cols = x.shape
    if rows < cols:
        raise ValueError("Need tall or square oriented channels")
    if mode == "fp8full":
        # Scale by powers of two. Early normalized inputs have small magnitude.
        # The quantizer clamps outliers before E4M3 conversion.
        later = torch.full((), 1.0 / 256, device=x.device, dtype=torch.float32)
        d0 = torch.full((), 1.0 / 4096, device=x.device, dtype=torch.float32)
        d1 = torch.full((), 1.0 / 1024, device=x.device, dtype=torch.float32)
        dp = torch.full((), 1.0 / 128, device=x.device, dtype=torch.float32)
    for i in range(steps):
        if mode == "fp8full":
            d = d0 if i == 0 else d1 if i == 1 else later
            q = _q(x, d)
            gram = mm(q.T, q, d, d)
            g = _q(gram, later)
            poly = fp8_addmm(g, g, later, later, gram, alpha=2.0315, beta=-4.775)
            x = fp8_addmm(q, _q(poly, dp), d, dp, x, beta=3.4445)
        else:
            gram = syrk(x)
            poly = syrk(gram, True)
            x = (
                bf16_mm(x, poly, x, beta=3.4445)
                if rows > cols
                else bf16_mm(poly, x, x, beta=3.4445)
            )
    return x
