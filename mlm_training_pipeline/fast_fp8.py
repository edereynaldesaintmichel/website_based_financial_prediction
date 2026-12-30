"""Optional Blackwell experiment. Keep optimizer, residuals and both heads in normal precision."""

import torch
import triton
import triton.language as tl


@triton.jit
def _cast_transpose(
    X, Y, Z, D, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, M: tl.constexpr
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    idx = r[:, None] * N + c[None, :]
    x = tl.load(X + idx).to(tl.float32) / tl.load(D)
    v = tl.maximum(-448.0, tl.minimum(x, 448.0)).to(tl.float8e4nv)
    tl.store(Y + idx, v)
    tl.store(Z + c[:, None] * M + r[None, :], tl.trans(v))


def quantize(x, scales, key):
    # SM120 Triton 3.6 miscompiles the dual-store transpose for FP32 sources.
    x = x.bfloat16()
    m, n = x.shape
    assert x.is_contiguous() and m % 64 == 0 and n % 64 == 0
    # Warmup measures scales. A factor of 3.5 allows larger values on later batches.
    if key not in scales:
        scales[key] = x.detach().abs().amax().float().clamp_min(1e-10) / 128
    d = scales[key]
    y = x.new_empty((m, n), dtype=torch.float8_e4m3fn)
    z = x.new_empty((n, m), dtype=torch.float8_e4m3fn)
    _cast_transpose[(m // 64, n // 64)](x, y, z, d, n, 64, 64, m)
    return y, z, d


def dot(a, b, da, db):
    return torch._scaled_mm(a, b.T, da, db, out_dtype=torch.bfloat16, use_fast_accum=True)


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, scales):
        a, at, da = quantize(x.flatten(0, 1), scales, "x")
        b, bt, db = quantize(w, scales, "w")
        ctx.save_for_backward(at, bt, da, db)
        ctx.scales = scales
        ctx.shape = x.shape
        return dot(a, b, da, db).view(*x.shape[:2], -1)

    @staticmethod
    def backward(ctx, dy):
        at, bt, da, db = ctx.saved_tensors
        g, gt, dg = quantize(dy.contiguous().flatten(0, 1), ctx.scales, "g")
        return dot(g, bt, dg, db).view(ctx.shape), dot(gt, at, dg, da).float(), None


def project(layer, x):
    if not hasattr(layer, "scales"):
        layer.scales = {}
    return Projection.apply(x, layer.weight, layer.scales)
