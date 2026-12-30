"""Single-copy FP8 normalization and gradient flow between FlashAttention calls.

Autograd normally hands a BF16 tensor to each following operation. Keep the
entire segment under one autograd function so each normalization can write
its E4M3 result and the reverse pass can write E4M3 projection gradients.
The residual stream and the normalization statistics remain FP32.
"""

from functools import partial

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_fp8x import quantize
from mlm_training_pipeline.fast_kernels import _add_norm, _emit, _geglu, _rotate
from mlm_training_pipeline.fast_mm import mm


@triton.jit(do_not_specialize_on_alignment=["Y"])
def _norm_forward(
    X,
    Add,
    W,
    R,
    Y,
    Mean,
    Inv,
    Eps: tl.constexpr,
    N: tl.constexpr,
    Block: tl.constexpr,
    Scale,
):
    # Keep the eight elements per thread used by the BF16 path. Otherwise a
    # 16-byte E4M3 store changes the reduction tree and FP8 rounding near ties.
    out = tl.multiple_of(Y, 8)
    _add_norm(X, Add, W, R, out, Mean, Inv, Eps, N, Block, Scale)


@triton.jit(do_not_specialize_on_alignment=["G"])
def _norm_backward(
    R,
    W,
    Mean,
    Inv,
    DR,
    DY,
    DX,
    G,
    DW,
    Scale,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Reduce the weight gradients locally. Only one row per group goes
    # to the final reduction, saving an FP32 store and read per element.
    p = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    w = tl.load(W + j, j < N, 0.0).to(tl.float32)
    dw = tl.full((BLOCK,), 0.0, tl.float32)
    for t in tl.range(0, GROUP, num_stages=1):
        i = p * GROUP + t
        idx = i * N + j
        r = tl.load(R + idx, j < N, 0.0)
        dy = tl.load(DY + idx, j < N, 0.0).to(tl.float32)
        dr = tl.load(DR + idx, j < N, 0.0)
        inv = tl.load(Inv + i)
        z = tl.where(j < N, (r - tl.load(Mean + i)) * inv, 0.0)
        g = w * dy
        dx = (g - tl.sum(g, 0) / N - z * (tl.sum(g * z, 0) / N)) * inv
        dx += dr
        tl.store(DX + idx, dx, j < N)
        tl.store(tl.multiple_of(G, 8) + idx, _emit(dx, Scale), j < N)
        dw += dy * z
    tl.store(DW + p * N + j, dw, j < N)


def _norm(x, update, w, eps, scale):
    n = x.shape[-1]
    rows = x.numel() // n
    r = torch.empty_like(x)
    y = x.new_empty((rows, n), dtype=torch.float8_e4m3fn)
    mean = x.new_empty(rows)
    inv = torch.empty_like(mean)
    _norm_forward[(rows,)](x, update, w, r, y, mean, inv, eps, n, triton.next_power_of_2(n), scale)
    return r, y, mean, inv


def _grad(r, w, mean, inv, dr, dy, scale):
    n = r.shape[-1]
    rows = r.numel() // n
    group = 16 if rows % 16 == 0 else 1
    dx = torch.empty_like(r)
    grad = r.new_empty((rows, n), dtype=torch.float8_e4m3fn)
    partial = r.new_empty((rows // group, n))
    _norm_backward[(rows // group,)](
        r,
        w,
        mean,
        inv,
        dr.contiguous(),
        dy,
        dx,
        grad,
        partial,
        scale,
        n,
        triton.next_power_of_2(n),
        group,
    )
    return dx, grad, partial.sum(0)


def _fp8_forward(x, w, scales):
    return mm(x, w.T, scales["x"], scales["w"]), (x, w)


def _fp8_backward(g, saved, scales):
    x, w = saved
    return mm(g, w, scales["g"], scales["w"]), mm(g.T, x, scales["g"], scales["x"])


class _BetweenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, wo, norm1, wi, wd, norm2, wq, cos, sin, eps1, eps2, scales, nv4):
        # Shapes: x = [batch, length, hidden], y = [batch, length, heads, dim].
        b, s, heads, d = y.shape
        h = heads * d
        assert x.is_contiguous() and x.dtype == torch.float32 and y.dtype == torch.bfloat16
        assert cos.numel() == s * d and y.numel() % 1024 == 0 and d % 2 == 0
        so, si, sd, sq = scales
        if nv4 in ("nv4", "nv4-tuned", "nv4-fused"):
            from mlm_training_pipeline.fast_nv4 import forward

            product = partial(forward, tuned=nv4 in ("nv4-tuned", "nv4-fused"))
        else:
            product = _fp8_forward
        if nv4 == "nv4-fused":
            from mlm_training_pipeline.fast_fusion import quantize as convert
        else:
            convert = quantize
        a, _ = convert(y.reshape(b * s, h), so, "x")
        o, _ = convert(wo, so, "w")
        update, os = product(a, o, so)
        r, u, m1, v1 = _norm(x, update, norm1, eps1, si["x"])
        i, _ = convert(wi, si, "w")
        z, ins = product(u, i, si)
        width = z.shape[1] // 2
        if nv4 in ("nv4-tuned", "nv4-fused"):
            from mlm_training_pipeline.fast_nv4_fused import geglu

            post = geglu(z, None, sd["x"])
        elif "current_stats" in sd:
            from mlm_training_pipeline.annual_fp8 import current_product

            post = current_product(z, sd)
        else:
            post = u.new_empty((b * s, width))
            assert post.numel() % 1024 == 0 and z.shape[1] == width * 2
            _geglu[(post.numel() // 1024,)](z, post, post, width, 1024, False, sd["x"])
        down, _ = convert(wd, sd, "w")
        update, ds = product(post, down, sd)
        out, t, m2, v2 = _norm(r, update, norm2, eps2, sq["x"])
        qkv, _ = convert(wq, sq, "w")
        packed, qs = product(t, qkv, sq)
        q, k, v = (torch.empty_like(y) for _ in range(3))
        _rotate[(y.numel() // 1024,)](
            packed, cos, sin, q, k, v, s, h, d, 512, False, enable_fp_fusion=False
        )
        ctx.save_for_backward(
            r, norm1, m1, v1, z, out, norm2, m2, v2, cos, sin, *os, *ins, *ds, *qs
        )
        ctx.scales = scales
        ctx.nv4 = nv4
        ctx.dtype = wo.dtype
        return out, q, k, v

    @staticmethod
    def backward(ctx, dr, q, k, v):
        r, norm1, m1, v1, z, out, norm2, m2, v2, cos, sin, *saved = ctx.saved_tensors
        stride = len(saved) // 4
        os, ins, ds, qs = (saved[j : j + stride] for j in range(0, len(saved), stride))
        so, si, sd, sq = ctx.scales
        if ctx.nv4:
            from mlm_training_pipeline.fast_nv4 import backward

            products = partial(backward, tuned=ctx.nv4 in ("nv4-tuned", "nv4-fused"))
        else:
            products = _fp8_backward
        b, s, heads, d = q.shape
        h = heads * d
        if ctx.nv4 == "nv4-fused" and d == 64:
            from mlm_training_pipeline.fast_fusion import invrot

            g = invrot(q.contiguous(), k.contiguous(), v.contiguous(), cos, sin, sq["g"])
        else:
            g = z.new_empty((b * s, 3 * h), dtype=torch.float8_e4m3fn)
            _rotate[(q.numel() // 1024,)](
                g,
                cos,
                sin,
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                s,
                h,
                d,
                512,
                True,
                sq["g"],
            )
        dt, dwq = products(g, qs, sq)
        dr, gd, dn2 = _grad(out, norm2, m2, v2, dr, dt, sd["g"])
        dp, dwd = products(gd, ds, sd)
        if ctx.nv4 in ("nv4-tuned", "nv4-fused"):
            from mlm_training_pipeline.fast_nv4_fused import geglu

            gi = geglu(z, dp, si["g"])
        else:
            gi = z.new_empty(z.shape, dtype=torch.float8_e4m3fn)
            _geglu[(z.numel() // 2048,)](z, gi, dp, z.shape[1] // 2, 1024, True, si["g"])
        du, dwi = products(gi, ins, si)
        dx, go, dn1 = _grad(r, norm1, m1, v1, dr, du, so["g"])
        output_products = _fp8_backward if ctx.nv4 == "nv4-backward" else products
        dy, dwo = output_products(go, os, so)
        dy = dy.view(b, s, heads, d)
        return (
            dx,
            dy,
            dwo.to(ctx.dtype),
            dn1,
            dwi.to(ctx.dtype),
            dwd.to(ctx.dtype),
            dn2,
            dwq.to(ctx.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def between(x, y, block, following, cos, sin, nv4=None):
    """Consume one attention output and produce the next rotated Q, K and V."""
    o, i, d, q = block.attn.Wo, block.mlp.Wi, block.mlp.Wo, following.attn.Wqkv
    n1, n2 = block.mlp_norm, following.attn_norm
    down = d.scales_x
    if hasattr(d, "_fp8_stats"):
        assert nv4 is None
        down = dict(down, current_stats=d._fp8_stats)
    return _BetweenAttention.apply(
        x,
        y,
        o.weight,
        n1.weight,
        i.weight,
        d.weight,
        n2.weight,
        q.weight,
        cos,
        sin,
        n1.eps,
        n2.eps,
        (o.scales_x, i.scales_x, down, q.scales_x),
        nv4,
    )
