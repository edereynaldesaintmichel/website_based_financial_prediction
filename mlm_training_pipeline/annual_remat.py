"""Recreate the largest annual-training activations from their exact packed operands.

A segment begins immediately after attention. It ends immediately after the
next attention call. Once rotated Q/K/V and the GeGLU input have been used,
the forward pass can release them. Retain both quantization layouts of the
corresponding operands because the forward and gradient products need
different reduction directions. No recalibration takes place during replay.
"""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from mlm_training_pipeline import (
    annual_padding,
    annual_rope,
    fast_fusion,
    fast_nv4,
    fast_nv4_fused,
)
from mlm_training_pipeline.fast_fp8max import _grad, _norm
from mlm_training_pipeline.fast_kernels import _emit, _rotate
from mlm_training_pipeline.fast_model import LocalFlash


@triton.jit(do_not_specialize_on_alignment=["G"])
def _add_grad(
    X,
    Add,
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
    """Same normalization derivative as _norm_backward, replaying just the FP32 add."""
    p = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    w = tl.load(W + j, j < N, 0.0).to(tl.float32)
    dw = tl.full((BLOCK,), 0.0, tl.float32)
    for t in tl.range(0, GROUP, num_stages=1):
        i = p * GROUP + t
        idx = i * N + j
        x = tl.load(X + idx, j < N, 0.0).to(tl.float32)
        add = tl.load(Add + idx, j < N, 0.0).to(tl.float32)
        dy = tl.load(DY + idx, j < N, 0.0).to(tl.float32)
        dr = tl.load(DR + idx, j < N, 0.0).to(tl.float32)
        inv = tl.load(Inv + i)
        z = tl.where(j < N, ((x + add) - tl.load(Mean + i)) * inv, 0.0)
        g = w * dy
        dx = (g - tl.sum(g, 0) / N - z * (tl.sum(g * z, 0) / N)) * inv
        dx += dr
        tl.store(DX + idx, dx, j < N)
        tl.store(tl.multiple_of(G, 8) + idx, _emit(dx, Scale), j < N)
        dw += dy * z
    tl.store(DW + p * N + j, dw, j < N)


def _replay(x, added, w, mean, inv, dr, dy, scale):
    n = x.size(-1)
    rows = x.numel() // n
    group = 16
    if rows % group:
        raise ValueError("Expected aligned projection batch")
    dx = torch.empty_like(x)
    grad = x.new_empty((rows, n), dtype=torch.float8_e4m3fn)
    partial = x.new_empty((rows // group, n))
    _add_grad[(rows // group,)](
        x,
        added,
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


def _mat(a, b, scales):
    return fast_nv4._product(a, b, scales["x"], scales["w"], tuned=True)


def _operand(x, scale):
    return fast_fusion.quantize(x, scale, "w")[0]


def _project(a, b, scales):
    (x, xt), (w, wt) = a, b
    return _mat(x, w, scales), (*xt, *wt), (*x, *w)


def _recreate(packed, scales):
    return _mat(packed[:2], packed[2:], scales)


def _qkv(packed, cos, sin, y, mode):
    if mode != "replay":
        return annual_rope.rotate(packed, cos, sin, y)
    _, s, heads, d = y.shape
    q, k, v = (torch.empty_like(y) for _ in range(3))
    _rotate[(y.numel() // 1024,)](
        packed, cos, sin, q, k, v, s, heads * d, d, 512, False, enable_fp_fusion=False
    )
    return q, k, v


def _flash(qkv, window, extra, fused=False):
    if extra:
        qkv = tuple(t[:, :-extra] for t in qkv)
    q, k, v = qkv
    s = q.shape[1]
    y, lse, seed, rng, _ = torch.ops.aten._flash_attention_forward(
        q,
        k,
        v,
        None,
        None,
        s,
        s,
        0.0,
        False,
        False,
        window_size_left=window,
        window_size_right=window,
    )
    if extra:
        y = annual_padding.output(y) if fused else F.pad(y, (0, 0, 0, 0, 0, extra))
    return y, lse, seed, rng


def _flash_grad(qkv, saved, dy, window, extra, fused=False):
    y, lse, seed, rng = saved
    if extra:
        qkv = tuple(t[:, :-extra] for t in qkv)
        y, dy = y[:, :-extra], dy[:, :-extra]
        if fused:
            # ATen FlashAttention accepts a gap in the batch stride.
            # Return contiguous, unpadded gradients for the rotary kernel.
            s = y.size(1)
            return torch.ops.aten._flash_attention_backward(
                dy,
                *qkv,
                y,
                lse,
                None,
                None,
                s,
                s,
                0.0,
                False,
                seed,
                rng,
                window_size_left=window,
                window_size_right=window,
            )
    tuned = not extra and window == 64 and y.shape[1] == 512 and y.shape[-1] == 64
    if tuned and not qkv[0].is_contiguous():
        return annual_rope.gradients(*qkv, y, lse, dy)
    tape = SimpleNamespace(
        saved_tensors=(*qkv, y, lse, seed, rng),
        tuned=tuned,
        window=window,
    )
    grads = LocalFlash.backward(tape, dy)[:3]
    if extra:
        grads = tuple(F.pad(g, (0, 0, 0, 0, 0, extra)) for g in grads)
    return grads


class _Segment(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, y, wo, n1, wi, wd, n2, wq, cos, sin, eps1, eps2, scales, window, extra, mode
    ):
        b, s, heads, d = y.shape
        so, si, sd, sq = scales
        a = fast_fusion.quantize(y.reshape(b * s, heads * d), so, "x")[0]
        update, os = fast_nv4.forward(a, _operand(wo, so), so, tuned=True)
        del a
        r, u, m1, v1 = _norm(x, update, n1, eps1, si["x"])
        z, ins, ri = _project(fast_nv4.pack(u, tuned=True), _operand(wi, si), si)
        del u
        if mode == "direct_geglu":
            from mlm_training_pipeline.annual_direct import pack, product

            stats = sd.get("stats")
            post = pack(product(z, sd["x"], stats), sd["x"], stats)
        else:
            post = fast_nv4_fused.geglu(z, None, sd["x"])
        del z
        down, ds = fast_nv4.forward(post, _operand(wd, sd), sd, tuned=True)
        del post
        out, t, m2, v2 = _norm(r, down, n2, eps2, sq["x"])
        del r, down
        packed, qs, rq = _project(fast_nv4.pack(t, tuned=True), _operand(wq, sq), sq)
        del t
        qkv = _qkv(packed, cos, sin, y, mode)
        attn, lse, seed, rng = _flash(qkv, window, extra, mode != "replay")
        ctx.save_for_backward(
            x,
            n1,
            m1,
            v1,
            out,
            n2,
            m2,
            v2,
            cos,
            sin,
            attn,
            lse,
            seed,
            rng,
            *os,
            *ins,
            *ds,
            *qs,
            *ri,
            update,
            *rq,
        )
        ctx.scales = scales
        ctx.window, ctx.extra, ctx.mode = window, extra, mode
        return out, attn

    @staticmethod
    def backward(ctx, dr, dy):
        x, n1, m1, v1, out, n2, m2, v2, cos, sin, attn, lse, seed, rng, *saved = ctx.saved_tensors
        so, si, sd, sq = ctx.scales
        # For each projection, save its input and weight transposes as
        # independent data/scale pairs. Only Wi and Wqkv also need the
        # direct layouts. Restoring the attention residual costs one add.
        other = saved[:16]
        ri, update, rq = saved[16:20], saved[20], saved[21:]
        qkv = _qkv(_recreate(rq, sq), cos, sin, attn, ctx.mode)
        grads = _flash_grad(
            qkv,
            (attn, lse, seed, rng),
            dy,
            ctx.window,
            ctx.extra,
            ctx.mode != "replay",
        )
        del qkv, dy
        if ctx.extra and ctx.mode != "replay":
            g = annual_padding.gradients(*grads, cos, sin, sq["g"])
        else:
            g = fast_fusion.invrot(*(a.contiguous() for a in grads), cos, sin, sq["g"])
        del grads
        dt, dwq = fast_nv4.backward(g, other[12:16], sq, tuned=True)
        del g
        dr, gd, dn2 = _grad(out, n2, m2, v2, dr, dt, sd["g"])
        del dt
        dp, dwd = fast_nv4.backward(fast_nv4.pack(gd, tuned=True), other[8:12], sd, tuned=True)
        del gd
        z = _recreate(ri, si)
        gi = fast_nv4_fused.geglu(z, dp, si["g"])
        del z, dp
        du, dwi = fast_nv4.backward(gi, other[4:8], si, tuned=True)
        del gi
        dx, go, dn1 = _replay(x, update, n1, m1, v1, dr, du, so["g"])
        del dr, du
        dy, dwo = fast_nv4.backward(fast_nv4.pack(go, tuned=True), other[:4], so, tuned=True)
        return (dx, dy.view_as(attn), dwo, dn1, dwi, dwd, dn2, dwq, *(None,) * 8)


def body(x, y, *, layers, rope, extra, mode):
    if mode not in ("optimized", "direct_geglu", "replay", "serial"):
        raise ValueError(f"Unknown activation policy {mode}")
    for i in range(len(layers) - 1):
        block, following = layers[i], layers[i + 1]
        o, wi, wd, q = block.attn.Wo, block.mlp.Wi, block.mlp.Wo, following.attn.Wqkv
        n1, n2 = block.mlp_norm, following.attn_norm
        down = wd.scales_x
        if hasattr(wd, "_geglu_stats"):
            down = dict(down, stats=wd._geglu_stats)
        scales = (o.scales_x, wi.scales_x, down, q.scales_x)
        window = (
            following.attn.config.sliding_window
            if following.attention_type == "sliding_attention"
            else -1
        )
        x, y = _Segment.apply(
            x,
            y,
            o.weight,
            n1.weight,
            wi.weight,
            wd.weight,
            n2.weight,
            q.weight,
            *rope[following.attention_type],
            n1.eps,
            n2.eps,
            scales,
            window,
            extra,
            mode,
        )
    return x, y
