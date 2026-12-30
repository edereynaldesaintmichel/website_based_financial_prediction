"""FP8 training for SM120, with single-copy operands shared across all three GEMMs."""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_mm import mm


@triton.jit
def _cast(X, Y, D, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx, idx < N, 0.0).to(tl.float32) / tl.load(D)
    tl.store(Y + idx, tl.maximum(-448.0, tl.minimum(x, 448.0)).to(tl.float8e4nv), idx < N)


def quantize(x, scales, key):
    # One independent calibration per projection input, weight and output
    # gradient. The graph reuses these scales with 448 / 128 = 3.5x headroom.
    if not x.is_contiguous() or not x.is_cuda:
        raise ValueError("Expected contiguous CUDA data")
    if key not in scales or scales[key].device != x.device:
        scales[key] = x.detach().abs().amax().float().clamp_min(1e-10) / 128
    d = scales[key]
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _cast[(triton.cdiv(x.numel(), 1024),)](x, y, d, x.numel(), 1024)
    return y, d


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, scales):
        a, da = quantize(x.flatten(0, 1), scales, "x")
        b, db = quantize(w, scales, "w")
        ctx.save_for_backward(a, b, da, db)
        ctx.scales = scales
        ctx.shape = x.shape
        ctx.dtype = w.dtype
        return mm(a, b.T, da, db).view(*x.shape[:2], -1)

    @staticmethod
    def backward(ctx, dy):
        a, b, da, db = ctx.saved_tensors
        g, dg = quantize(dy.contiguous().flatten(0, 1), ctx.scales, "g")
        return mm(g, b, dg, db).view(ctx.shape), mm(g.T, a, dg, da).to(ctx.dtype), None


def project(layer, x):
    if layer.bias is not None:
        raise ValueError("FP8 applies only to the bias-free encoder projections")
    if not hasattr(layer, "scales_x"):
        layer.scales_x = {}
    return Projection.apply(x, layer.weight, layer.scales_x)


class _RotaryProjection(torch.autograd.Function):
    """Convert QKV gradients to FP8 in the inverse RoPE kernel."""

    @staticmethod
    def forward(ctx, x, w, cos, sin, head, scales):
        from mlm_training_pipeline.fast_kernels import _rotate

        b, s, h = x.shape
        a, da = quantize(x.flatten(0, 1), scales, "x")
        w8, dw = quantize(w, scales, "w")
        packed = mm(a, w8.T, da, dw)
        q, k, v = (packed.new_empty((b, s, h // head, head)) for _ in range(3))
        assert q.numel() % 1024 == 0 and cos.numel() == s * head
        _rotate[(q.numel() // 1024,)](
            packed, cos, sin, q, k, v, s, h, head, 512, False, enable_fp_fusion=False
        )
        ctx.save_for_backward(a, w8, da, dw, cos, sin, scales["g"])
        ctx.dtype = w.dtype
        return q, k, v

    @staticmethod
    def backward(ctx, q, k, v):
        from mlm_training_pipeline.fast_kernels import _rotate

        a, w8, da, dw, cos, sin, dg = ctx.saved_tensors
        b, s, heads, d = q.shape
        h = heads * d
        g = a.new_empty((b * s, 3 * h))
        _rotate[(q.numel() // 1024,)](
            g, cos, sin, q.contiguous(), k.contiguous(), v.contiguous(), s, h, d, 512, True, dg
        )
        dx = mm(g, w8, dg, dw).view(b, s, h)
        grad_w = mm(g.T, a, dg, da).to(ctx.dtype)
        return dx, grad_w, None, None, None, None


class _MLP(torch.autograd.Function):
    """GeGLU emits FP8 data for both the next GEMM and its weight gradient."""

    @staticmethod
    def forward(ctx, x, wi, wo, up, down):
        from mlm_training_pipeline.fast_kernels import _geglu

        a, da = quantize(x.flatten(0, 1), up, "x")
        u, du = quantize(wi, up, "w")
        z = mm(a, u.T, da, du)
        h = z.shape[1] // 2
        if "current_stats" in down:
            from mlm_training_pipeline.annual_fp8 import current_product

            post = current_product(z, down)
        else:
            post = a.new_empty((a.shape[0], h))
            assert post.numel() % 1024 == 0 and z.shape[1] == 2 * h
            _geglu[(post.numel() // 1024,)](z, post, post, h, 1024, False, down["x"])
        v, dv = quantize(wo, down, "w")
        ctx.save_for_backward(a, u, z, post, v, da, du, dv, down["x"], up["g"])
        ctx.shape = x.shape
        ctx.down = down
        ctx.dtype = wi.dtype
        return mm(post, v.T, down["x"], dv).view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        from mlm_training_pipeline.fast_kernels import _geglu

        a, u, z, post, v, da, du, dv, dp, dz = ctx.saved_tensors
        g, dg = quantize(dy.contiguous().flatten(0, 1), ctx.down, "g")
        grad_post = mm(g, v, dg, dv)
        grad_pre = a.new_empty(z.shape)
        _geglu[(post.numel() // 1024,)](z, grad_pre, grad_post, post.shape[1], 1024, True, dz)
        grad_v = mm(g.T, post, dg, dp)
        dx = mm(grad_pre, u, dz, du).view(ctx.shape)
        grad_u = mm(grad_pre.T, a, dz, da)
        return dx, grad_u.to(ctx.dtype), grad_v.to(ctx.dtype), None, None


def rotary(attn, x, cos, sin):
    from mlm_training_pipeline.fast_kernels import Rotate

    layer = attn.Wqkv
    scales = getattr(layer, "scales_x", {})
    if "g" not in scales:
        # First uncaptured forward/backward measures the three scale tensors.
        packed = project(layer, x).view(*x.shape[:2], 3, -1, attn.head_dim)
        return Rotate.apply(packed, cos, sin)
    return _RotaryProjection.apply(x, layer.weight, cos, sin, attn.head_dim, scales)


def mlp(layer, x):
    from mlm_training_pipeline.fast_kernels import GeGLU

    up = getattr(layer.Wi, "scales_x", {})
    if "g" not in up:
        return project(layer.Wo, GeGLU.apply(project(layer.Wi, x)))
    down = layer.Wo.scales_x
    if hasattr(layer.Wo, "_fp8_stats"):
        down = dict(down, current_stats=layer.Wo._fp8_stats)
    return _MLP.apply(x, layer.Wi.weight, layer.Wo.weight, up, down)
