"""Opt-in 8×2048 local attention backward. No effect until install() is called."""

from functools import wraps

import torch

SHAPE = (8, 2048, 28, 64)
RADIUS = 64


def _operand(x, device):
    return (
        x.shape == SHAPE
        and x.dtype == torch.bfloat16
        and x.device == device
        and x.is_contiguous()
    )


def supports(q, k, v, window, extra, tuned, device):
    return (
        tuned and window == RADIUS and extra == 0 and device.type == "cuda"
        and all(_operand(x, device) for x in (q, k, v))
    )


def _layout(out, lse, device):
    b, s, h, _ = SHAPE
    return (
        _operand(out, device)
        and lse.shape == (b, h, s)
        and lse.dtype == torch.float32
        and lse.device == device
        and lse.is_contiguous()
    )


def _gradients(q, k, v, out, lse, do):
    # Same tile geometry and four warps as the validated 512-token kernel.
    # Its bidirectional masks already clamp the two outer tiles at runtime.
    from mlm_training_pipeline.fast_local import _backward, _delta

    b, s, h, _ = SHAPE
    dq, dk, dv = (torch.empty_like(q) for _ in range(3))
    delta = torch.empty_like(lse)
    tiles = (b * h * s // 64,)
    _delta[tiles](out, do, delta, s, h, 64)
    for kv in (False, True):
        _backward[tiles](
            q, k, v, do, delta, lse, dq, dk, dv, s, h, kv, num_warps=4
        )
    return dq, dk, dv


class _Window2048(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        from mlm_training_pipeline.fast_model import LocalFlash

        # This saves exactly the same tensors, including seed and offset.
        return LocalFlash.forward(ctx, q, k, v, RADIUS)

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse, _, _ = ctx.saved_tensors
        g = do.contiguous()
        ctx.used_2048 = _operand(g, q.device) and _layout(out, lse, q.device)
        if ctx.used_2048:
            return _gradients(q, k, v, out, lse, g)
        from mlm_training_pipeline.fast_model import LocalFlash

        return LocalFlash.backward(ctx, do)[:3]


def install():
    """Enable in this training process before calibration and graph capture."""
    from mlm_training_pipeline import fast_model

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("This local-attention path is restricted to SM120")
    previous = fast_model._attention
    if getattr(previous, "_local2048_device", None) == device:
        return

    @wraps(previous)
    def dispatch(q, k, v, window, extra, tuned=False):
        if torch.is_grad_enabled() and supports(q, k, v, window, extra, tuned, device):
            return _Window2048.apply(q, k, v)
        return previous(q, k, v, window, extra, tuned)

    dispatch._local2048_device = device
    fast_model._attention = dispatch
