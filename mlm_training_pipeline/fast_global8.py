"""Full-matrix E4M3 products for MuonH, with BF16 residuals.

Keep the FP32 momenta and layer schedules of the fused backend. No polar
operation is tiled. Every iteration computes the complete channel Gram.
"""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_global import syrk
from mlm_training_pipeline.fast_mm import fp8_addmm, mm


@triton.jit
def _quantize(X, Q, Norm, Scale: tl.constexpr, Block: tl.constexpr):
    i = tl.program_id(0) * Block + tl.arange(0, Block)
    x = tl.load(X + i)
    if Norm is not None:
        # The first step also needs the normalized BF16 residual.
        x = (x.to(tl.float32) * tl.load(Norm)).to(tl.bfloat16)
        tl.store(X + i, x)
    y = tl.maximum(-448.0, tl.minimum(448.0, x.to(tl.float32) * Scale))
    tl.store(Q + i, y.to(tl.float8e4nv))


def _cast(x, multiplier, norm=None):
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _quantize[(x.numel() // 1024,)](x, q, norm, multiplier, 1024)
    return q


def polar(x, sums, steps):
    """Use the global norm measured as the momentum was written."""
    m, n = x.shape
    if m < n or m % 64 or n % 64 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("Expected a tall 64-aligned contiguous BF16 projection")
    norm = sums.sum().sqrt().to(torch.bfloat16).float().clamp_min_(1e-7).reciprocal_()
    scales = {
        a: torch.full((), 1.0 / a, device=x.device, dtype=torch.float32)
        for a in (512, 256, 128)
    }
    for i in range(steps):
        dx = 512 if i <= 1 else 256
        q = _cast(x, dx, norm if i == 0 else None)
        gram = mm(q.T, q, scales[dx], scales[dx])
        # Keep Gram squared in BF16. The custom kernel mirrors the triangle.
        poly = syrk(gram, True)
        x = fp8_addmm(q, _cast(poly, 128), scales[dx], scales[128], x, beta=3.4445)
    return x
