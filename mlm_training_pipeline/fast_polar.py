"""Full-matrix BF16 polar iteration using the CUDA 13 cuBLASLt bridge.

Keep tall weights tall through every iteration. Both orientations take the
smaller Gram matrix, and the residual input to each addmm stays contiguous.
"""

import torch

from mlm_training_pipeline.fast_mm import bf16_mm


def iterate(u, maps, *, schatten4=False):
    # Preserve the reference orientation even for square attention outputs.
    rows, cols = u.shape
    tall = rows >= cols if schatten4 else rows > cols
    for i, (a, b, c) in enumerate(maps):
        g = bf16_mm(u.T, u) if tall else bf16_mm(u, u.T)
        if schatten4 and i == 0:
            d = torch.linalg.vector_norm(g, dtype=torch.float32).sqrt() * 1.05 + 1e-6
            u = u / d
            g = g / d.square()
        poly = bf16_mm(g, g, g, alpha=c, beta=b)
        u = bf16_mm(u, poly, u, beta=a) if tall else bf16_mm(poly, u, u, beta=a)
    return u
