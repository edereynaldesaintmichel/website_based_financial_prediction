"""Row-blocked Rapid64, preserving complete bilinear branches and polar tiles.

The original update works on one full projection at a time. Evaluating the
residual product and consuming it in aligned row groups keeps the working set
small. Calibration is still global, including the Q/K head reductions.
"""

import math

import triton
import triton.language as tl

from mlm_training_pipeline import fast_lean, fast_quick
from mlm_training_pipeline.fast_mm import bf16_mm


@triton.jit
def _transpose_cache(W, P, Rows: tl.constexpr, Width: tl.constexpr, Block: tl.constexpr):
    i = tl.program_id(0) * Block + tl.arange(0, Block)
    j = tl.program_id(1) * Block + tl.arange(0, Block)
    value = tl.load(W + i[:, None] * Width + j[None, :]).to(tl.bfloat16)
    tl.store(P + j[:, None] * Rows + i[None, :], tl.trans(value))


def update_matrix(p, master, state, bires, clip, coef, steps):
    writer = state.writer
    w = master.T if writer else master
    m, n = w.shape
    if not w.is_contiguous() or m % 64 or n % 64:
        raise ValueError("Sprint64 needs channel-aligned projections with 64 × 64 divisibility")
    tile_width = 128 if n % 128 == 0 else 64
    if state.qkv and (
        state.head_dim < 1 or state.head_dim & (state.head_dim - 1) or m % (3 * state.head_dim)
    ):
        raise ValueError("Sprint64 requires complete power-of-two attention heads")
    depth = 1.0 - 0.30 * (2.0 * state.depth - 1.0)
    scale = 0.2 * math.exp(0.3 * (state.depth - 0.5))
    block = triton.next_power_of_2(n)
    totals = w.new_empty(m, 3)
    if state.qkv:
        mixed = p.new_empty(m, n)
        radial = w.new_empty(m)
        stats = w.new_empty(m, 6)
        coeff = w.new_empty(m)

    # Compute both factor gradients against the same pre-update values, once.
    a, b = fast_lean.packed_operands(p, bires, clip, coef)
    left, right = (b, a) if writer else (a, b)
    chunk = 3840
    for start in range(0, m, chunk):
        rows = slice(start, start + chunk)
        h = min(chunk, m - start)
        u = p.new_empty(h, n)
        ab = bf16_mm(left[rows], right.T, alpha=bires.gamma)
        g = p.grad[:, rows] if writer else p.grad[rows]
        fast = state.fast.T[rows] if writer else state.fast[rows]
        slow = state.slow.T[rows] if writer else state.slow[rows]
        fast_lean._prepolar[(h // 32 * (n // tile_width),)](
            w[rows],
            g,
            fast,
            slow,
            u,
            coef,
            clip,
            depth,
            n,
            32,
            tile_width,
            steps,
            n,
            m if writer else 0,
            num_warps=4,
        )
        if state.qkv:
            fast_lean._head[(h,)](
                w[rows], u, ab, mixed[rows], radial[rows], stats[rows], coef, depth, scale, n, block
            )
        else:
            fast_lean._combine_finish[(h,)](
                w[rows],
                None if writer else p[rows],
                u,
                ab,
                totals[rows],
                coef,
                state.audit,
                depth,
                scale,
                n,
                block,
            )
            if writer:
                _transpose_cache[(h // 64, n // 64)](w[rows], p[:, rows], m, n, 64, num_warps=4)
    if state.qkv:
        fast_lean._head_project[(m // state.head_dim,)](
            stats, totals, coeff, 2 * m // 3, state.head_dim, num_warps=1
        )
    fast_quick._calibrate[(1,)](
        totals, state.audit, coef, scale * math.sqrt(m * n), m, triton.next_power_of_2(m)
    )
    if state.qkv:
        fast_lean._head_update[(m,)](w, p, mixed, radial, coeff, coef, state.audit, n, block)
