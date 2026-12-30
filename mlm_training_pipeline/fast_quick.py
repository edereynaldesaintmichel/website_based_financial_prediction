"""Optional MuonH kernels for Ettin. Default training uses fast_muonh.

Full BF16 products are available via 'fused' and 'sym'. See OPTIMIZER.md
for the storage, numerical and algorithmic changes in approximate modes.
"""

import math

import torch
import triton
import triton.language as tl

from mlm_training_pipeline import fast_bires, fast_lean, fast_muon, fast_muonh


@triton.jit
def _tile(U, N, M: tl.constexpr, K: tl.constexpr, STEPS: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    col = tl.program_id(1) * K + tl.arange(0, K)
    ix = row[:, None] * N + col[None, :]
    x = tl.load(U + ix)
    xf = x.to(tl.float32)
    norm2 = tl.sum(xf * xf)
    x = (xf * tl.rsqrt(tl.maximum(norm2, 1e-20))).to(tl.bfloat16)
    for _ in tl.static_range(STEPS):
        gf = tl.dot(x, tl.trans(x))
        g = gf.to(tl.bfloat16)
        poly = (tl.dot(g, g) * 2.0315 - 4.775 * gf).to(tl.bfloat16)
        x = (tl.dot(poly, x) + x.to(tl.float32) * 3.4445).to(tl.bfloat16)
    tl.store(U + ix, x)


def local_polar(u, steps, m=64, k=64, warps=4):
    rows, cols = u.shape
    if rows % m or cols % k or not u.is_contiguous() or u.dtype != torch.bfloat16:
        raise ValueError("Local MuonH requires aligned, contiguous BF16 matrices")
    _tile[(rows // m, cols // k)](u, cols, m, k, steps, num_warps=warps)
    return u


@triton.jit
def _combine(W, U, AB, V, Rad, Totals, Coef, Depth, Scale, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    ix = i * N + c
    mask = c < N
    w = tl.load(W + ix, mask, 0.0)
    u = tl.load(U + ix, mask, 0.0).to(tl.float32)
    ab = tl.load(AB + ix, mask, 0.0).to(tl.float32)
    ww = tl.sum(w * w, 0) + 1e-8
    u = fast_muonh._rotate(u, w, ww, 0.065 * Depth * tl.load(Coef + 7))
    u *= tl.load(Coef + 1) * Scale * tl.sqrt(N / tl.maximum(tl.sum(u * u, 0), 1e-20))
    r = tl.sum(u * w, 0) / ww
    direct = u - r * w
    mixed = tl.where(direct * ab < 0.0, 0.72 * direct - 0.18 * ab, direct)
    corrected = mixed - (tl.sum(mixed * w, 0) / ww) * w
    v = corrected + ab
    tl.store(V + ix, v, mask)
    tl.store(Rad + i, tl.where(r < 0.0, 0.5 * r, r))
    tl.store(Totals + 3 * i, tl.sum(v * v, 0))
    tl.store(Totals + 3 * i + 1, tl.sum(ab * ab, 0))
    tl.store(Totals + 3 * i + 2, tl.sum(corrected * corrected, 0))


@triton.jit
def _calibrate(Totals, Audit, Coef, Scale, Rows: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    total = tl.sqrt(tl.sum(tl.load(Totals + 3 * j, j < Rows, 0.0), 0))
    ab = tl.sqrt(tl.sum(tl.load(Totals + 3 * j + 1, j < Rows, 0.0), 0))
    direct = tl.sqrt(tl.sum(tl.load(Totals + 3 * j + 2, j < Rows, 0.0), 0))
    cal = tl.load(Coef + 1) * Scale / tl.maximum(total, 1e-12)
    tl.store(Audit, tl.where(tl.load(Coef + 2) == 0.0, 1.0, tl.maximum(0.2, tl.minimum(5.0, cal))))
    tl.store(Audit + 1, ab)
    tl.store(Audit + 2, direct)


@triton.jit
def _finish(W, P, V, Rad, Coef, Audit, N: tl.constexpr, BLOCK: tl.constexpr):
    if tl.load(Coef + 2) == 0.0:
        return
    i = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    ix = i * N + c
    mask = c < N
    w = tl.load(W + ix, mask, 0.0)
    v = tl.load(V + ix, mask, 0.0) * tl.load(Audit)
    step = v + w * tl.load(Rad + i)
    out = (w - step) * tl.where(step * w > 0.0, tl.load(Coef), 1.0)
    tl.store(W + ix, out, mask)
    if P is not None:
        tl.store(P + ix, out.to(tl.bfloat16), mask)


def update_matrix(p, master, state, bires, clip, coef, ns_steps, mode):
    if mode in ("stack8", "stack9", "stack9-fp32"):
        from mlm_training_pipeline import fast_stack

        if not fast_stack.supports(state, master.shape):
            mode = "fused"
    if mode == "global8" and (
        state.kind.startswith("number_head.")
        or state.depth > 25 / 27
        or (state.qkv and state.depth >= 0.75)
        or min(master.shape) < 256
        or any(size % 64 for size in master.shape)
        or (state.qkv and (state.head_dim <= 0 or state.head_dim & (state.head_dim - 1)))
    ):
        # Keep the readout, sensitive final blocks and small shapes in BF16.
        mode = "fused"
    global8 = mode in ("global8", "stack8", "stack9", "stack9-fp32")
    rapid = mode == "rapid64"
    local = rapid or mode == "compact16"
    if bires is None:
        # No factor products or state. The direct kernels expect a contiguous
        # zero contribution in the optimizer's channel orientation.
        ab = torch.zeros_like(master.T if state.writer else master, dtype=torch.bfloat16)
    elif rapid:
        ab = fast_lean.packed(p, bires, clip, coef, state.writer)
    elif not global8:
        ab = fast_bires.update(p, master, bires, clip, coef, transpose=state.writer)
    w = master.T if state.writer else master
    if state.writer and global8:
        from mlm_training_pipeline.fast_sprint import _transpose_cache

        m, n = w.shape
        g = p.new_empty(m, n)
        _transpose_cache[(n // 64, m // 64)](p.grad, g, n, m, 64, num_warps=4)
    else:
        g = p.grad.T.contiguous() if state.writer else p.grad
    if not w.is_contiguous():
        raise ValueError("MuonH requires contiguous weight channels")
    m, n = w.shape
    u = torch.empty_like(g)
    block = triton.next_power_of_2(n)
    depth = 1.0 - 0.30 * (2.0 * state.depth - 1.0)
    scale = 0.2 * math.exp(0.3 * (state.depth - 0.5))
    if global8:
        from mlm_training_pipeline import fast_global8

        sums = w.new_empty(m)
        if mode in ("stack9", "stack9-fp32"):
            from mlm_training_pipeline import fast_stack9
        if mode == "stack9":
            fast_stack9._momentum[(m,)](
                w,
                g,
                state.fast,
                state.slow,
                u,
                coef,
                clip,
                depth,
                n,
                block,
                sums,
                fast_stack9.MOMENT_SCALE,
                num_warps=1,
            )
        else:
            fast_muonh._momentum[(m,)](
                w, g, state.fast, state.slow, u, coef, clip, depth, n, block, sums, num_warps=1
            )
        if mode in ("stack9", "stack9-fp32"):
            u = fast_stack9.polar(u, sums, state.kind)
        elif mode == "stack8":
            u = fast_stack.polar(u, sums, state.kind)
        else:
            u = fast_global8.polar(u, sums, ns_steps)
        if bires is not None:
            ab = fast_lean.packed(p, bires, clip, coef, state.writer)
    elif local:
        fast_lean.prepolar(
            w, g, state, u, coef, clip, depth, ns_steps, k=128 if n % 128 == 0 else 64
        )
    else:
        fast_muonh._momentum[(m,)](w, g, state.fast, state.slow, u, coef, clip, depth, n, block)
        # FP8 scales calibrated on the encoder saturate low-rank readout
        # gradients. Keep the same full polar iteration in BF16 for the head.
        if mode == "fused" or (mode == "fp8full" and state.kind.startswith("number_head.")):
            u = fast_muon.polar(u, ns_steps, True)
        elif mode == "cross256":
            from mlm_training_pipeline import fast_cross

            u = fast_cross.polar(u, ns_steps)
        elif mode == "tile":
            u = local_polar(u, ns_steps, m=64, k=128 if n % 128 == 0 else 64)
        else:
            from mlm_training_pipeline import fast_global

            u = fast_global.polar(u, ns_steps, mode)

    totals = w.new_empty(m, 3)
    if state.qkv or not local:
        mixed = torch.empty_like(u if rapid else w)
        radial = w.new_empty(m)
    if state.qkv and (rapid or global8):
        # One group of rows per head shares a single tangent coefficient.
        stats = w.new_empty(m, 6)
        coeff = w.new_empty(m)
        fast_lean._head[(m,)](w, u, ab, mixed, radial, stats, coef, depth, scale, n, block)
        fast_lean._head_project[(m // state.head_dim,)](
            stats, totals, coeff, 2 * m // 3, state.head_dim, num_warps=1
        )
    elif state.qkv:
        stats = w.new_empty(m, 2)
        fast_muonh._fuse[(m,)](w, u, ab, mixed, radial, stats, coef, depth, scale, n, block)
        qk, v = stats.split([2 * m // 3, m // 3])
        grouped = qk.view(-1, state.head_dim, 2).sum(1)
        stats = torch.cat([grouped.repeat_interleave(state.head_dim, dim=0), v])
        correction = stats[:, 0] / stats[:, 1]
        fast_muonh._project[(m,)](w, mixed, ab, correction, totals, n, block)
    elif local:
        # Use the preceding norm ratio so one kernel can finish this matrix.
        fast_lean._combine_finish[(m,)](
            w, None if state.writer else p, u, ab, totals, coef, state.audit, depth, scale, n, block
        )
    else:
        _combine[(m,)](w, u, ab, mixed, radial, totals, coef, depth, scale, n, block)
    _calibrate[(1,)](
        totals, state.audit, coef, scale * math.sqrt(m * n), m, triton.next_power_of_2(m)
    )
    if state.qkv and (rapid or global8):
        fast_lean._head_update[(m,)](w, p, mixed, radial, coeff, coef, state.audit, n, block)
    elif not local or state.qkv:
        _finish[(m,)](w, None if state.writer else p, mixed, radial, coef, state.audit, n, block)
    if state.writer:
        if global8:
            _transpose_cache[(m // 64, n // 64)](w, p, m, n, 64, num_warps=4)
        else:
            p.copy_(master)
