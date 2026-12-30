"""Full-matrix mixed-precision MuonH calibrated for pretrained Ettin-1B.

The three tall projections each use an independent three-stage fit.
Only the initial full Gram products use NVFP4. Matrix updates retain
E4M3 operands and BF16 residuals. See results/ettin_stack_next/OPTIMIZER.md.
"""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline import fast_muonh, fast_nv4
from mlm_training_pipeline.fast_global import _triangular
from mlm_training_pipeline.fast_global8 import _cast
from mlm_training_pipeline.fast_mm import fp8_addmm, mm
from mlm_training_pipeline.fast_stack import C5, CUBIC_LIMIT, SHAPES

MOMENT_SCALE = 1024.0

# Entries give the initial Schatten-4 cap, the count of initial NVFP4
# Grams and the coefficients of three odd maps in ascending powers.
PLANS = {
    "attn.Wqkv": (
        0.77,
        2,
        (
            (
                10.644927186835455,
                -163.61423213406175,
                859.1488111921868,
                -1755.0061732003833,
                1218.5524139751944,
            ),
            (
                7.080907879701896,
                -46.30667514719978,
                106.64390163641517,
                -96.03291540574553,
                29.4346637910215,
            ),
            (
                6.182291794409291,
                -31.398659301611815,
                65.7044388228624,
                -56.40499528242453,
                16.88578362180973,
            ),
        ),
    ),
    "mlp.Wi": (
        0.61,
        2,
        (
            (
                12.921548431625682,
                -294.0819341288649,
                2293.4597030471427,
                -6956.908542040902,
                7174.848845646575,
            ),
            (
                6.599600966501787,
                -41.5225542933541,
                91.5644775994218,
                -78.48456514845223,
                22.795389978732427,
            ),
            (
                5.5018807120966065,
                -22.565943633329745,
                40.62251824071402,
                -30.70304251645713,
                8.07954374205316,
            ),
        ),
    ),
    "mlp.Wo": (
        0.77,
        1,
        (
            (
                10.660100052518468,
                -159.8416114400802,
                818.9360496681744,
                -1627.682660085428,
                1097.7783201927602,
            ),
            (
                6.9576463363267065,
                -43.521464471005515,
                97.04379874315397,
                -84.68092578089315,
                25.1500179261707,
            ),
            (
                6.017108589492764,
                -28.89618497347799,
                58.7317733733832,
                -49.67833596555276,
                14.770386460535832,
            ),
        ),
    ),
    "attn.Wo": (CUBIC_LIMIT, 0, C5),
}


@triton.jit
def _momentum(
    W,
    G,
    F,
    S,
    U,
    Coef,
    Clip,
    Depth,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    Sums,
    Scale: tl.constexpr,
):
    c = tl.arange(0, BLOCK)
    ix = tl.program_id(0) * N + c
    mask = c < N
    g = tl.load(G + ix, mask, 0.0).to(tl.float32) * tl.load(Clip)
    w = tl.load(W + ix, mask, 0.0)
    f = tl.load(F + ix, mask, 0.0).to(tl.float32) * (1.0 / Scale)
    s = tl.load(S + ix, mask, 0.0).to(tl.float32) * (1.0 / Scale)
    f = g + (f - g) * tl.load(Coef + 4)
    s = g + (s - g) * tl.load(Coef + 5)
    if tl.load(Coef + 2) != 0.0:
        tl.store(F + ix, f * Scale, mask)
        tl.store(S + ix, s * Scale, mask)
    ww = tl.sum(w * w, 0) + 1e-8
    slow = fast_muonh._rotate(s, w, ww, 0.04)
    m = slow + (f - slow) * tl.load(Coef + 6)
    x = fast_muonh._rotate(g + 0.95 * (m - g), w, ww, 0.035 * Depth * tl.load(Coef + 7))
    out = x.to(tl.bfloat16)
    tl.store(U + ix, out, mask)
    if Sums is not None:
        value = out.to(tl.float32)
        tl.store(Sums + tl.program_id(0), tl.sum(value * value, 0))


@triton.jit
def _pack(
    X,
    Q,
    Z,
    T,
    Norm,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    Clamp: tl.constexpr,
):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN
    r = row + tl.arange(0, BM)
    s = col + tl.arange(0, BN)
    ix = r[:, None] * N + s[None, :]
    x = tl.load(X + ix).to(tl.float32)
    if Norm is not None:
        x = x * tl.load(Norm)
    x = tl.maximum(-Clamp, tl.minimum(Clamp, x))
    x = x.to(tl.bfloat16).to(tl.float32)
    tl.store(X + ix, x)
    q = tl.maximum(-448.0, tl.minimum(448.0, x * D)).to(tl.float8e4nv)
    tl.store(Q + ix, q)
    if Z is not None:
        # Quantize the BF16 residual independently for each layout.
        fast_nv4._emit(tl.trans(x * D), Z, T, col, row, M, BN, BM)


def _convert(x, d, norm, nv, clamp):
    m, n = x.shape
    bm, bn, w = 128, 32, 4
    if not nv:
        bm, bn, w = 32, 128, 4
    q = x.new_empty(m, n, dtype=torch.float8_e4m3fn)
    z = q.new_empty(n, m // 2, dtype=torch.uint8) if nv else None
    t = q.new_empty(n, m // 16) if nv else None
    _pack[(m // bm, n // bn)](x, q, z, t, norm, d, m, n, bm, bn, clamp, num_warps=w)
    return q, (z, t) if nv else None


@triton.jit
def _factor(H, G, P, Alpha, Beta, Residual, N: tl.constexpr, B: tl.constexpr, K: tl.constexpr):
    t = tl.program_id(0)
    row = ((tl.sqrt((8 * t + 1).to(tl.float32)) - 1.0) * 0.5 + 1e-6).to(tl.int32)
    col = t - row * (row + 1) // 2
    r = row * B + tl.arange(0, B)
    s = col * B + tl.arange(0, B)
    acc = tl.full((B, B), 0.0, tl.float32)
    for j in tl.range(N // K):
        k = j * K + tl.arange(0, K)
        left = tl.load(H + r[:, None] * N + k[None, :])
        right = tl.load(H + s[:, None] * N + k[None, :])
        acc = tl.dot(left, tl.trans(right), acc)
    ix = r[:, None] * N + s[None, :]
    diag = tl.load(H + ix).to(tl.float32)
    val = acc * Alpha + diag * Beta
    # Retain the BF16 rounding boundary before the cancellation term.
    val = val.to(tl.bfloat16).to(tl.float32)
    extra = tl.load(G + ix).to(tl.float32)
    val = extra * Residual + val
    val = val.to(tl.bfloat16).to(tl.float32)
    out = tl.maximum(-448.0, tl.minimum(448.0, val * 32.0)).to(tl.float8e4nv)
    tl.store(P + ix, out)
    if row != col:
        tl.store(P + s[:, None] * N + r[None, :], tl.trans(out))


def _ninth(g, co):
    _, b, c, d, e = co
    u = -d / (2 * e)
    v = c - e * u * u
    h = torch.empty_like(g)
    n = g.shape[1]
    m = n // 64
    _triangular[(m * (m + 1) // 2,)](
        g, h, n, 1.0, -u, n, False, 64, 64, 1, num_warps=4, num_stages=3
    )
    p = torch.empty_like(g, dtype=torch.float8_e4m3fn)
    _factor[(m * (m + 1) // 2,)](h, g, p, e, v, b + u * v, n, 64, 64, num_warps=4, num_stages=3)
    return p


def polar(x, sums, kind):
    """Consume an oriented momentum matrix and return its complete polar update."""
    if (
        x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or tuple(x.shape) != tuple(sorted(SHAPES[kind], reverse=True))
    ):
        raise ValueError("Expected an aligned, channel-oriented Ettin-1B matrix")
    limit, nv_stages, seq = PLANS[kind]
    if nv_stages:
        fast_nv4.require_native(x.device)
    scales = {
        d: torch.full((), 1.0 / d, device=x.device, dtype=torch.float32)
        for d in ((256, 32) if nv_stages else (256, 64))
    }
    norm = sums.sum().sqrt().to(torch.bfloat16).float().clamp_min_(1e-7).reciprocal_()
    sx = scales[256]
    for i, co in enumerate(seq):
        a, b, c = co[:3]
        # Saturate single-coordinate outliers before they enter either
        # operand or the residual. This is not a spectral-norm guarantee.
        q, z = _convert(x, 256, norm, i < nv_stages, 0.25 if i == 0 else 1.0)
        norm = None
        if z is not None:
            g = fast_nv4._product(z, z, sx, sx, tuned=True)
        else:
            g = mm(q.T, q, sx, sx)
        if i == 0:
            cap = (
                torch.linalg.vector_norm(g, dtype=torch.float32)
                .clamp_min_(limit**2)
                .reciprocal_()
                .mul_(limit**2)
            )
            g = g * cap
            norm = cap.sqrt()
        if len(co) == 5:
            dp = 32
            p = _ninth(g, co)
        elif c == 0:
            dp = 256
            p = _cast(g, dp)
        else:
            dp = 64
            t = _cast(g, 256)
            p = _cast(fp8_addmm(t, t, sx, sx, g, alpha=c, beta=b), dp)
        x = fp8_addmm(q, p, sx, scales[dp], x, alpha=b if c == 0 else 1.0, beta=a)
    return x
