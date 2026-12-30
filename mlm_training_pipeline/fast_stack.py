"""Full-matrix MuonH approximation for the four Ettin-1B encoder projections.

Fit against the five-step BF16 teacher. Keep the numeric readout on that
teacher and preserve Global8's FP32 moments, BiRes and calibration. See
results/ettin_stack/OPTIMIZER.md for the fits and shared-gradient checks.
"""

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_global import _triangular
from mlm_training_pipeline.fast_global8 import _cast
from mlm_training_pipeline.fast_mm import bf16_mm, fp8_addmm, mm

# Each row is an odd scalar polynomial, in increasing powers of x.
# Attention and MLP outputs use two cubics followed by three quintics.
C5 = (
    (3.4671870034437884, -4.658935230182483, 0.0),
    (2.5640497187175084, -1.7007499002293036, 0.0),
    (4.01992773234436, -7.5832677401692905, 3.612775909762083),
    (3.763887416125931, -6.21382992131694, 3.021725752322294),
    (3.486726709388535, -4.9980780348628295, 2.1798647118405943),
)

# MLP input projections use three ninth-degree polynomials.
Q9 = (
    (
        13.200672168082036,
        -295.25492624050963,
        2255.847720054991,
        -6684.837492001527,
        6722.630631885923,
    ),
    (
        7.151749582277985,
        -45.697594175711,
        102.27883293236312,
        -89.21214899866177,
        26.44624235717586,
    ),
    (
        5.124034445387583,
        -16.96540354781493,
        24.201561965239335,
        -14.212615255873454,
        2.7893884656386256,
    ),
)
NINTH_LIMIT = 0.64025
CUBIC_LIMIT = 0.80
SHAPES = {
    "attn.Wqkv": (5376, 1792),
    "attn.Wo": (1792, 1792),
    "mlp.Wi": (7680, 1792),
    "mlp.Wo": (1792, 3840),
}


def supports(state, shape):
    """Restrict this empirical calibration to the sampled matrix families."""
    return SHAPES.get(state.kind) == tuple(shape) and (
        not state.qkv
        or (
            state.depth >= 3 / 27
            and state.head_dim > 0
            and state.head_dim & (state.head_dim - 1) == 0
        )
    )


@triton.jit
def _square(
    G,
    P,
    BETA: tl.constexpr,
    ALPHA: tl.constexpr,
    SCALE: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    BK: tl.constexpr,
):
    t = tl.program_id(0)
    row = ((tl.sqrt((8 * t + 1).to(tl.float32)) - 1.0) * 0.5 + 1e-6).to(tl.int32)
    col = t - row * (row + 1) // 2
    r = row * B + tl.arange(0, B)
    s = col * B + tl.arange(0, B)
    acc = tl.full((B, B), 0.0, tl.float32)
    for j in tl.range(N // BK):
        k = j * BK + tl.arange(0, BK)
        left = tl.load(G + r[:, None] * N + k[None, :])
        right = tl.load(G + s[:, None] * N + k[None, :])
        acc = tl.dot(left, tl.trans(right), acc)
    ix = r[:, None] * N + s[None, :]
    diag = tl.load(G + ix).to(tl.float32)
    val = acc * (ALPHA * SCALE) + diag * (BETA * SCALE)
    val = tl.maximum(-448.0, tl.minimum(448.0, val)).to(tl.float8e4nv)
    tl.store(P + ix, val)
    if row != col:
        tl.store(P + s[:, None] * N + r[None, :], tl.trans(val))


def _quintic(g, c, b, multiplier):
    """Pack b G + c G² directly into E4M3, exploiting Gram symmetry."""
    n = g.shape[0]
    p = g.new_empty(n, n, dtype=torch.float8_e4m3fn)
    m = n // 64
    _square[(m * (m + 1) // 2,)](g, p, b, c, multiplier, n, 64, 64, num_warps=4, num_stages=3)
    return p


def _ninth(g, coeff, multiplier):
    """Compute the nonlinear polynomial using only two square products.

    For H = G² - u G and v = c - e u², the identity
    e H² + v H + (b + u v) G = e G⁴ + d G³ + c G² + b G holds.
    Keep the second product and cancellation term in BF16 before casting.
    """
    _, b, c, d, e = coeff
    u = -d / (2 * e)
    v = c - e * u * u
    h = torch.empty_like(g)
    n = g.shape[0]
    m = n // 64
    _triangular[(m * (m + 1) // 2,)](
        g, h, n, 1.0, -u, n, False, 64, 64, 1, num_warps=4, num_stages=3
    )
    out = bf16_mm(h, h, h, alpha=e, beta=v)
    return _cast(out.add_(g, alpha=b + u * v), multiplier)


def polar(x, sums, kind):
    """Approximate the teacher on the complete oriented update, consuming x."""
    if (
        x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or tuple(x.shape) != tuple(sorted(SHAPES[kind], reverse=True))
    ):
        raise ValueError("Expected an aligned, channel-oriented Ettin-1B matrix")
    ninth = kind == "mlp.Wi"
    maps = Q9 if ninth else C5
    scales = {
        a: torch.full((), 1.0 / a, device=x.device, dtype=torch.float32)
        for a in ((256, 32) if ninth else (256, 64))
    }
    norm = sums.sum().sqrt().to(torch.bfloat16).float().clamp_min_(1e-7).reciprocal_()
    limit2 = (NINTH_LIMIT if ninth else CUBIC_LIMIT) ** 2
    for i, coeff in enumerate(maps):
        a, b, c = coeff[:3]
        # Leave room for concentrated gradients in every iteration.
        dx = 256
        q = _cast(x, dx, norm)
        norm = None
        gram = mm(q.T, q, scales[dx], scales[dx])
        if i == 0:
            # The fourth Schatten norm bounds the spectral norm. Keep the
            # first cubic below its positive root and Q9 in its fit interval.
            # Evaluate P on G / s² now, then divide the whole first update
            # by s at the next conversion to save an extra read of X.
            cap = (
                torch.linalg.vector_norm(gram, dtype=torch.float32)
                .clamp_min_(limit2)
                .reciprocal_()
                .mul_(limit2)
            )
            gram = gram * cap
            norm = cap.sqrt()
        if ninth:
            dp = 32
            p = _ninth(gram, coeff, dp)
        elif c == 0:
            dp = 256
            p = _cast(gram, dp)
        else:
            dp = 64
            p = _quintic(gram, c, b, dp)
        x = fp8_addmm(q, p, scales[dx], scales[dp], x, alpha=b if c == 0 else 1.0, beta=a)
    return x
