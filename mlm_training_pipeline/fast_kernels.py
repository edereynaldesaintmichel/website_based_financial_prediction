"""Optional Triton kernels for the unpadded ModernBERT pretraining path."""

import torch
import triton
import triton.language as tl


@triton.jit
def _emit(x, scale):
    # Keep the BF16 rounding of the separate kernel before conversion.
    if scale is not None:
        y = x.to(tl.bfloat16).to(tl.float32) / tl.load(scale)
        return tl.maximum(-448.0, tl.minimum(y, 448.0)).to(tl.float8e4nv)
    else:
        return x


@triton.jit
def _geglu(X, Y, DY, W: tl.constexpr, BLOCK: tl.constexpr, BWD: tl.constexpr, SCALE=None):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ix = (j // W) * (2 * W) + j % W
    x = tl.load(X + ix).to(tl.float32)
    g = tl.load(X + ix + W).to(tl.float32)
    cdf = 0.5 + 0.5 * tl.erf(x * 0.7071067811865476)
    act = (x * cdf).to(tl.bfloat16).to(tl.float32)
    if BWD:
        dy = tl.load(DY + j).to(tl.float32)
        dx = cdf + 0.3989422804014327 * x * tl.exp(-0.5 * x * x)
        tl.store(Y + ix, _emit((dy * g).to(tl.bfloat16).to(tl.float32) * dx, SCALE))
        tl.store(Y + ix + W, _emit(dy * act, SCALE))
    else:
        tl.store(Y + j, _emit(act * g, SCALE))


class GeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        w = x.shape[-1] // 2
        y = x.new_empty((*x.shape[:-1], w))
        assert x.is_contiguous() and y.numel() % 1024 == 0
        _geglu[(y.numel() // 1024,)](x, y, y, w, 1024, False)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        _geglu[(dy.numel() // 1024,)](x, dx, dy.contiguous(), dy.shape[-1], 1024, True)
        return dx


@triton.jit
def _rotate(
    QKV,
    COS,
    SIN,
    Q,
    K,
    V,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BWD: tl.constexpr,
    SCALE=None,
):
    # Each index owns both halves of a head. Reverse rotation also packs dQ,dK,dV.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = (row // (H // 2)) * (3 * H) + (row % (H // 2)) // (D // 2) * D + row % (D // 2)
    compact = (row // (D // 2)) * D + row % (D // 2)
    angle = (row // (H // 2) % S) * D + row % (D // 2)
    c = tl.load(COS + angle).to(tl.float32)
    s = tl.load(SIN + angle).to(tl.float32)
    if BWD:
        s = -s
    for i in tl.static_range(2):
        if i == 0:
            P = Q
        else:
            P = K
        if BWD:
            a = tl.load(P + compact).to(tl.float32)
            b = tl.load(P + compact + D // 2).to(tl.float32)
        else:
            a = tl.load(QKV + base + i * H).to(tl.float32)
            b = tl.load(QKV + base + i * H + D // 2).to(tl.float32)
        r = a * c - b * s
        t = b * c + a * s
        if BWD:
            tl.store(QKV + base + i * H, _emit(r, SCALE))
            tl.store(QKV + base + i * H + D // 2, _emit(t, SCALE))
        else:
            tl.store(P + compact, r)
            tl.store(P + compact + D // 2, t)
    if BWD:
        tl.store(QKV + base + 2 * H, _emit(tl.load(V + compact), SCALE))
        tl.store(QKV + base + 2 * H + D // 2, _emit(tl.load(V + compact + D // 2), SCALE))
    else:
        tl.store(V + compact, tl.load(QKV + base + 2 * H))
        tl.store(V + compact + D // 2, tl.load(QKV + base + 2 * H + D // 2))


class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        b, s, _, heads, d = x.shape
        q, k, v = (x.new_empty((b, s, heads, d)) for _ in range(3))
        assert x.is_contiguous() and q.numel() % 1024 == 0 and cos.numel() == s * d and d % 2 == 0
        ctx.save_for_backward(cos, sin)
        _rotate[(q.numel() // 1024,)](
            x, cos, sin, q, k, v, s, d * heads, d, 512, False, enable_fp_fusion=False
        )
        return q, k, v

    @staticmethod
    def backward(ctx, q, k, v):
        cos, sin = ctx.saved_tensors
        b, s, heads, d = q.shape
        x = q.new_empty((b, s, 3, heads, d))
        _rotate[(q.numel() // 1024,)](
            x, cos, sin, q.contiguous(), k.contiguous(), v.contiguous(), s, d * heads, d, 512, True
        )
        return x, None, None


@triton.jit
def _ce_loss(X, T, LOSS, LSE, V: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    label = tl.load(T + i)
    scores = tl.load(X + i * V + j, j < V, -float("inf")).to(tl.float32)
    z = tl.max(scores, axis=0)
    lse = z + tl.log(tl.sum(tl.exp(scores - z), axis=0))
    correct = tl.load(X + i * V + tl.maximum(label, 0)).to(tl.float32)
    tl.store(LOSS + i, tl.where(label >= 0, lse - correct, 0.0))
    tl.store(LSE + i, lse)


@triton.jit
def _ce_grad(X, T, LSE, GRAD, OUT, V: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    label = tl.load(T + i)
    x = tl.load(X + i * V + j, j < V, -float("inf")).to(tl.float32)
    grad = tl.load(GRAD)
    prob = tl.exp(x - tl.load(LSE + i))
    tl.store(
        OUT + i * V + j,
        tl.where(label >= 0, (prob - (label == j).to(tl.float32)) * grad, 0.0),
        j < V,
    )


class CrossEntropySum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, t):
        v = x.shape[-1]
        n = t.numel()
        assert x.is_contiguous() and t.is_contiguous() and x.numel() == n * v
        loss = x.new_empty(n, dtype=torch.float32)
        lse = torch.empty_like(loss)
        _ce_loss[(n,)](x, t, loss, lse, v, triton.next_power_of_2(v), num_warps=16)
        ctx.save_for_backward(x, t, lse)
        return loss.sum()

    @staticmethod
    def backward(ctx, grad):
        x, t, lse = ctx.saved_tensors
        v = x.shape[-1]
        out = torch.empty_like(x)
        _ce_grad[(t.numel(), triton.cdiv(v, 2048))](x, t, lse, grad, out, v, 2048)
        return out, None


@triton.jit
def _add_norm(
    X,
    ADD,
    W,
    R,
    Y,
    MEAN,
    INV,
    EPS: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE=None,
):
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    idx = i * N + j
    x = tl.load(X + idx, j < N, 0.0).to(tl.float32) + tl.load(ADD + idx, j < N, 0.0).to(tl.float32)
    w = tl.load(W + j, j < N, 0.0).to(tl.float32)
    mean = tl.sum(x, 0) / N
    centered = tl.where(j < N, x - mean, 0.0)
    inv = tl.rsqrt(tl.sum(centered * centered, 0) / N + EPS)
    tl.store(MEAN + i, mean)
    tl.store(INV + i, inv)
    tl.store(R + idx, x, j < N)
    tl.store(Y + idx, _emit(centered * inv * w, SCALE), j < N)


@triton.jit
def _add_norm_grad(
    R,
    W,
    MEAN,
    INV,
    DR,
    DY,
    DX,
    DADD,
    DW,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DR: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    idx = i * N + j
    x = tl.load(R + idx, j < N, 0.0).to(tl.float32)
    w = tl.load(W + j, j < N, 0.0).to(tl.float32)
    dy = tl.load(DY + idx, j < N, 0.0).to(tl.float32)
    mean = tl.load(MEAN + i)
    inv = tl.load(INV + i)
    norm = tl.where(j < N, (x - mean) * inv, 0.0)
    g = w * dy
    dx = (g - tl.sum(g, 0) / N - norm * (tl.sum(g * norm, 0) / N)) * inv
    if HAS_DR:
        dx = dx + tl.load(DR + idx, j < N, 0.0).to(tl.float32)
    tl.store(DX + idx, dx, j < N)
    tl.store(DADD + idx, dx, j < N)
    tl.store(DW + idx, dy * norm, j < N)


class AddNorm(torch.autograd.Function):
    """FP32 residual path, BF16 input to the next linear, no norm bias."""

    @staticmethod
    def forward(ctx, x, update, weight, eps):
        assert x.is_contiguous() and update.is_contiguous() and weight.is_contiguous()
        assert x.dtype == torch.float32 and update.dtype == torch.bfloat16
        n = x.shape[-1]
        rows = x.numel() // n
        r = torch.empty_like(x)
        y = torch.empty_like(update)
        mean = x.new_empty(rows)
        inv = torch.empty_like(mean)
        _add_norm[(rows,)](x, update, weight, r, y, mean, inv, eps, n, triton.next_power_of_2(n))
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(r, weight, mean, inv)
        return r, y

    @staticmethod
    def backward(ctx, dr, dy):
        r, w, mean, inv = ctx.saved_tensors
        if dy is None:
            return dr, dr.bfloat16(), None, None
        n = r.shape[-1]
        rows = r.numel() // n
        dx = torch.empty_like(r)
        da = torch.empty_like(r, dtype=torch.bfloat16)
        dw = torch.empty_like(r)
        _add_norm_grad[(rows,)](
            r,
            w,
            mean,
            inv,
            None if dr is None else dr.contiguous(),
            dy.contiguous(),
            dx,
            da,
            dw,
            n,
            triton.next_power_of_2(n),
            dr is not None,
        )
        return dx, da, dw.view(rows, n).sum(0), None
