"""Block-scaled NVFP4 for projection products on the RTX PRO 6000.

Each orientation gets independent contiguous blocks of 16 along its reduction
axis. The forward pass saves only the two transposed layouts for backward.
"""

from functools import cache

import torch
import triton
import triton.language as tl

from mlm_training_pipeline.fast_mm import _library, _native_backend, _plan


@triton.jit
def _e2m1(x):
    # Pack consecutive even and odd values in the low and high nibbles.
    lo, hi = tl.split(x)
    return tl.inline_asm_elementwise(
        asm="""{
            .reg .b8 v<4>;
            cvt.rn.satfinite.e2m1x2.f32 v0, $5, $1;
            cvt.rn.satfinite.e2m1x2.f32 v1, $6, $2;
            cvt.rn.satfinite.e2m1x2.f32 v2, $7, $3;
            cvt.rn.satfinite.e2m1x2.f32 v3, $8, $4;
            mov.b32 $0, {v0,v1,v2,v3};
        }""",
        constraints="=r,f,f,f,f,f,f,f,f",
        args=[lo, hi],
        dtype=tl.uint8,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _emit(x, Y, S, row, col, N: tl.constexpr, Rows: tl.constexpr, Cols: tl.constexpr):
    vals = tl.reshape(x, (Rows * Cols // 16, 16))
    peak = tl.max(tl.abs(vals), 1)
    scale = tl.maximum(peak * (1 / 6), 1 / 512).to(tl.float8e4nv)
    normalized = vals * (1.0 / scale.to(tl.float32))[:, None]
    packed = _e2m1(tl.reshape(normalized, (Rows * Cols // 2, 2)))
    i = row + tl.arange(0, Rows)
    j = col // 2 + tl.arange(0, Cols // 2)
    tl.store(Y + i[:, None] * (N // 2) + j[None, :], tl.reshape(packed, (Rows, Cols // 2)))
    # cuBLASLt 1-D block scales, 128x64 data tiles with 32x4x4 scale bytes.
    k = col // 16 + tl.arange(0, Cols // 16)
    off = (i // 128) * (N * 8) + (i % 32) * 16 + ((i % 128) // 32) * 4
    idx = off[:, None] + (k // 4 * 512 + k % 4)[None, :]
    tl.store(S + idx, tl.reshape(scale, (Rows, Cols // 16)))


@triton.jit
def _pack(X, Y, S, Z, T, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN
    i = row + tl.arange(0, BM)
    j = col + tl.arange(0, BN)
    tile = tl.load(X + i[:, None] * N + j[None, :]).to(tl.float32)
    if Y is not None:
        _emit(tile, Y, S, row, col, N, BM, BN)
    if Z is not None:
        _emit(tl.trans(tile), Z, T, col, row, M, BN, BM)


def require_native(device):
    if torch.cuda.get_device_capability(device) != (12, 0) or _native_backend(device) is None:
        raise RuntimeError("NVFP4 requires SM120 and the CUDA 13.3 cuBLASLt bridge")


def pack(x, *, both=True, tuned=False):
    """Return packed X (optional) and X.T, each with its own block scales."""
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError("NVFP4 inputs must reside on the active CUDA device")
    if x.ndim != 2 or x.dtype != torch.float8_e4m3fn or not x.is_contiguous():
        raise ValueError("Expected a contiguous E4M3 matrix")
    m, n = x.shape
    if m % 128 or n % 128 or not m or not n:
        raise ValueError("NVFP4 matrix dimensions must be positive multiples of 128")
    require_native(x.device)
    # Each warp handles 1024 elements. The inline pack=4 assembly relies
    # on this layout. Keep both orientations covered by the decoder test.
    bm, bn, warps = (64, 128, 8) if tuned else (64, 64, 4)
    y = x.new_empty((m, n // 2), dtype=torch.uint8) if both else None
    s = x.new_empty((m, n // 16)) if both else None
    z = x.new_empty((n, m // 2), dtype=torch.uint8)
    t = x.new_empty((n, m // 16))
    _pack[(m // bm, n // bn)](x, y, s, z, t, m, n, bm, bn, num_warps=warps)
    return (y, s), (z, t)


@cache
def _zero(device):
    return torch.zeros((), device=device, dtype=torch.float32)


def _product(a, b, sx, sy, *, tuned=False):
    """Both inputs packed along the shared K axis. Compute A @ B.T."""
    x, sa = a
    y, sb = b
    m, n, k = x.size(0), y.size(0), x.size(1) * 2
    if y.size(1) * 2 != k or x.device != y.device:
        raise ValueError("Mismatched NVFP4 matrices")
    plan = _plan(x.device, m, n, k, True, False, False, 2 if tuned else 1)
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    scratch = x.new_empty((plan.workspace,), dtype=torch.uint8) if plan.workspace else None
    alpha = sx * sy
    with plan.lock:
        status = _library().nv4_gemm(
            plan.handle,
            y.data_ptr(),
            x.data_ptr(),
            out.data_ptr(),
            sb.data_ptr(),
            sa.data_ptr(),
            alpha.data_ptr(),
            _zero(x.device).data_ptr(),
            scratch.data_ptr() if scratch is not None else None,
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"cuBLASLt NVFP4 matmul failed ({status})")
    return out


def forward(x, w, scales, *, tuned=False):
    a, at = x if isinstance(x, tuple) else pack(x, tuned=tuned)
    b, bt = w if isinstance(w, tuple) else pack(w, tuned=tuned)
    return _product(a, b, scales["x"], scales["w"], tuned=tuned), (*at, *bt)


def backward(g, saved, scales, *, tuned=False):
    if len(saved) == 2:
        # FP8 forward. Only the transposed activations and weights are needed.
        _, at = pack(saved[0], both=False, tuned=tuned)
        _, bt = pack(saved[1], both=False, tuned=tuned)
    else:
        at, bt = saved[:2], saved[2:]
    gp, gt = g if isinstance(g, tuple) else pack(g, tuned=tuned)
    dx = _product(gp, bt, scales["g"], scales["w"], tuned=tuned)
    dw = _product(gt, at, scales["g"], scales["x"], tuned=tuned)
    return dx, dw
