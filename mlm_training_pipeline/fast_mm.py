"""Training-only FP8 projections and BF16 optimizer GEMMs.

On Blackwell, cuBLASLt 13.6 takes all three layouts directly. Load the system
toolkit separately from PyTorch's CUDA 12 libraries. Other FP8 installations
can still run the same projections using PyTorch with explicit transposes.
"""

import ctypes as ct
import functools
import os
import subprocess
import tempfile
import threading
import warnings
import weakref
from pathlib import Path

import torch


@functools.cache
def _library():
    cuda = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
    ptr = ct.c_void_p
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "fast_mm.so"
        subprocess.run(
            [
                os.environ.get("CXX") or "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                f"-I{cuda}/include",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(obj),
                f"-L{cuda}/lib64",
                f"-Wl,-rpath,{cuda}/lib64",
                "-lcublasLt",
            ],
            check=True,
        )
        lib = ct.CDLL(str(obj))
    lib.create_plan.argtypes = (
        [ct.POINTER(ptr)]
        + [ct.c_int] * 3
        + [ct.c_bool] * 3
        + [ct.c_uint8]
        + [ptr, ct.POINTER(ct.c_size_t)]
    )
    lib.nv4_gemm.argtypes = [ptr] * 10
    lib.fp8_gemm.argtypes = [ptr] * 7
    lib.fp8_addmm.argtypes = [ptr] * 7 + [ct.c_float, ct.c_float, ptr]
    lib.bf16_gemm.argtypes = [ptr] * 5 + [ct.c_float, ct.c_float, ptr, ptr]
    lib.free_plan.argtypes = [ptr]
    lib.free_plan.restype = None
    return lib


@functools.cache
def _native_backend(device):
    try:
        if torch.cuda.get_device_capability(device) == (12, 0):
            return _library()
        reason = "native layouts tuned for SM120"
    except (OSError, subprocess.CalledProcessError) as exc:
        reason = str(exc)
    warnings.warn(f"Using PyTorch GEMMs with explicit FP8 transposes ({reason})", stacklevel=2)
    return None


class _Plan:
    """Cached shape and layout. Scale pointers change for each projection."""

    def __init__(self, lib, m, n, k, ta, tb, fp8, nv4):
        self.handle = ct.c_void_p()
        self.lock = threading.Lock()
        workspace = ct.c_size_t()
        seed = torch.empty(1, device="cuda") if nv4 else None
        status = lib.create_plan(
            ct.byref(self.handle),
            m,
            n,
            k,
            ta,
            tb,
            fp8,
            nv4,
            seed.data_ptr() if nv4 else None,
            ct.byref(workspace),
        )
        if status:
            raise RuntimeError(
                f"cuBLASLt plan failed ({status}, {m=}, {n=}, {k=}, {fp8=}, {nv4=}). "
                "Check CUDA_HOME for the CUDA 13.3 toolkit."
            )
        self.workspace = workspace.value
        weakref.finalize(self, lib.free_plan, self.handle)


@functools.cache
def _plan(device, m, n, k, ta, tb, fp8, nv4=0):
    """NVFP4 mode 1 uses stock heuristics, mode 2 uses measured SM120 shapes."""
    lib = _native_backend(device)
    return _Plan(lib, m, n, k, ta, tb, fp8, nv4) if lib is not None else None


def _operands(x, y, dtype):
    m, k = x.shape
    ky, n = y.shape
    if k != ky or min(m, n, k) < 1 or max(m, n, k) >= 2**31:
        raise ValueError("Invalid matrix sizes")
    if x.dtype != dtype or y.dtype != dtype:
        raise TypeError(f"Expected two {dtype} operands")
    if not x.is_cuda or x.device != y.device:
        raise ValueError("All operands must be on a single CUDA device")
    if not (x.is_contiguous() or x.T.is_contiguous()) or not (
        y.is_contiguous() or y.T.is_contiguous()
    ):
        raise ValueError("Only contiguous row-major or column-major 2D inputs are supported")
    if x.device.index != torch.cuda.current_device():
        raise ValueError("Set the active CUDA device to the one holding the inputs")
    return _plan(
        x.device,
        m,
        n,
        k,
        not y.is_contiguous(),
        not x.is_contiguous(),
        dtype == torch.float8_e4m3fn,
    )


def mm(x, y, sx, sy):
    """Compute (x*sx) @ (y*sy), including transpose views, on the current stream."""
    if not (sx.dtype == sy.dtype == torch.float32 and sx.numel() == sy.numel() == 1):
        raise TypeError("FP8 GEMM requires FP32 scalar scales")
    if not (x.device == sx.device == sy.device):
        raise ValueError("Scales and inputs must be on a single CUDA device")
    plan = _operands(x, y, torch.float8_e4m3fn)
    if plan is None:
        return torch._scaled_mm(
            x.contiguous(), y.T.contiguous().T, sx, sy, out_dtype=torch.bfloat16
        )
    out = x.new_empty((x.shape[0], y.shape[1]), dtype=torch.bfloat16)
    # Set both scales and enqueue in one critical section. Native calls release the GIL.
    with plan.lock:
        status = _library().fp8_gemm(
            plan.handle,
            y.data_ptr(),
            x.data_ptr(),
            out.data_ptr(),
            sy.data_ptr(),
            sx.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"cuBLASLt FP8 matmul failed ({status})")
    return out


def bf16_mm(x, y, c=None, *, alpha=1.0, beta=1.0):
    """Compute alpha * (x @ y) + beta * c, without autograd or a residual copy."""
    plan = _operands(x, y, torch.bfloat16)
    shape = (x.size(0), y.size(1))
    if c is not None and (
        c.shape != shape or c.device != x.device or c.dtype != x.dtype or not c.is_contiguous()
    ):
        raise ValueError("BF16 addend must be a contiguous output-shaped tensor on the same device")
    if plan is None:
        if c is None:
            return x @ y if alpha == 1.0 else (x @ y) * alpha
        return torch.addmm(c, x, y, alpha=alpha, beta=beta)
    out = x.new_empty(shape)
    scratch = x.new_empty((plan.workspace,), dtype=torch.uint8) if plan.workspace else None
    with plan.lock:
        status = _library().bf16_gemm(
            plan.handle,
            y.data_ptr(),
            x.data_ptr(),
            c.data_ptr() if c is not None else out.data_ptr(),
            out.data_ptr(),
            alpha,
            beta if c is not None else 0.0,
            scratch.data_ptr() if scratch is not None else None,
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"cuBLASLt BF16 matmul failed ({status})")
    return out


def fp8_addmm(x, y, sx, sy, c, *, alpha=1.0, beta=1.0):
    """Combine alpha * ((x*sx) @ (y*sy)) and beta * c in one BF16 output."""
    if not (sx.dtype == sy.dtype == torch.float32 and sx.numel() == sy.numel() == 1):
        raise TypeError("FP8 GEMM requires FP32 scalar scales")
    if not (x.device == sx.device == sy.device == c.device):
        raise ValueError("Scales, inputs and residual must be on a single CUDA device")
    if c.shape != (x.shape[0], y.shape[1]) or c.dtype != torch.bfloat16 or not c.is_contiguous():
        raise ValueError("FP8 addmm requires a contiguous BF16 residual of the output shape")
    plan = _operands(x, y, torch.float8_e4m3fn)
    if plan is None:
        return (mm(x, y, sx, sy).float() * alpha + c.float() * beta).bfloat16()
    out = torch.empty_like(c)
    with plan.lock:
        status = _library().fp8_addmm(
            plan.handle,
            y.data_ptr(),
            x.data_ptr(),
            c.data_ptr(),
            out.data_ptr(),
            sy.data_ptr(),
            sx.data_ptr(),
            alpha,
            beta,
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"cuBLASLt FP8 addmm failed ({status})")
    return out
