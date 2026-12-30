"""Tune recurring NVFP4 products once, before warming the two CUDA graphs."""

import ctypes as ct
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import torch

from mlm_training_pipeline import fast_mm


@functools.cache
def library():
    cuda = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "plans.so"
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                f"-I{cuda}/include",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(so),
                f"-L{cuda}/lib64",
                f"-Wl,-rpath,{cuda}/lib64",
                "-lcublasLt",
            ],
            check=True,
        )
        lib = ct.CDLL(str(so))
    lib.pick.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_int),
    ]
    return lib


def rank(lib, p, i, expected=-1):
    size = ct.c_size_t()
    algo = ct.c_int()
    if lib.pick(p.handle, i, expected, ct.byref(size), ct.byref(algo)):
        return None
    p.workspace = size.value
    return algo.value


# (rows, columns, reduction): (cuBLASLt candidate index, expected algorithm)
# Only candidates with no scratch allocation and equivalent BF16 results.
RANKS = {
    (16384, 1792, 5376): (4, 67),
    (16384, 1792, 3840): (5, 67),
    (16000, 5376, 1792): (3, 67),
    (16000, 7680, 1792): (2, 67),
}


def prepare():
    """Limit the measured plans to this board and library version."""
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_name(device) != "NVIDIA GeForce RTX 5090":
        return 0
    lib = library()
    if lib.version() != 130600:
        return 0
    available = 0
    for dims, (choice, expected) in RANKS.items():
        p = fast_mm._plan(device, *dims, True, False, False, 2)
        # Never replace a plan using a split reduction. Different staging
        # can move a few BF16 values across E4M3 rounding thresholds.
        if p.workspace:
            continue
        with p.lock:
            available += rank(lib, p, choice, expected) is not None
    return available
