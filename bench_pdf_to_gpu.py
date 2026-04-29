"""Benchmark: PDF-to-GPU tensor pipeline for layout detection.

Compares 4 approaches for getting 16 PDF pages onto the GPU as 800x800 tensors.
"""

import os
import time
import glob
import gc

import fitz  # PyMuPDF
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ─── Config ──────────────────────────────────────────────────────────────────
NUM_PAGES = 16
TARGET_SIZE = 800  # layout detection model input
DPI_HIGH = 200     # current pipeline DPI
PDF_DIR = "/workspace/pdf_cache/"
WARMUP_ITERS = 2
BENCH_ITERS = 5

device = torch.device("cuda:0")

# ─── Gather 16 single-page PDFs (or first pages) ────────────────────────────
pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))[:NUM_PAGES]
assert len(pdf_files) == NUM_PAGES, f"Need {NUM_PAGES} PDFs, found {len(pdf_files)}"
print(f"Using {len(pdf_files)} PDFs from {PDF_DIR}")

# Pre-check page counts
for pf in pdf_files:
    doc = fitz.open(pf)
    assert doc.page_count >= 1
    doc.close()


def timer():
    """Return a context manager that records wall-clock time."""
    class Timer:
        def __init__(self):
            self.elapsed = 0.0
        def __enter__(self):
            torch.cuda.synchronize()
            self.start = time.perf_counter()
            return self
        def __exit__(self, *args):
            torch.cuda.synchronize()
            self.elapsed = (time.perf_counter() - self.start) * 1000  # ms
    return Timer()


# ═════════════════════════════════════════════════════════════════════════════
# Approach A: Current pipeline (PyMuPDF → PIL → numpy → GPU → resize)
# ═════════════════════════════════════════════════════════════════════════════
def approach_a():
    """Current pipeline: PyMuPDF render at 200 DPI → PIL Image → numpy → torch → GPU → resize."""
    t_render = timer()
    t_transfer = timer()
    t_resize = timer()

    with t_render:
        pil_images = []
        for pf in pdf_files:
            doc = fitz.open(pf)
            page = doc.load_page(0)
            scale = DPI_HIGH / 72.0
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pil_images.append(img)
            doc.close()

    with t_transfer:
        tensors = []
        for img in pil_images:
            arr = np.array(img)  # H, W, C
            t = torch.from_numpy(arr).permute(2, 0, 1).float()  # C, H, W
            t = t.to(device)
            tensors.append(t)

    with t_resize:
        batch = []
        for t in tensors:
            # Resize longest side to TARGET_SIZE, then pad
            _, h, w = t.shape
            scale_factor = TARGET_SIZE / max(h, w)
            new_h = int(h * scale_factor)
            new_w = int(w * scale_factor)
            t = F.interpolate(t.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)
            # Pad to TARGET_SIZE x TARGET_SIZE
            pad_h = TARGET_SIZE - new_h
            pad_w = TARGET_SIZE - new_w
            t = F.pad(t, (0, pad_w, 0, pad_h), value=255.0)
            batch.append(t)
        batch_tensor = torch.cat(batch, dim=0)  # (N, C, H, W)

    total = t_render.elapsed + t_transfer.elapsed + t_resize.elapsed
    return {
        "render": t_render.elapsed,
        "transfer": t_transfer.elapsed,
        "resize": t_resize.elapsed,
        "total": total,
        "shape": tuple(batch_tensor.shape),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Approach B: PyMuPDF direct-to-numpy (skip PIL)
# ═════════════════════════════════════════════════════════════════════════════
def approach_b():
    """PyMuPDF → np.frombuffer (skip PIL) → torch → GPU → resize."""
    t_render = timer()
    t_transfer = timer()
    t_resize = timer()

    with t_render:
        arrays = []
        for pf in pdf_files:
            doc = fitz.open(pf)
            page = doc.load_page(0)
            scale = DPI_HIGH / 72.0
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            arrays.append(arr)
            doc.close()

    with t_transfer:
        tensors = []
        for arr in arrays:
            t = torch.from_numpy(arr).permute(2, 0, 1).float().to(device)
            tensors.append(t)

    with t_resize:
        batch = []
        for t in tensors:
            _, h, w = t.shape
            scale_factor = TARGET_SIZE / max(h, w)
            new_h = int(h * scale_factor)
            new_w = int(w * scale_factor)
            t = F.interpolate(t.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)
            pad_h = TARGET_SIZE - new_h
            pad_w = TARGET_SIZE - new_w
            t = F.pad(t, (0, pad_w, 0, pad_h), value=255.0)
            batch.append(t)
        batch_tensor = torch.cat(batch, dim=0)

    total = t_render.elapsed + t_transfer.elapsed + t_resize.elapsed
    return {
        "render": t_render.elapsed,
        "transfer": t_transfer.elapsed,
        "resize": t_resize.elapsed,
        "total": total,
        "shape": tuple(batch_tensor.shape),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Approach C: Low-DPI render (~80 DPI, skip PIL)
# ═════════════════════════════════════════════════════════════════════════════
def approach_c():
    """PyMuPDF at ~80 DPI → np.frombuffer → torch → GPU → resize (minimal)."""
    DPI_LOW = 80
    t_render = timer()
    t_transfer = timer()
    t_resize = timer()

    with t_render:
        arrays = []
        for pf in pdf_files:
            doc = fitz.open(pf)
            page = doc.load_page(0)
            scale = DPI_LOW / 72.0
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            arrays.append(arr)
            doc.close()

    with t_transfer:
        tensors = []
        for arr in arrays:
            t = torch.from_numpy(arr).permute(2, 0, 1).float().to(device)
            tensors.append(t)

    with t_resize:
        batch = []
        for t in tensors:
            _, h, w = t.shape
            scale_factor = TARGET_SIZE / max(h, w)
            new_h = int(h * scale_factor)
            new_w = int(w * scale_factor)
            t = F.interpolate(t.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)
            pad_h = TARGET_SIZE - new_h
            pad_w = TARGET_SIZE - new_w
            t = F.pad(t, (0, pad_w, 0, pad_h), value=255.0)
            batch.append(t)
        batch_tensor = torch.cat(batch, dim=0)

    total = t_render.elapsed + t_transfer.elapsed + t_resize.elapsed
    return {
        "render": t_render.elapsed,
        "transfer": t_transfer.elapsed,
        "resize": t_resize.elapsed,
        "total": total,
        "shape": tuple(batch_tensor.shape),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Approach D: PyMuPDF render at exact target size (longest side = 800px)
# ═════════════════════════════════════════════════════════════════════════════
def approach_d():
    """PyMuPDF render where longest side = 800px → np.frombuffer → torch → GPU → pad only."""
    t_render = timer()
    t_transfer = timer()
    t_resize = timer()  # should be ~0, just padding

    with t_render:
        arrays = []
        for pf in pdf_files:
            doc = fitz.open(pf)
            page = doc.load_page(0)
            rect = page.rect
            long_side_pt = max(rect.width, rect.height)
            # We want long_side_pt * scale = TARGET_SIZE
            scale = TARGET_SIZE / long_side_pt
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            arrays.append(arr)
            doc.close()

    with t_transfer:
        tensors = []
        for arr in arrays:
            t = torch.from_numpy(arr).permute(2, 0, 1).float().to(device)
            tensors.append(t)

    with t_resize:
        batch = []
        for t in tensors:
            _, h, w = t.shape
            # No resize needed -- just pad to TARGET_SIZE x TARGET_SIZE
            pad_h = TARGET_SIZE - h
            pad_w = TARGET_SIZE - w
            if pad_h < 0 or pad_w < 0:
                # Safety: if slightly over due to rounding, crop
                t = t[:, :TARGET_SIZE, :TARGET_SIZE]
                pad_h = max(0, TARGET_SIZE - t.shape[1])
                pad_w = max(0, TARGET_SIZE - t.shape[2])
            t = F.pad(t.unsqueeze(0), (0, pad_w, 0, pad_h), value=255.0)
            batch.append(t)
        batch_tensor = torch.cat(batch, dim=0)

    total = t_render.elapsed + t_transfer.elapsed + t_resize.elapsed
    return {
        "render": t_render.elapsed,
        "transfer": t_transfer.elapsed,
        "resize": t_resize.elapsed,
        "total": total,
        "shape": tuple(batch_tensor.shape),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Approach E: Batched transfer with pinned memory + contiguous stacking
# ═════════════════════════════════════════════════════════════════════════════
def approach_e():
    """Like D but pre-allocate a pinned-memory batch tensor, fill it on CPU, single H2D copy."""
    t_render = timer()
    t_transfer = timer()
    t_resize = timer()

    with t_render:
        arrays = []
        for pf in pdf_files:
            doc = fitz.open(pf)
            page = doc.load_page(0)
            rect = page.rect
            long_side_pt = max(rect.width, rect.height)
            scale = TARGET_SIZE / long_side_pt
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            arrays.append(arr)
            doc.close()

    with t_transfer:
        # Pre-allocate pinned-memory batch tensor (filled with 255 = white padding)
        batch_cpu = torch.full(
            (NUM_PAGES, 3, TARGET_SIZE, TARGET_SIZE), 255.0,
            dtype=torch.float32, pin_memory=True
        )
        for i, arr in enumerate(arrays):
            t = torch.from_numpy(arr).permute(2, 0, 1).float()  # C, H, W
            h, w = t.shape[1], t.shape[2]
            h = min(h, TARGET_SIZE)
            w = min(w, TARGET_SIZE)
            batch_cpu[i, :, :h, :w] = t[:, :h, :w]
        # Single async H2D transfer
        batch_tensor = batch_cpu.to(device, non_blocking=True)

    with t_resize:
        # No resize needed -- padding was done during fill
        torch.cuda.synchronize()

    total = t_render.elapsed + t_transfer.elapsed + t_resize.elapsed
    return {
        "render": t_render.elapsed,
        "transfer": t_transfer.elapsed,
        "resize": t_resize.elapsed,
        "total": total,
        "shape": tuple(batch_tensor.shape),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Run benchmarks
# ═════════════════════════════════════════════════════════════════════════════
approaches = {
    "A: PIL path (current)":            approach_a,
    "B: PyMuPDF direct-to-numpy @200":  approach_b,
    "C: PyMuPDF low-DPI @80":           approach_c,
    "D: PyMuPDF exact-800px render":    approach_d,
    "E: D + pinned-mem batch xfer":     approach_e,
}

print("\n" + "=" * 72)
print(f"Benchmarking {NUM_PAGES} pages × {BENCH_ITERS} iterations (+ {WARMUP_ITERS} warmup)")
print("=" * 72)

# GPU warmup
_ = torch.randn(1, device=device)

for name, fn in approaches.items():
    # Warmup
    for _ in range(WARMUP_ITERS):
        fn()
        gc.collect()
        torch.cuda.empty_cache()

    # Bench
    results = []
    for _ in range(BENCH_ITERS):
        r = fn()
        results.append(r)
        gc.collect()
        torch.cuda.empty_cache()

    # Average
    avg = {k: np.mean([r[k] for r in results]) for k in ["render", "transfer", "resize", "total"]}
    std = {k: np.std([r[k] for r in results]) for k in ["render", "transfer", "resize", "total"]}

    print(f"\n--- {name} ---")
    print(f"  Output shape: {results[0]['shape']}")
    print(f"  Render:   {avg['render']:7.1f} ms  (std {std['render']:.1f})")
    print(f"  Transfer: {avg['transfer']:7.1f} ms  (std {std['transfer']:.1f})")
    print(f"  Resize:   {avg['resize']:7.1f} ms  (std {std['resize']:.1f})")
    print(f"  TOTAL:    {avg['total']:7.1f} ms  (std {std['total']:.1f})")

print("\n" + "=" * 72)
print("Done.")
