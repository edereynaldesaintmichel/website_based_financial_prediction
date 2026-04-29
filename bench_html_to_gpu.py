#!/usr/bin/env python3
"""
Benchmark: HTML → GPU tensor pipeline for layout detection (800x800 images).
Heavily multi-threaded to find true throughput ceiling.

Approach A: Cached PDF → fitz render → numpy → GPU (multi-threaded fitz, pipelined GPU)
Approach B: Playwright screenshot (letter viewport) → JPEG → decode → GPU (concurrent pages)
Approach C: Playwright screenshot (800px viewport) → JPEG → decode → GPU (concurrent pages)
"""

import os, sys, time, asyncio, glob, queue, threading
import numpy as np
import torch
import torchvision.transforms.functional as TF
import fitz  # PyMuPDF
import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed

HTML_DIR = "/workspace/companies_house_html/companies_house_html_2021/"
PDF_DIR = "/workspace/pdf_cache/"
NUM_FILES = 50
TARGET_SIZE = (800, 800)
DPI = 200

LETTER_W_96 = 816
LETTER_H_96 = 1056
NARROW_W = 800
NARROW_H = 1035


def find_matching_files(n=NUM_FILES):
    html_files = sorted(glob.glob(os.path.join(HTML_DIR, "*.html")))
    pairs = []
    for hf in html_files:
        base = os.path.basename(hf).replace(".html", ".pdf")
        pdf_path = os.path.join(PDF_DIR, base)
        if os.path.exists(pdf_path):
            pairs.append((hf, pdf_path))
        if len(pairs) >= n:
            break
    print(f"Found {len(pairs)} HTML/PDF pairs (requested {n})")
    return pairs


# ─── Approach A: Multi-threaded fitz + pipelined GPU ──────────────────────

def _render_pdf_pages(pdf_path):
    """Render all pages of a PDF to numpy arrays using fitz. Thread-safe."""
    doc = fitz.open(pdf_path)
    mat = fitz.Matrix(DPI / 72, DPI / 72)
    pages = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3).copy()
        pages.append(arr)
    doc.close()
    return pages


def approach_a_threaded(pairs, num_workers=8):
    """Multi-threaded fitz rendering with pipelined GPU transfer."""
    total_pages = 0
    gpu_queue = queue.Queue(maxsize=num_workers * 4)
    gpu_done = threading.Event()

    # GPU consumer thread: pulls numpy arrays, transfers to GPU, resizes
    gpu_count = [0]
    def _gpu_consumer():
        while True:
            item = gpu_queue.get()
            if item is None:
                break
            arr = item
            t = torch.from_numpy(arr).permute(2, 0, 1).cuda()
            t = t.float() / 255.0
            resized = TF.resize(t, list(TARGET_SIZE), antialias=True)
            gpu_count[0] += 1

    gpu_thread = threading.Thread(target=_gpu_consumer, daemon=True)
    gpu_thread.start()

    t_wall_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(_render_pdf_pages, pdf_path): pdf_path
                   for _, pdf_path in pairs}
        for future in as_completed(futures):
            pages = future.result()
            total_pages += len(pages)
            for arr in pages:
                gpu_queue.put(arr)

    gpu_queue.put(None)
    gpu_thread.join()
    torch.cuda.synchronize()

    t_wall = time.perf_counter() - t_wall_start
    return total_pages, t_wall


def approach_a_threaded_batch(pairs, num_workers=8, batch_size=16):
    """Multi-threaded fitz rendering with batched GPU transfer."""
    total_pages = 0
    gpu_queue = queue.Queue(maxsize=num_workers * 4)
    gpu_batches = [0]

    def _gpu_consumer():
        batch = []
        while True:
            item = gpu_queue.get()
            if item is None:
                if batch:
                    _process_batch(batch)
                    gpu_batches[0] += 1
                break
            batch.append(item)
            if len(batch) >= batch_size:
                _process_batch(batch)
                gpu_batches[0] += 1
                batch = []

    def _process_batch(arrays):
        stacked = np.stack(arrays)  # (B, H, W, 3) — but different sizes, can't stack
        # Actually, images have different sizes. Process individually but minimize sync.
        for arr in arrays:
            t = torch.from_numpy(arr).permute(2, 0, 1).cuda()
            t = t.float() / 255.0
            TF.resize(t, list(TARGET_SIZE), antialias=True)

    gpu_thread = threading.Thread(target=_gpu_consumer, daemon=True)
    gpu_thread.start()

    t_wall_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(_render_pdf_pages, pdf_path): pdf_path
                   for _, pdf_path in pairs}
        for future in as_completed(futures):
            pages = future.result()
            total_pages += len(pages)
            for arr in pages:
                gpu_queue.put(arr)

    gpu_queue.put(None)
    gpu_thread.join()
    torch.cuda.synchronize()

    t_wall = time.perf_counter() - t_wall_start
    return total_pages, t_wall


def approach_a_sequential(pairs):
    """Sequential baseline for comparison."""
    total_pages = 0
    t_wall_start = time.perf_counter()

    for _, pdf_path in pairs:
        doc = fitz.open(pdf_path)
        mat = fitz.Matrix(DPI / 72, DPI / 72)
        for page in doc:
            pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3).copy()
            t = torch.from_numpy(arr).permute(2, 0, 1).cuda()
            t = t.float() / 255.0
            resized = TF.resize(t, list(TARGET_SIZE), antialias=True)
            total_pages += 1

        doc.close()

    torch.cuda.synchronize()
    t_wall = time.perf_counter() - t_wall_start
    return total_pages, t_wall


# ─── Approach B/C: Concurrent Playwright screenshots ──────────────────────

def slice_into_pages(img_array, page_height):
    h = img_array.shape[0]
    pages = []
    y = 0
    while y < h:
        end = min(y + page_height, h)
        chunk = img_array[y:end]
        if chunk.shape[0] < page_height * 0.1:
            break
        pages.append(chunk)
        y = end
    return pages


async def approach_playwright(pairs, viewport_w, viewport_h, concurrency=8, label="B"):
    """Concurrent Playwright screenshots with pipelined GPU transfer."""
    from playwright.async_api import async_playwright

    total_pages = 0
    gpu_queue = queue.Queue(maxsize=64)

    def _gpu_consumer():
        count = 0
        while True:
            item = gpu_queue.get()
            if item is None:
                break
            arr = item
            t = torch.from_numpy(arr).permute(2, 0, 1).cuda()
            t = t.float() / 255.0
            TF.resize(t, list(TARGET_SIZE), antialias=True)
            count += 1
        return count

    gpu_thread = threading.Thread(target=_gpu_consumer, daemon=True)
    gpu_thread.start()

    pw = await async_playwright().start()
    browser = await pw.chromium.launch(headless=True)

    sem = asyncio.Semaphore(concurrency)
    page_lock = asyncio.Lock()
    pages_total = [0]

    async def _process_one(html_path):
        async with sem:
            try:
                context = await browser.new_context(
                    viewport={"width": viewport_w, "height": viewport_h},
                    device_scale_factor=1,
                )
                page = await context.new_page()
                await page.goto(f"file://{html_path}", wait_until="load", timeout=30_000)
                screenshot_bytes = await page.screenshot(
                    full_page=True, type="jpeg", quality=85
                )
                await page.close()
                await context.close()
            except Exception as e:
                print(f"  SKIP {os.path.basename(html_path)}: {e}")
                return

        buf = np.frombuffer(screenshot_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        chunks = slice_into_pages(img, viewport_h)
        for chunk in chunks:
            gpu_queue.put(chunk.copy())
        async with page_lock:
            pages_total[0] += len(chunks)

    t_wall_start = time.perf_counter()

    tasks = [_process_one(html_path) for html_path, _ in pairs]
    await asyncio.gather(*tasks)

    gpu_queue.put(None)
    gpu_thread.join()
    torch.cuda.synchronize()

    t_wall = time.perf_counter() - t_wall_start

    await browser.close()
    await pw.stop()

    return pages_total[0], t_wall


# ─── Run everything ──────────────────────────────────────────────────────

async def main():
    pairs = find_matching_files(NUM_FILES)
    if not pairs:
        print("ERROR: No matching HTML/PDF pairs found.")
        sys.exit(1)

    n = len(pairs)
    print(f"\n{'='*70}")
    print(f"  BENCHMARK: HTML → GPU (multi-threaded)  ({n} files)")
    print(f"{'='*70}\n")

    # Count total PDF pages for reference
    total_pdf_pages = 0
    for _, pdf_path in pairs:
        doc = fitz.open(pdf_path)
        total_pdf_pages += len(doc)
        doc.close()
    print(f"Total PDF pages across {n} files: {total_pdf_pages}\n")

    # Warmup GPU
    dummy = torch.randn(3, 800, 800, device="cuda")
    del dummy
    torch.cuda.synchronize()

    results = []

    # ── A1: Sequential baseline ──
    print("▶ A1: Sequential (fitz → GPU, no threading)...")
    pages, wall = approach_a_sequential(pairs)
    pps = pages / wall
    results.append(("A1: Sequential", pages, wall, pps))
    print(f"   {pages} pages in {wall:.2f}s = {pps:.1f} pages/s\n")

    # ── A2: 4 workers ──
    print("▶ A2: Threaded fitz (4 workers) + pipelined GPU...")
    pages, wall = approach_a_threaded(pairs, num_workers=4)
    pps = pages / wall
    results.append(("A2: 4 threads", pages, wall, pps))
    print(f"   {pages} pages in {wall:.2f}s = {pps:.1f} pages/s\n")

    # ── A3: 8 workers ──
    print("▶ A3: Threaded fitz (8 workers) + pipelined GPU...")
    pages, wall = approach_a_threaded(pairs, num_workers=8)
    pps = pages / wall
    results.append(("A3: 8 threads", pages, wall, pps))
    print(f"   {pages} pages in {wall:.2f}s = {pps:.1f} pages/s\n")

    # ── A4: 16 workers ──
    print("▶ A4: Threaded fitz (16 workers) + pipelined GPU...")
    pages, wall = approach_a_threaded(pairs, num_workers=16)
    pps = pages / wall
    results.append(("A4: 16 threads", pages, wall, pps))
    print(f"   {pages} pages in {wall:.2f}s = {pps:.1f} pages/s\n")

    # ── B: Playwright letter viewport ──
    print("▶ B: Playwright JPEG (816x1056, 8 concurrent)...")
    pages, wall = await approach_playwright(pairs, LETTER_W_96, LETTER_H_96, concurrency=8, label="B")
    pps = pages / wall
    results.append(("B: PW letter 8x", pages, wall, pps))
    print(f"   {pages} pages in {wall:.2f}s = {pps:.1f} pages/s\n")

    # ── C: Playwright narrow viewport ──
    print("▶ C: Playwright JPEG (800x1035, 8 concurrent)...")
    pages, wall = await approach_playwright(pairs, NARROW_W, NARROW_H, concurrency=8, label="C")
    pps = pages / wall
    results.append(("C: PW narrow 8x", pages, wall, pps))
    print(f"   {pages} pages in {wall:.2f}s = {pps:.1f} pages/s\n")

    # ── B2: Playwright letter, more concurrency ──
    print("▶ B2: Playwright JPEG (816x1056, 16 concurrent)...")
    pages, wall = await approach_playwright(pairs, LETTER_W_96, LETTER_H_96, concurrency=16, label="B2")
    pps = pages / wall
    results.append(("B2: PW letter 16x", pages, wall, pps))
    print(f"   {pages} pages in {wall:.2f}s = {pps:.1f} pages/s\n")

    # ── Summary ──
    print(f"\n{'='*70}")
    print("  RESULTS")
    print(f"{'='*70}")
    print(f"\n{'Approach':<25} {'Pages':>6} {'Time (s)':>9} {'Pages/s':>9} {'Speedup':>8}")
    print("-" * 62)
    baseline_pps = results[0][3]
    for name, pages, wall, pps in results:
        speedup = pps / baseline_pps
        print(f"  {name:<23} {pages:>6} {wall:>9.2f} {pps:>9.1f} {speedup:>7.1f}x")

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    asyncio.run(main())
