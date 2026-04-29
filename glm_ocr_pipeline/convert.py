#!/usr/bin/env python3
"""
HTML → Markdown via GLM-OCR SDK.

1. HTML → PDF (Playwright)
2. Start vLLM
3. Feed each PDF through glmocr.Pipeline (layout + OCR end-to-end)

Usage:
    python3 convert.py <input_dir_or_zip> [--limit 5] [--output out.jsonl]
"""

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from tqdm import tqdm


async def html_to_pdf_batch(html_paths: list[Path], pdf_dir: Path,
                            concurrency: int = 4) -> list[tuple[str, str]]:
    from playwright.async_api import async_playwright

    pdf_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        pbar = tqdm(total=len(html_paths), desc="HTML → PDF", unit="file")

        async def convert_one(html_path: Path):
            pdf_path = pdf_dir / f"{html_path.stem}.pdf"
            if pdf_path.exists():
                pbar.update(1)
                return (html_path.name, "skipped")
            async with sem:
                try:
                    page = await browser.new_page()
                    await page.goto(
                        f"file://{html_path.resolve()}",
                        wait_until="load", timeout=120_000,
                    )
                    tmp = pdf_path.with_suffix(f".tmp.{os.getpid()}")
                    await page.pdf(path=str(tmp), format="Letter", print_background=True)
                    os.replace(tmp, pdf_path)
                    await page.close()
                    pbar.update(1)
                    return (html_path.name, "ok")
                except Exception as e:
                    pbar.update(1)
                    return (html_path.name, f"error: {e}")

        results = await asyncio.gather(*[convert_one(p) for p in html_paths])
        pbar.close()
        await browser.close()

    return results


def run_pipeline(pdf_files: list[Path], jsonl_path: Path, config_path: str):
    """Feed each PDF through glmocr.Pipeline (handles layout + OCR)."""
    from glmocr import Pipeline
    from glmocr.config import load_config

    cfg = load_config(config_path).pipeline
    pipeline = Pipeline(cfg)
    pipeline.start()

    existing: set[str] = set()
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        existing.add(json.loads(line)["stem"])
                    except (json.JSONDecodeError, KeyError):
                        pass

    todo = [p for p in pdf_files if p.stem not in existing]
    if not todo:
        print("All files already OCR'd!")
        pipeline.stop()
        return 0, 0

    pbar = tqdm(total=len(todo), desc="OCR", unit="file")
    n_done = 0
    n_errors = 0

    for pdf_path in todo:
        try:
            request_data = {
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "image_url",
                        "image_url": {"url": f"file://{pdf_path.resolve()}"},
                    }],
                }]
            }

            for result in pipeline.process(request_data):
                md = result.markdown_result or ""
                line = json.dumps(
                    {"stem": pdf_path.stem, "markdown": md},
                    ensure_ascii=False,
                ) + "\n"
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()
                n_done += 1
        except Exception as e:
            tqdm.write(f"  ERROR {pdf_path.stem}: {e}")
            n_errors += 1
        pbar.update(1)

    pbar.close()
    pipeline.stop()
    return n_done, n_errors


async def main():
    ap = argparse.ArgumentParser(description="HTML filings → markdown via GLM-OCR")
    ap.add_argument("input", help="Input directory or .zip of HTML files")
    ap.add_argument("--output", help="Output .jsonl path")
    ap.add_argument("--limit", type=int, default=0, help="Process only first N files")
    ap.add_argument("--port", type=int, default=8001, help="vLLM server port")
    args = ap.parse_args()

    input_path = Path(args.input)

    if input_path.suffix == ".zip":
        input_dir = input_path.with_suffix("")
        if not input_dir.exists():
            print(f"Extracting {input_path} ...")
            with zipfile.ZipFile(input_path) as zf:
                zf.extractall(input_dir)
    else:
        input_dir = input_path

    if not input_dir.is_dir():
        sys.exit(f"Error: {input_dir} is not a directory")

    html_files = sorted(
        f for f in input_dir.rglob("*.html")
        if not f.name.startswith("._")
    )
    if args.limit > 0:
        html_files = html_files[:args.limit]
    if not html_files:
        sys.exit(f"No HTML files found in {input_dir}")

    if args.output:
        jsonl_path = Path(args.output)
    else:
        jsonl_path = input_dir.parent / f"{input_dir.name}_cleaned_up.jsonl"
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    existing: set[str] = set()
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        existing.add(json.loads(line)["stem"])
                    except (json.JSONDecodeError, KeyError):
                        pass

    todo = [f for f in html_files if f.stem not in existing]
    print(f"Input:  {input_dir}  ({len(html_files)} HTML, {len(existing)} already done)")
    print(f"Output: {jsonl_path}")

    if not todo:
        print("All files already processed!")
        return
    print(f"To process: {len(todo)}\n")

    pdf_dir = Path(os.environ.get("GLM_OCR_PDF_CACHE", "/workspace/pdf_cache"))
    pdf_dir.mkdir(parents=True, exist_ok=True)
    config_path = str(Path(__file__).parent / "config.yaml")
    t0 = time.time()

    # ── Step 1: HTML → PDF ──
    print("=== Step 1: HTML → PDF ===")
    results = await html_to_pdf_batch(todo, pdf_dir)
    n_ok = sum(1 for _, s in results if s == "ok")
    n_skip = sum(1 for _, s in results if s == "skipped")
    errors = [(n, s) for n, s in results if s.startswith("error")]
    print(f"  {n_ok} converted, {n_skip} skipped, {len(errors)} errors")
    for name, err in errors[:10]:
        print(f"    {name}: {err}")

    successful_stems = {Path(n).stem for n, s in results if s in ("ok", "skipped")}
    pdf_files = sorted(p for p in pdf_dir.glob("*.pdf") if p.stem in successful_stems)
    if not pdf_files:
        print("No PDFs to process!")
        return

    # ── Step 2: Start vLLM ──
    vllm_proc = None
    try:
        with socket.create_connection(("127.0.0.1", args.port), timeout=2):
            pass
        print(f"\n=== Step 2: vLLM already running on port {args.port} ===")
    except OSError:
        print(f"\n=== Step 2: Starting vLLM on port {args.port} ===")
        vllm_cmd = [
            "vllm", "serve", "zai-org/GLM-OCR",
            "--served-model-name", "glm-ocr",
            "--port", str(args.port),
            "--allowed-local-media-path", "/",
            "--gpu-memory-utilization", "0.7",
            "--max-num-seqs", "512",
            "--enable-prefix-caching",
            "--dtype", "bfloat16",
            "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
        ]
        vllm_log = open("vllm.log", "w")
        vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=vllm_log)
        print(f"  vLLM started (PID {vllm_proc.pid}), logging to vllm.log")

        for i in range(1, 601):
            if vllm_proc.poll() is not None:
                sys.exit("  ERROR: vLLM exited. Check vllm.log")
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=2):
                    pass
                print(f"  vLLM ready ({i}s)")
                break
            except OSError:
                if i % 30 == 0:
                    print(f"  Still waiting... ({i}s)")
                time.sleep(1)
        else:
            sys.exit("  ERROR: vLLM timeout after 10min")

        import urllib.request
        for i in range(1, 121):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2)
                print(f"  Health check passed ({i}s after port open)")
                break
            except Exception:
                if i % 10 == 0:
                    print(f"  Waiting for health endpoint... ({i}s)")
                time.sleep(1)
        else:
            sys.exit("  ERROR: vLLM health check timeout after 2min")

    # ── Step 3: OCR via Pipeline ──
    print(f"\n=== Step 3: OCR ({len(pdf_files)} files) ===")
    n_done, n_errors = run_pipeline(pdf_files, jsonl_path, config_path)

    elapsed = time.time() - t0
    size_mb = jsonl_path.stat().st_size / 1024 / 1024
    print(f"\nDone! {n_done} files in {elapsed:.0f}s → {jsonl_path} ({size_mb:.1f} MB)")
    if n_errors:
        print(f"  {n_errors} errors")


if __name__ == "__main__":
    asyncio.run(main())
