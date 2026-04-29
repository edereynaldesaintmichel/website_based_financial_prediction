#!/bin/bash
# Setup for the Companies House HTML OCR pipeline on vast.ai (single GPU).
# Installs deps, downloads data, then runs the 3-phase convert pipeline.
set -e

INPUT_ZIP="${INPUT_ZIP:-/workspace/companies_house_html.zip}"
OUTPUT_JSONL="${OUTPUT_JSONL:-/workspace/companies_house_html_cleaned_up.jsonl}"
HF_REPO="${HF_REPO:-edereynal/financial_prediction}"
HF_JSONL_FILE="${HF_JSONL_FILE:-companies_house_html_2021_cleaned_up.jsonl}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

touch ~/.no_auto_tmux

# ── Kill any existing vLLM ──────────────────────────────────────────────
EXISTING_VLLM=$(pgrep -f "vllm serve" || true)
if [ -n "$EXISTING_VLLM" ]; then
    echo "Killing existing vLLM: $EXISTING_VLLM"
    kill $EXISTING_VLLM 2>/dev/null
    sleep 2
fi

# ── 1. Dependencies ────────────────────────────────────────────────────
echo "=== [1/3] Installing dependencies ==="
pip install --quiet --upgrade \
    "mistral_common>=1.6.0" \
    "huggingface_hub>=1.0" \
    aiohttp aiofiles tqdm \
    playwright \
    "glmocr[selfhosted]"
pip install --quiet --force-reinstall --no-deps \
    git+https://github.com/huggingface/transformers.git
python3 -m playwright install --with-deps chromium
echo "  Done."

# ── 2. Download partial checkpoint from HuggingFace ──────────────────
echo ""
echo "=== [2/3] Loading data ==="

if [ ! -f "$INPUT_ZIP" ]; then
    echo "  ERROR: $INPUT_ZIP not found. Upload it via SCP first." && exit 1
fi

if [ -f "$OUTPUT_JSONL" ]; then
    echo "  $OUTPUT_JSONL exists, skipping checkpoint download."
else
    echo "  Downloading checkpoint from HuggingFace ($HF_REPO) ..."
    hf download "$HF_REPO" "$HF_JSONL_FILE" \
        --repo-type dataset --local-dir /tmp/hf_dl
    mv "/tmp/hf_dl/$HF_JSONL_FILE" "$OUTPUT_JSONL"
    rm -rf /tmp/hf_dl
fi

# ── 3. Run pipeline ──────────────────────────────────────────────────
# convert.py handles everything:
#   Phase 1: HTML → PDF → layout detection (GPU: small layout model)
#   Phase 2: Start vLLM (GPU: full VRAM, layout model unloaded)
#   Phase 3: OCR via vLLM
echo ""
echo "=== [3/3] Running pipeline ==="
python3 "$SCRIPT_DIR/convert.py" "$INPUT_ZIP" --output "$OUTPUT_JSONL"
echo ""
echo "=== ALL DONE ==="
