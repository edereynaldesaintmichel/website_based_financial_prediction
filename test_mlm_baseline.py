"""
Vanilla ModernBERT MLM baseline on SEC 10-K filings.

Tokenizes a raw markdown document with the standard ModernBERT tokenizer,
masks 15% of pure-text tokens (skipping any token whose stripped text matches
\\d+), runs inference, and reports loss + accuracy. Meant as a baseline to
compare against the FinancialModernBert fine-tuned model.

Usage:
    python test_mlm_baseline.py \
        --source_file 1750_2018-07-11.md \
        --max_chunks 5
"""
import argparse
import os
import random
import re
import sys

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, ModernBertForMaskedLM
from tqdm import tqdm

RAW_DIR = "training_data/raw/SEC_10k_markdown"
NUMBER_RE = re.compile(r"^\d+$")


def is_number_token(token_str):
    return bool(NUMBER_RE.match(token_str.strip()))


def chunk_tokens(input_ids, chunk_size):
    chunks = []
    for i in range(0, len(input_ids), chunk_size):
        chunks.append(input_ids[i : i + chunk_size])
    return chunks


def mask_text_tokens(input_ids, tokenizer, mask_prob=0.15):
    """Mask only pure-text tokens (skip numbers, CLS, SEP, PAD)."""
    skip_ids = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id}
    masked_ids = list(input_ids)
    labels = [-100] * len(input_ids)

    for i, tid in enumerate(input_ids):
        if tid in skip_ids:
            continue
        decoded = tokenizer.decode([tid])
        if is_number_token(decoded):
            continue
        if random.random() < mask_prob:
            labels[i] = tid
            r = random.random()
            if r < 0.8:
                masked_ids[i] = tokenizer.mask_token_id
            elif r < 0.9:
                masked_ids[i] = random.randint(0, tokenizer.vocab_size - 1)

    return masked_ids, labels


def main():
    parser = argparse.ArgumentParser(description="Vanilla ModernBERT MLM baseline")
    parser.add_argument("--raw_dir", default=RAW_DIR)
    parser.add_argument("--source_file", type=str, default=None,
                        help="Filename in raw_dir (e.g. '1750_2018-07-11.md'). Random if omitted.")
    parser.add_argument("--model_name", default="answerdotai/ModernBERT-base")
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--max_chunks", type=int, default=0)
    parser.add_argument("--mask_prob", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available()
                              else "cpu")
    print(f"Device: {device}")

    # Pick a file
    if args.source_file:
        filepath = os.path.join(args.raw_dir, args.source_file)
    else:
        files = [f for f in os.listdir(args.raw_dir) if f.endswith(".md")]
        filepath = os.path.join(args.raw_dir, random.choice(files))
    source_name = os.path.basename(filepath)

    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"Document: {source_name} ({len(text)} chars)")

    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    encoded = tokenizer.encode(text, add_special_tokens=False)
    print(f"  {len(encoded)} tokens")

    # Chunk (no CLS/SEP per chunk — raw subwords)
    chunk_size = args.max_tokens - 2  # leave room for CLS/SEP
    raw_chunks = chunk_tokens(encoded, chunk_size)
    # Wrap each chunk with CLS / SEP
    chunks = []
    for c in raw_chunks:
        chunks.append([tokenizer.cls_token_id] + c + [tokenizer.sep_token_id])

    print(f"  {len(chunks)} chunks of up to {args.max_tokens} tokens")

    if args.max_chunks > 0:
        chunks = chunks[: args.max_chunks]

    # Load model
    print(f"Loading {args.model_name}...")
    model = ModernBertForMaskedLM.from_pretrained(args.model_name)
    model = model.to(device)
    model.eval()

    # Inference
    total_masked = 0
    total_correct = 0
    total_loss = 0.0
    chunk_stats = []

    for ci, chunk_ids in enumerate(tqdm(chunks, desc="Inference", unit="chunk")):
        masked_ids, labels = mask_text_tokens(chunk_ids, tokenizer, args.mask_prob)
        n_masked = sum(1 for l in labels if l != -100)
        if n_masked == 0:
            chunk_stats.append({"index": ci, "len": len(chunk_ids), "masked": 0,
                                "correct": 0, "loss": 0.0})
            continue

        t_input = torch.tensor([masked_ids], dtype=torch.long, device=device)
        t_labels = torch.tensor([labels], dtype=torch.long, device=device)
        t_attn = torch.ones_like(t_input)

        with torch.no_grad():
            out = model(input_ids=t_input, attention_mask=t_attn)
            logits = out.logits[0]  # [seq_len, vocab]

        mask_positions = [i for i, l in enumerate(labels) if l != -100]
        mask_logits = logits[mask_positions]
        mask_labels = t_labels[0, mask_positions]

        loss = F.cross_entropy(mask_logits, mask_labels).item()
        preds = mask_logits.argmax(dim=-1)
        correct = (preds == mask_labels).sum().item()

        total_masked += n_masked
        total_correct += correct
        total_loss += loss * n_masked

        chunk_stats.append({"index": ci, "len": len(chunk_ids), "masked": n_masked,
                            "correct": correct, "loss": loss})

    avg_loss = total_loss / total_masked if total_masked else 0
    acc = 100 * total_correct / total_masked if total_masked else 0

    # Output
    if args.output:
        output_path = args.output
    else:
        stem = os.path.splitext(source_name)[0]
        output_path = f"{stem}_baseline.md"

    md = []
    md.append(f"# Vanilla ModernBERT MLM Baseline: `{source_name}`\n")
    md.append("| Setting | Value |")
    md.append("|---|---|")
    md.append(f"| Model | `{args.model_name}` |")
    md.append(f"| Mask probability | {args.mask_prob} |")
    md.append(f"| Masked token types | text only (tokens matching `\\d+` excluded) |")
    md.append(f"| Seed | {args.seed} |")
    md.append(f"| Chunks | {len(chunks)} |")
    md.append(f"| Device | {device} |")
    md.append("")
    md.append("## Results\n")
    md.append("| Metric | Value |")
    md.append("|---|---|")
    md.append(f"| Total text tokens masked | {total_masked} |")
    md.append(f"| Correct predictions | {total_correct} |")
    md.append(f"| **Accuracy** | **{acc:.1f}%** |")
    md.append(f"| **Avg cross-entropy loss** | **{avg_loss:.4f}** |")
    md.append("")
    md.append("## Per-chunk breakdown\n")
    md.append("| Chunk | Tokens | Masked | Correct | Accuracy | Loss |")
    md.append("|---|---|---|---|---|---|")
    for s in chunk_stats:
        if s["masked"] > 0:
            ca = 100 * s["correct"] / s["masked"]
            md.append(f"| {s['index']} | {s['len']} | {s['masked']} | {s['correct']} | {ca:.0f}% | {s['loss']:.4f} |")
        else:
            md.append(f"| {s['index']} | {s['len']} | 0 | — | — | — |")
    md.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\nSaved to {output_path}")
    print(f"  Masked: {total_masked}")
    print(f"  Accuracy: {total_correct}/{total_masked} ({acc:.1f}%)")
    print(f"  Avg loss: {avg_loss:.4f}")


if __name__ == "__main__":
    main()
