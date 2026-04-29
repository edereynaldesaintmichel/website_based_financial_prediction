"""
Generate a CLS cache for an arbitrary documents.pt file.

Runs the frozen T5 encoder on every document, extracts the [CLS] embedding
from each chunk, and saves {doc_idx -> Tensor(n_chunks, D)} — the same
format as the per-epoch caches produced by cls_aggregator_training_pipeline.

Unlike the aggregator training pipeline, this does NOT split documents into
train/val — every document gets a single global index. This is appropriate
for the 2021 walk-forward validation set.

Usage:
    python -m final_training_pipeline.generate_cls_cache \
        --data /workspace/data/documents_base2021.pt \
        --encoder-checkpoint /workspace/data/encoder/full_model.pt \
        --output /workspace/data/cls_cache_2021.pt \
        --encoder-token-budget 32768
"""
import argparse
import os
import random
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunk_utils import (
    get_token_info, get_boundaries, chunk_spans, extract_chunk, pad_and_collate,
)
from financial_bert import FinancialModernBertConfig
from t5_style_training_pipeline.decoder import T5StyleModel

PRETRAINED_ID = "answerdotai/ModernBERT-base"
CHUNK_MIN = 128
CHUNK_MAX = 1024
MIN_DOC_CHUNKS = 3


def load_encoder(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = FinancialModernBertConfig.from_pretrained(PRETRAINED_ID)
    config.num_magnitude_bins = ckpt["args"].get("num_magnitude_bins", 128)

    model = T5StyleModel(config)
    state_dict = {k.removeprefix("_orig_mod."): v
                  for k, v in ckpt["model_state_dict"].items()
                  if not k.removeprefix("_orig_mod.").startswith("decoder.")}
    del ckpt
    model.load_state_dict(state_dict, strict=False)
    del state_dict

    model.encoder.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    del model.decoder
    torch.cuda.empty_cache()

    model.to(device)
    n_enc = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    print(f"  Loaded encoder: {n_enc:.1f}M params (frozen)")
    return model


def chunk_documents(documents, tok_info, seed):
    cls_id = tok_info["cls_id"]
    sep_id = tok_info["sep_id"]
    nl_ids = tok_info["newline_ids"]

    rng_state = random.getstate()
    random.seed(seed)
    try:
        all_chunks = []
        for doc_idx, doc in enumerate(documents):
            content_len = len(doc["input_ids"]) - 2
            if content_len < 1:
                continue
            boundaries = get_boundaries(doc["input_ids"], nl_ids)
            target = random.randint(CHUNK_MIN, CHUNK_MAX)
            spans = chunk_spans(content_len, boundaries, lambda t=target: t)
            if len(spans) < MIN_DOC_CHUNKS:
                continue
            for ci, (s, e) in enumerate(spans):
                chunk = extract_chunk(doc, s, e, cls_id, sep_id)
                chunk["doc_idx"] = doc_idx
                chunk["chunk_idx"] = ci
                all_chunks.append(chunk)
    finally:
        random.setstate(rng_state)

    n = len(all_chunks)
    avg = sum(c["seq_length"] for c in all_chunks) / max(n, 1)
    print(f"  Chunks: {n} (avg {avg:.0f} tokens)")
    return all_chunks


def form_encoder_batches(items, token_budget):
    batches, current, current_max = [], [], 0
    for item in items:
        l = item["seq_length"]
        new_max = max(current_max, l)
        if current and new_max * (len(current) + 1) > token_budget:
            batches.append(current)
            current, current_max = [item], l
        else:
            current.append(item)
            current_max = new_max
    if current:
        batches.append(current)
    return batches


@torch.no_grad()
def compute_all_cls(model, enc_chunks, device, token_budget, pad_id):
    batches = form_encoder_batches(enc_chunks, token_budget)

    hidden_size = None
    results = {}

    for batch in tqdm(batches, desc="  CLS embeddings", unit="batch"):
        ids, num_mask, num_vals, attn_mask = pad_and_collate(batch, pad_id)
        ids = ids.to(device)
        num_mask = num_mask.to(device)
        num_vals = num_vals.to(device)
        attn_mask = attn_mask.to(device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            embeds = model._build_embeds(
                ids, num_vals, num_mask,
                model._get_encoder_tok_embeddings(),
                model.encoder.number_embedder,
            )
            out = model.encoder.modernbert(
                inputs_embeds=embeds, attention_mask=attn_mask,
            )
        cls_vecs = out.last_hidden_state[:, 0, :].float().cpu()
        if hidden_size is None:
            hidden_size = cls_vecs.shape[1]

        for i, chunk in enumerate(batch):
            d, c = chunk["doc_idx"], chunk["chunk_idx"]
            results.setdefault(d, {})[c] = cls_vecs[i]

    torch.cuda.empty_cache()

    if hidden_size is None:
        hidden_size = 768

    doc_cls = {}
    for d, cd in results.items():
        n = max(cd.keys()) + 1
        t = torch.zeros(n, hidden_size)
        for ci, v in cd.items():
            t[ci] = v
        doc_cls[d] = t

    return doc_cls


def main():
    parser = argparse.ArgumentParser(
        description="Generate CLS cache for a documents.pt file")
    parser.add_argument("--data", required=True,
                        help="Path to documents.pt")
    parser.add_argument("--encoder-checkpoint", required=True,
                        help="Path to T5-style encoder checkpoint (full_model.pt)")
    parser.add_argument("--output", required=True,
                        help="Output path for the CLS cache .pt file")
    parser.add_argument("--encoder-token-budget", type=int, default=32768,
                        help="Max tokens per encoder batch")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"Device: {device}")

    print(f"\nLoading documents from {args.data}...")
    documents = torch.load(args.data, map_location="cpu", weights_only=False)
    print(f"  {len(documents)} documents")

    print(f"\nLoading encoder from {args.encoder_checkpoint}...")
    model = load_encoder(args.encoder_checkpoint, device)

    tok_info = get_token_info(PRETRAINED_ID)

    print("\nChunking documents...")
    all_chunks = chunk_documents(documents, tok_info, args.seed)
    del documents
    all_chunks.sort(key=lambda c: c["seq_length"])

    print("\nComputing CLS embeddings...")
    doc_cls = compute_all_cls(
        model, all_chunks, device,
        args.encoder_token_budget, tok_info["pad_id"],
    )
    del all_chunks, model
    torch.cuda.empty_cache()

    print(f"\nCLS cache: {len(doc_cls)} documents")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save(doc_cls, args.output)
    mb = os.path.getsize(args.output) / 1e6
    print(f"Saved to {args.output} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
