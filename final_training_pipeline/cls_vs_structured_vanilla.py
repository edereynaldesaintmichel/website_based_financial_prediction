"""
Compare vanilla ModernBERT CLS representations of web-stats text against
structured web-stats vectors (PCA'd to 90 % variance explained).

Converts FinancialBERT-tokenized chunks to plain text (removing table
markers, converting log-magnitude numbers to comma-formatted integers),
then encodes through vanilla ModernBERT.

Usage:
    python -m final_training_pipeline.cls_vs_structured_vanilla \
        --data /workspace/data/documents.pt \
        --stats-dir /workspace/data/stats \
        --id-to-domain /workspace/data/id_to_domain.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from split_utils import split_documents
from final_training_pipeline.train_web_stats import (
    find_marker, extract_web_stats_chunk, WEB_STATS_MARKER,
)
from final_training_pipeline.cls_vs_structured import (
    load_id_to_domain, extract_company_id, load_structured_vector,
    NUMERIC_FEATURES, eval_regression, build_mlp, train_mlp,
)

PRETRAINED_ID = "answerdotai/ModernBERT-base"
TABLE_START_ID = 50285  # [unused0]
TABLE_END_ID = 50286    # [unused1]


def financial_bert_to_text(chunk, tokenizer):
    """Convert a FinancialBERT chunk to plain text for vanilla ModernBERT.

    Removes table boundary markers and converts number placeholders from
    log-magnitude back to comma-formatted integers.
    """
    skip_ids = {TABLE_START_ID, TABLE_END_ID,
                tokenizer.cls_token_id, tokenizer.sep_token_id}

    ids = chunk["input_ids"]
    num_mask = chunk["is_number_mask"]
    num_vals = chunk["number_values"]

    segments = []
    token_run = []

    for i in range(len(ids)):
        tid = ids[i].item() if isinstance(ids[i], torch.Tensor) else ids[i]
        is_num = bool(num_mask[i].item() if isinstance(num_mask[i], torch.Tensor) else num_mask[i])

        if tid in skip_ids:
            continue

        if is_num:
            if token_run:
                segments.append(tokenizer.decode(token_run))
                token_run = []
            log_val = float(num_vals[i].item() if isinstance(num_vals[i], torch.Tensor) else num_vals[i])
            val = 10.0 ** log_val
            segments.append(f"{round(val):,}" if val >= 1 else f"{val:.4g}")
        else:
            token_run.append(tid)

    if token_run:
        segments.append(tokenizer.decode(token_run))

    return " ".join(segments)


def build_matched_dataset(documents, id_to_domain, stats_dir, cls_id, sep_id):
    chunks, structured = [], []
    n_no_id = n_no_domain = n_no_marker = n_no_stats = 0

    for doc in documents:
        company_id = extract_company_id(doc["source_file"])
        if company_id is None:
            n_no_id += 1
            continue
        domain = id_to_domain.get(company_id)
        if domain is None:
            n_no_domain += 1
            continue
        pos = find_marker(doc["input_ids"], WEB_STATS_MARKER)
        if pos < 0:
            n_no_marker += 1
            continue
        vec = load_structured_vector(stats_dir, domain)
        if vec is None:
            n_no_stats += 1
            continue

        chunk = extract_web_stats_chunk(doc, pos, cls_id, sep_id)
        chunks.append(chunk)
        structured.append(vec)

    print(f"  Matched: {len(chunks)} documents")
    print(f"  Skipped: {n_no_id} no id, {n_no_domain} no domain, "
          f"{n_no_marker} no marker, {n_no_stats} no stats")
    return chunks, np.array(structured, dtype=np.float32)


def _encode_vanilla_batch(model, encoded, indices, out, pad_id, device):
    max_len = max(len(encoded[i]["input_ids"]) for i in indices)

    input_ids = torch.full((len(indices), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(indices), max_len), dtype=torch.long)

    for batch_i, orig_i in enumerate(indices):
        ids = encoded[orig_i]["input_ids"]
        input_ids[batch_i, :len(ids)] = torch.tensor(ids)
        attention_mask[batch_i, :len(ids)] = 1

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    cls_emb = outputs.last_hidden_state[:, 0, :].float()
    for batch_i, orig_i in enumerate(indices):
        out[orig_i] = cls_emb[batch_i].cpu()


@torch.no_grad()
def encode_vanilla(model, tokenizer, texts, token_budget, device):
    """Encode texts through vanilla ModernBERT, return CLS embeddings."""
    encoded = [tokenizer(t, truncation=True, max_length=8192) for t in tqdm(texts, desc="  Tokenizing")]
    lengths = [len(e["input_ids"]) for e in encoded]

    sorted_indices = sorted(range(len(texts)), key=lambda i: lengths[i])
    out = torch.zeros(len(texts), 768)
    pad_id = tokenizer.pad_token_id

    batch, batch_max = [], 0
    batches = []
    for idx in sorted_indices:
        l = lengths[idx]
        new_max = max(batch_max, l)
        if batch and new_max * (len(batch) + 1) > token_budget:
            batches.append(batch)
            batch, batch_max = [idx], l
        else:
            batch.append(idx)
            batch_max = new_max
    if batch:
        batches.append(batch)

    for b in tqdm(batches, desc="  Encoding", unit="batch"):
        _encode_vanilla_batch(model, encoded, b, out, pad_id, device)

    return out.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--stats-dir", required=True)
    parser.add_argument("--id-to-domain", required=True)
    parser.add_argument("--token-budget", type=int, default=32768)
    parser.add_argument("--pca-variance", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_ID)
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    id_to_domain = load_id_to_domain(args.id_to_domain)
    print(f"{len(id_to_domain)} id→domain mappings")

    print("Loading documents...")
    t0 = time.time()
    documents = torch.load(args.data, map_location="cpu", weights_only=False)
    print(f"  {len(documents)} documents ({time.time() - t0:.1f}s)")

    train_docs, val_docs = split_documents(documents, args.val_ratio)
    del documents
    print(f"  Split: {len(train_docs)} train, {len(val_docs)} val")

    stats_dir = Path(args.stats_dir)

    print("\nBuilding matched dataset (train)...")
    train_chunks, train_structured = build_matched_dataset(
        train_docs, id_to_domain, stats_dir, cls_id, sep_id)
    print("Building matched dataset (val)...")
    val_chunks, val_structured = build_matched_dataset(
        val_docs, id_to_domain, stats_dir, cls_id, sep_id)
    del train_docs, val_docs

    if len(train_chunks) == 0 or len(val_chunks) == 0:
        print("ERROR: No matched data.")
        return

    print("\nConverting chunks to plain text...")
    train_texts = [financial_bert_to_text(c, tokenizer) for c in tqdm(train_chunks, desc="  Train")]
    val_texts = [financial_bert_to_text(c, tokenizer) for c in tqdm(val_chunks, desc="  Val")]
    del train_chunks, val_chunks

    print(f"\nSample text (first 500 chars):\n  {train_texts[0][:500]}")

    print("\nLoading vanilla ModernBERT...")
    model = AutoModel.from_pretrained(PRETRAINED_ID).to(device)
    model.eval()

    print("\nEncoding train set...")
    t0 = time.time()
    train_cls = encode_vanilla(model, tokenizer, train_texts, args.token_budget, device)
    print(f"  {train_cls.shape} ({time.time() - t0:.1f}s)")

    print("Encoding val set...")
    t0 = time.time()
    val_cls = encode_vanilla(model, tokenizer, val_texts, args.token_budget, device)
    print(f"  {val_cls.shape} ({time.time() - t0:.1f}s)")

    del model
    torch.cuda.empty_cache()

    # --- Normalize structured features & PCA ---
    mean = train_structured.mean(axis=0)
    std = train_structured.std(axis=0)
    std[std < 1e-8] = 1.0
    train_struct_norm = (train_structured - mean) / std
    val_struct_norm = (val_structured - mean) / std

    pca = PCA(n_components=args.pca_variance, svd_solver="full")
    train_pca = pca.fit_transform(train_struct_norm)
    val_pca = pca.transform(val_struct_norm)
    n_components = pca.n_components_
    print(f"\nPCA: {len(NUMERIC_FEATURES)} features → {n_components} components "
          f"({pca.explained_variance_ratio_.sum():.2%} variance explained)")

    # --- Normalize CLS embeddings ---
    cls_mean = train_cls.mean(axis=0)
    cls_std = train_cls.std(axis=0)
    cls_std[cls_std < 1e-8] = 1.0
    train_cls_norm = (train_cls - cls_mean) / cls_std
    val_cls_norm = (val_cls - cls_mean) / cls_std

    # --- Ridge baseline ---
    print("\nFitting Ridge regression...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(train_cls_norm, train_pca)
    pred_linear = ridge.predict(val_cls_norm)
    eval_regression(val_pca, pred_linear, "Ridge (vanilla CLS → PCA)")

    # --- Best MLP: 10k epochs ---
    print(f"\n{'='*60}")
    print("MLP [1024→512] drop=0.1 lr=5e-4 — 10k epochs")
    print(f"{'='*60}")

    pred, mlp_model, best_val = train_mlp(
        train_cls_norm, train_pca, val_cls_norm, val_pca,
        hidden_dims=[1024, 512],
        dropout=0.1,
        lr=5e-4,
        weight_decay=1e-2,
        epochs=10000,
        patience=10000,
    )
    n_params = sum(p.numel() for p in mlp_model.parameters())
    r2, comp_r2, comp_corr = eval_regression(val_pca, pred, "MLP [1024→512] vanilla ModernBERT (10k ep)")

    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<55s} {'R²':>8s} {'Corr':>8s} {'Params':>8s} {'ValLoss':>8s}")
    print("-" * 89)
    print(f"{'MLP [1024→512] vanilla (10k ep)':<55s} {r2:>8.4f} {np.mean(comp_corr):>8.4f} {n_params:>8d} {best_val:>8.4f}")


if __name__ == "__main__":
    main()
