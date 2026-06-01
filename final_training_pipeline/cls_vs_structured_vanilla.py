"""
Probe vanilla ModernBERT (off-the-shelf, no number-aware tokenizer) on the same
SEC-financials task as cls_vs_structured.py.

Each row of `flat_data.pt` is rendered as an HTML table of (field name, value)
pairs — field names humanised from CamelCase, values written in US notation
("1,200" for 1.2e3) as plain text — then encoded through vanilla ModernBERT. We
fit an MLP from the CLS embedding to PCA(structured financials).

Usage:
    python -m final_training_pipeline.cls_vs_structured_vanilla \
        --data "/Users/eloireynal/Documents/My projects/SEC prediction/flat_data.pt"
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from final_training_pipeline.sec_table_data import (
    load_flat_data, build_target_matrix, humanize, render_table_vanilla,
)
from final_training_pipeline.cls_vs_structured import (
    split_indices, eval_regression, build_mlp, train_mlp, save_and_upload_mlp,
)

PRETRAINED_ID = "answerdotai/ModernBERT-base"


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


def _tokenize_all(tokenizer, texts, max_length, chunk=2000):
    """Tokenize texts via the fast tokenizer's native multi-core batch path.

    Calling the tokenizer once per text runs single-threaded (no parallelism
    within one short sequence); handing it a list lets the Rust tokenizer spread
    work across all CPU cores. Chunked to bound peak memory and show progress."""
    encoded = []
    for s in tqdm(range(0, len(texts), chunk), desc="  Tokenizing", unit="chunk"):
        batch = tokenizer(texts[s:s + chunk], truncation=True, max_length=max_length)
        encoded.extend({"input_ids": ids} for ids in batch["input_ids"])
    return encoded


@torch.no_grad()
def encode_vanilla(model, tokenizer, texts, token_budget, device):
    """Encode texts through vanilla ModernBERT, return CLS embeddings."""
    encoded = _tokenize_all(tokenizer, texts, max_length=8192)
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
    parser.add_argument("--data", required=True, help="Path to flat_data.pt")
    parser.add_argument("--token-budget", type=int, default=32768)
    parser.add_argument("--pca-variance", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Cap number of rows used (default: all ≈335k)")
    parser.add_argument("--save-path", default="checkpoints/mlp_cls_to_structured_vanilla.pt",
                        help="Local path to save the best MLP bundle")
    parser.add_argument("--hf-repo-path", default="mlp/cls_to_structured_vanilla.pt",
                        help="Destination path inside the HF dataset repo")
    parser.add_argument("--no-upload", action="store_true",
                        help="Save the MLP locally but skip the HF upload")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_ID)

    print(f"\nLoading SEC financials from {args.data}...")
    t0 = time.time()
    fields, data, idx_to_currency = load_flat_data(args.data)
    labels = [humanize(f) for f in fields]
    structured, feature_names = build_target_matrix(data, fields)
    print(f"  {data.shape[0]} rows × {data.shape[1]} fields "
          f"({len(feature_names)} numeric target features) ({time.time() - t0:.1f}s)")

    train_idx, val_idx = split_indices(
        data.shape[0], args.val_ratio, args.max_samples)
    print(f"  Split: {len(train_idx)} train, {len(val_idx)} val")

    train_structured = structured[train_idx]
    val_structured = structured[val_idx]

    print("\nRendering tables to text...")
    train_texts = [render_table_vanilla(data[i], fields, labels, idx_to_currency)
                   for i in tqdm(train_idx, desc="  Train")]
    val_texts = [render_table_vanilla(data[i], fields, labels, idx_to_currency)
                 for i in tqdm(val_idx, desc="  Val")]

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
    print(f"\nPCA: {len(feature_names)} features → {n_components} components "
          f"({pca.explained_variance_ratio_.sum():.2%} variance explained)")

    # --- MLP: 10k epochs ---
    print(f"\n{'='*60}")
    print("MLP [1024→512] drop=0.1 lr=5e-4 — 10k epochs")
    print(f"{'='*60}")

    pred, mlp_model, best_val = train_mlp(
        train_cls, train_pca, val_cls, val_pca,
        hidden_dims=[1024, 512],
        dropout=0.1,
        lr=5e-4,
        weight_decay=1e-2,
        epochs=10000,
        patience=10000,
    )
    n_params = sum(p.numel() for p in mlp_model.parameters())
    r2, comp_r2, comp_corr = eval_regression(val_pca, pred, "MLP [1024→512] vanilla ModernBERT (10k ep)")

    save_and_upload_mlp(
        mlp_model,
        input_dim=train_cls.shape[1],
        output_dim=train_pca.shape[1],
        hidden_dims=[1024, 512],
        dropout=0.1,
        batchnorm=True,
        pca=pca,
        mean=mean,
        std=std,
        feature_names=feature_names,
        metrics={"r2": float(r2), "mean_corr": float(np.mean(comp_corr)),
                 "val_loss": float(best_val), "n_params": int(n_params)},
        local_path=args.save_path,
        repo_path=args.hf_repo_path,
        upload=not args.no_upload,
    )

    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<55s} {'R²':>8s} {'Corr':>8s} {'Params':>8s} {'ValLoss':>8s}")
    print("-" * 89)
    print(f"{'MLP [1024→512] vanilla (10k ep)':<55s} {r2:>8.4f} {np.mean(comp_corr):>8.4f} {n_params:>8d} {best_val:>8.4f}")


if __name__ == "__main__":
    main()
