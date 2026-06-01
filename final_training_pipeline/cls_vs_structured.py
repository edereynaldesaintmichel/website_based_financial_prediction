"""
Probe how well a FinancialBERT (T5-style) encoder's CLS embedding captures the
contents of an SEC financial statement.

Each row of `flat_data.pt` (≈335k company-years) is rendered as an HTML table of
(field name, value) pairs — field names humanised from CamelCase ("costOfRevenue"
→ "Cost of Revenue"), values wrapped in <number> tags so the tokenizer encodes
them as log-magnitude number tokens. The table is encoded through the frozen
encoder; we then fit:
  1. Ridge regression   CLS → PCA(structured financials)
  2. 1-layer MLP         CLS → PCA(structured financials)

Reports per-component and aggregate R² / Pearson correlation.

Usage:
    source env/bin/activate
    python -m final_training_pipeline.cls_vs_structured \
        --data "/Users/eloireynal/Documents/My projects/SEC prediction/flat_data.pt" \
        --encoder-checkpoint checkpoints/t5_cls/checkpoint_epoch5/full_model.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from financial_bert import FinancialBertTokenizer
from final_training_pipeline.web_stats_model import build_web_stats_predictor
from final_training_pipeline.sec_table_data import (
    load_flat_data, build_target_matrix, humanize, render_table_financialbert,
)
from chunk_utils import pad_and_collate, get_token_info

PRETRAINED_ID = "answerdotai/ModernBERT-base"


# ── Build chunks from SEC rows ───────────────────────────────────────────────

def build_chunks(data, indices, fields, labels, idx_to_currency, tokenizer,
                 max_length, render):
    """Render each selected row as an HTML table and tokenize it into a chunk."""
    chunks = []
    for i in tqdm(indices, desc="  Tokenizing", unit="row"):
        html = render(data[i], fields, labels, idx_to_currency)
        enc = tokenizer(html, padding=False, truncation=True,
                        max_length=max_length, return_tensors=None)
        ids = enc["input_ids"][0]
        chunks.append({
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "is_number_mask": torch.tensor(enc["is_number_mask"][0], dtype=torch.bool),
            "number_values": torch.tensor(enc["number_values"][0], dtype=torch.float32),
            "seq_length": len(ids),
        })
    return chunks


def split_indices(n, val_ratio, max_samples=None, seed=42):
    """Deterministic random train/val split over row indices."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    if max_samples is not None and max_samples < n:
        perm = perm[:max_samples]
    n_val = int(len(perm) * val_ratio)
    return perm[n_val:], perm[:n_val]


# ── Batching & encoding (order-preserving) ──────────────────────────────────

def _form_batches(chunks, token_budget, pad_id):
    """Pack chunks into batches sorted by length, tracking original indices."""
    sorted_indices = sorted(range(len(chunks)), key=lambda i: chunks[i]["seq_length"])
    batch_groups = []
    current, current_max = [], 0
    for idx in sorted_indices:
        l = chunks[idx]["seq_length"]
        new_max = max(current_max, l)
        if current and new_max * (len(current) + 1) > token_budget:
            batch_groups.append(current)
            current, current_max = [idx], l
        else:
            current.append(idx)
            current_max = new_max
    if current:
        batch_groups.append(current)

    batches = []
    for bi in batch_groups:
        batch_chunks = [chunks[i] for i in bi]
        input_ids, is_number_mask, number_values, attention_mask = pad_and_collate(batch_chunks, pad_id)
        batches.append((input_ids, is_number_mask, number_values, attention_mask, bi))
    return batches


@torch.no_grad()
def encode_chunks(predictor, chunks, token_budget, device):
    """Encode chunks into CLS embeddings, preserving original order."""
    pad_id = get_token_info(PRETRAINED_ID)["pad_id"]
    batches = _form_batches(chunks, token_budget, pad_id)

    out = torch.zeros(len(chunks), 768)
    for input_ids, is_number_mask, number_values, attention_mask, indices in tqdm(
            batches, desc="  Encoding", unit="batch"):
        input_ids = input_ids.to(device)
        is_number_mask = is_number_mask.to(device)
        number_values = number_values.to(device)
        attention_mask = attention_mask.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cls_emb = predictor.encode(input_ids, is_number_mask, number_values, attention_mask)
        for batch_i, orig_i in enumerate(indices):
            out[orig_i] = cls_emb[batch_i].cpu()
    return out.numpy()


# ── Evaluation ───────────────────────────────────────────────────────────────

def eval_regression(Y_true, Y_pred, label):
    n_components = Y_true.shape[1]

    per_comp_r2 = []
    per_comp_corr = []
    for j in range(n_components):
        ss_res = ((Y_true[:, j] - Y_pred[:, j]) ** 2).sum()
        ss_tot = ((Y_true[:, j] - Y_true[:, j].mean()) ** 2).sum()
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        corr = np.corrcoef(Y_true[:, j], Y_pred[:, j])[0, 1] if len(Y_true) > 1 else float("nan")
        per_comp_r2.append(r2)
        per_comp_corr.append(corr)

    ss_res_all = ((Y_true - Y_pred) ** 2).sum()
    ss_tot_all = ((Y_true - Y_true.mean(axis=0)) ** 2).sum()
    r2_all = 1.0 - ss_res_all / ss_tot_all

    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"{'='*60}")
    print(f"  Overall R²:          {r2_all:.4f}")
    print(f"  Mean per-comp R²:    {np.mean(per_comp_r2):.4f}")
    print(f"  Mean per-comp corr:  {np.mean(per_comp_corr):.4f}")
    print(f"  Per-component R²:    min={min(per_comp_r2):.4f}  "
          f"median={np.median(per_comp_r2):.4f}  max={max(per_comp_r2):.4f}")
    print(f"  Per-component corr:  min={min(per_comp_corr):.4f}  "
          f"median={np.median(per_comp_corr):.4f}  max={max(per_comp_corr):.4f}")

    return r2_all, per_comp_r2, per_comp_corr


# ── MLP training ─────────────────────────────────────────────────────────────

def build_mlp(input_dim, hidden_dims, output_dim, dropout=0.0, batchnorm=True):
    layers = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if batchnorm:
            layers.append(nn.BatchNorm1d(h))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


def train_mlp(X_train, Y_train, X_val, Y_val, hidden_dims, dropout=0.1,
              epochs=4000, lr=1e-3, weight_decay=1e-2, patience=300,
              device=None, batchnorm=True):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_train.shape[1]
    output_dim = Y_train.shape[1]

    X_tr = torch.from_numpy(X_train).to(device)
    Y_tr = torch.from_numpy(Y_train).to(device)
    X_va = torch.from_numpy(X_val).to(device)
    Y_va = torch.from_numpy(Y_val).to(device)

    model = build_mlp(input_dim, hidden_dims, output_dim, dropout=dropout, batchnorm=batchnorm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        pred = model(X_tr)
        loss = loss_fn(pred, Y_tr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_va), Y_va).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        if epoch - best_epoch > patience:
            print(f"    Early stop at epoch {epoch} (best={best_epoch})")
            break

        if epoch % 200 == 0 or epoch == 1:
            print(f"    Epoch {epoch:>4d}  train={loss.item():.6f}  val={val_loss:.6f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    print(f"    Best val loss: {best_val_loss:.6f} (epoch {best_epoch})")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_val = model(X_va).cpu().numpy()
    return pred_val, model, best_val_loss


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Path to flat_data.pt")
    parser.add_argument("--encoder-checkpoint", required=True,
                        help="Path to T5-style checkpoint (full_model.pt)")
    parser.add_argument("--token-budget", type=int, default=32768)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--pca-variance", type=float, default=0.90,
                        help="Cumulative variance explained for PCA (default: 0.90)")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Cap number of rows used (default: all ≈335k)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Load SEC data ---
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

    # --- Build encoder ---
    print("\nBuilding encoder...")
    tokenizer = FinancialBertTokenizer(PRETRAINED_ID)
    predictor = build_web_stats_predictor(args.encoder_checkpoint, device).to(device)

    # --- Render + tokenize + encode ---
    print("\nRendering & tokenizing train tables...")
    train_chunks = build_chunks(data, train_idx, fields, labels, idx_to_currency,
                                tokenizer, args.max_length, render_table_financialbert)
    print("Rendering & tokenizing val tables...")
    val_chunks = build_chunks(data, val_idx, fields, labels, idx_to_currency,
                              tokenizer, args.max_length, render_table_financialbert)

    print("\nEncoding train set...")
    t0 = time.time()
    train_cls = encode_chunks(predictor, train_chunks, args.token_budget, device)
    print(f"  {train_cls.shape} ({time.time() - t0:.1f}s)")

    print("Encoding val set...")
    t0 = time.time()
    val_cls = encode_chunks(predictor, val_chunks, args.token_budget, device)
    print(f"  {val_cls.shape} ({time.time() - t0:.1f}s)")

    del predictor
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

    # --- Normalize CLS embeddings ---
    cls_mean = train_cls.mean(axis=0)
    cls_std = train_cls.std(axis=0)
    cls_std[cls_std < 1e-8] = 1.0
    train_cls_norm = (train_cls - cls_mean) / cls_std
    val_cls_norm = (val_cls - cls_mean) / cls_std

    # --- 1. Ridge baseline ---
    print("\nFitting Ridge regression...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(train_cls_norm, train_pca)
    pred_linear = ridge.predict(val_cls_norm)
    eval_regression(val_pca, pred_linear, "Ridge (CLS → PCA)")

    # --- 2. Shuffled baseline ---
    print("\nBaseline: shuffled CLS embeddings...")
    rng = np.random.default_rng(42)
    shuffled_cls = train_cls_norm[rng.permutation(len(train_cls_norm))]
    ridge_baseline = Ridge(alpha=1.0)
    ridge_baseline.fit(shuffled_cls, train_pca)
    pred_baseline = ridge_baseline.predict(val_cls_norm)
    eval_regression(val_pca, pred_baseline, "Baseline (shuffled CLS, Ridge)")

    # --- 3. Smaller MLP: 10k epochs, no early stopping ---
    print(f"\n{'='*60}")
    print("[512→256] drop=0.1 lr=5e-4 — 10k epochs, no early stop")
    print(f"{'='*60}")

    pred, model, best_val = train_mlp(
        train_cls_norm, train_pca, val_cls_norm, val_pca,
        hidden_dims=[512, 256],
        dropout=0.1,
        lr=5e-4,
        weight_decay=1e-2,
        epochs=10000,
        patience=10000,
    )
    n_params = sum(p.numel() for p in model.parameters())
    r2, comp_r2, comp_corr = eval_regression(val_pca, pred, "MLP [512→256] drop=0.1 lr=5e-4 (10k epochs)")

    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<55s} {'R²':>8s} {'Corr':>8s} {'Params':>8s} {'ValLoss':>8s}")
    print("-" * 89)
    print(f"{'MLP [512→256] drop=0.1 lr=5e-4 (10k ep)':<55s} {r2:>8.4f} {np.mean(comp_corr):>8.4f} {n_params:>8d} {best_val:>8.4f}")


if __name__ == "__main__":
    main()
