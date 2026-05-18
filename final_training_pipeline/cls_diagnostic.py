"""
Diagnostic: is the CLS embedding varying? Does mean-pooling recover structured features?

Usage:
    python -m final_training_pipeline.cls_diagnostic \
        --data /workspace/data/documents.pt \
        --encoder-checkpoint /workspace/data/t5_cls/full_model_0511.pt \
        --stats-dir /workspace/data/stats \
        --id-to-domain /workspace/data/id_to_domain.json
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from split_utils import split_documents
from final_training_pipeline.web_stats_model import build_web_stats_predictor
from final_training_pipeline.train_web_stats import (
    find_marker, extract_web_stats_chunk, WEB_STATS_MARKER,
)
from final_training_pipeline.cls_vs_structured import (
    load_id_to_domain, extract_company_id, load_structured_vector,
    NUMERIC_FEATURES, eval_regression,
)
from chunk_utils import pad_and_collate, get_token_info

PRETRAINED_ID = "answerdotai/ModernBERT-base"


def build_matched_dataset(documents, id_to_domain, stats_dir, cls_id, sep_id):
    chunks, structured = [], []
    for doc in documents:
        cid = extract_company_id(doc["source_file"])
        if cid is None:
            continue
        domain = id_to_domain.get(cid)
        if domain is None:
            continue
        pos = find_marker(doc["input_ids"], WEB_STATS_MARKER)
        if pos < 0:
            continue
        vec = load_structured_vector(stats_dir, domain)
        if vec is None:
            continue
        chunk = extract_web_stats_chunk(doc, pos, cls_id, sep_id)
        chunks.append(chunk)
        structured.append(vec)
    return chunks, np.array(structured, dtype=np.float32)


def form_encoding_batches(items, token_budget, pad_id):
    sorted_items = sorted(range(len(items)), key=lambda i: items[i][0]["seq_length"])
    batch_indices = []
    current, current_max = [], 0
    for idx in sorted_items:
        l = items[idx][0]["seq_length"]
        new_max = max(current_max, l)
        if current and new_max * (len(current) + 1) > token_budget:
            batch_indices.append(current)
            current, current_max = [idx], l
        else:
            current.append(idx)
            current_max = new_max
    if current:
        batch_indices.append(current)

    batches = []
    for bi in batch_indices:
        chunks = [items[i][0] for i in bi]
        input_ids, is_number_mask, number_values, attention_mask = pad_and_collate(chunks, pad_id)
        batches.append((input_ids, is_number_mask, number_values, attention_mask, bi))
    return batches


@torch.no_grad()
def encode_both(predictor, chunks, token_budget, device):
    """Return (cls_embs, meanpool_embs) preserving original order."""
    pad_id = get_token_info(PRETRAINED_ID)["pad_id"]
    items = [(c, 0.0) for c in chunks]
    batches = form_encoding_batches(items, token_budget, pad_id)

    n = len(chunks)
    cls_out = torch.zeros(n, 768)
    mean_out = torch.zeros(n, 768)

    for input_ids, is_number_mask, number_values, attention_mask, indices in tqdm(
            batches, desc="  Encoding", unit="batch"):
        input_ids = input_ids.to(device)
        is_number_mask = is_number_mask.to(device)
        number_values = number_values.to(device)
        attention_mask = attention_mask.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            embeds = predictor.encoder_model._build_embeds(
                input_ids, number_values, is_number_mask,
                predictor.encoder_model._get_encoder_tok_embeddings(),
                predictor.encoder_model.encoder.number_embedder,
            )
            out = predictor.encoder_model.encoder.modernbert(
                inputs_embeds=embeds, attention_mask=attention_mask,
            )
        hidden = out.last_hidden_state.float()

        cls_emb = hidden[:, 0, :]

        mask_f = attention_mask.float().unsqueeze(-1)
        mean_emb = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1)

        for batch_i, orig_i in enumerate(indices):
            cls_out[orig_i] = cls_emb[batch_i].cpu()
            mean_out[orig_i] = mean_emb[batch_i].cpu()

    return cls_out.numpy(), mean_out.numpy()


def run_probes(embs, emb_label, train_pca, val_pca, n_train):
    train_emb = embs[:n_train]
    val_emb = embs[n_train:]

    mu = train_emb.mean(axis=0)
    std = train_emb.std(axis=0)
    std[std < 1e-8] = 1.0
    train_norm = (train_emb - mu) / std
    val_norm = (val_emb - mu) / std

    print(f"\nRidge ({emb_label} → PCA structured)...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(train_norm, train_pca)
    pred = ridge.predict(val_norm)
    eval_regression(val_pca, pred, f"Ridge ({emb_label})")

    print(f"\nMLP ({emb_label} → PCA structured)...")
    from final_training_pipeline.cls_vs_structured import build_mlp
    input_dim = train_norm.shape[1]
    output_dim = train_pca.shape[1]

    X_tr = torch.from_numpy(train_norm)
    Y_tr = torch.from_numpy(train_pca)
    X_va = torch.from_numpy(val_norm)
    Y_va = torch.from_numpy(val_pca)

    model = build_mlp(input_dim, [64, 32, 32], output_dim, dropout=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2000)
    loss_fn = nn.MSELoss()

    best_val, best_state, best_ep = float("inf"), None, 0
    for epoch in range(1, 2001):
        model.train()
        loss = loss_fn(model(X_tr), Y_tr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(X_va), Y_va).item()
        if vl < best_val:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_ep = epoch
        if epoch - best_ep > 200:
            break
        if epoch % 500 == 0 or epoch == 1:
            print(f"    Epoch {epoch:>4d}  train={loss.item():.6f}  val={vl:.6f}")
    print(f"    Best val: {best_val:.6f} (epoch {best_ep})")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_mlp = model(X_va).numpy()
    eval_regression(val_pca, pred_mlp, f"MLP [64→32→32] ({emb_label})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--encoder-checkpoint", required=True)
    parser.add_argument("--stats-dir", required=True)
    parser.add_argument("--id-to-domain", required=True)
    parser.add_argument("--token-budget", type=int, default=32768)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    id_to_domain = json.loads(Path(args.id_to_domain).read_text())
    print(f"{len(id_to_domain)} id→domain mappings")

    print("Loading documents...")
    t0 = time.time()
    documents = torch.load(args.data, map_location="cpu", weights_only=False)
    print(f"  {len(documents)} docs ({time.time() - t0:.1f}s)")

    train_docs, val_docs = split_documents(documents, args.val_ratio)
    del documents

    token_info = get_token_info(PRETRAINED_ID)
    cls_id, sep_id = token_info["cls_id"], token_info["sep_id"]
    stats_dir = Path(args.stats_dir)

    print("Matching train...")
    train_chunks, train_struct = build_matched_dataset(train_docs, id_to_domain, stats_dir, cls_id, sep_id)
    print(f"  {len(train_chunks)} matched")
    print("Matching val...")
    val_chunks, val_struct = build_matched_dataset(val_docs, id_to_domain, stats_dir, cls_id, sep_id)
    print(f"  {len(val_chunks)} matched")
    del train_docs, val_docs

    n_train = len(train_chunks)
    all_chunks = train_chunks + val_chunks
    all_struct = np.concatenate([train_struct, val_struct], axis=0)

    # --- Encode ---
    print("\nLoading encoder...")
    predictor = build_web_stats_predictor(args.encoder_checkpoint, device)
    predictor = predictor.to(device)

    print("Encoding (CLS + mean-pool)...")
    t0 = time.time()
    cls_embs, mean_embs = encode_both(predictor, all_chunks, args.token_budget, device)
    print(f"  Done ({time.time() - t0:.1f}s)")

    del predictor
    torch.cuda.empty_cache()

    # --- Check 1: CLS variance ---
    print("\n" + "=" * 60)
    print("CHECK 1: CLS embedding variance")
    print("=" * 60)
    train_cls = cls_embs[:n_train]
    dim_std = train_cls.std(axis=0)
    dim_mean = np.abs(train_cls.mean(axis=0))
    print(f"  Per-dim std:  mean={dim_std.mean():.4f}  median={np.median(dim_std):.4f}  "
          f"min={dim_std.min():.4f}  max={dim_std.max():.4f}")
    print(f"  Per-dim |mean|: mean={dim_mean.mean():.4f}  median={np.median(dim_mean):.4f}")
    cv = dim_std / (dim_mean + 1e-8)
    print(f"  Coeff of variation: mean={cv.mean():.4f}  median={np.median(cv):.4f}")

    # Pairwise cosine similarity of a random subset
    rng = np.random.default_rng(42)
    subset = train_cls[rng.choice(len(train_cls), min(500, len(train_cls)), replace=False)]
    norms = np.linalg.norm(subset, axis=1, keepdims=True)
    subset_normed = subset / (norms + 1e-8)
    cosine_sim = subset_normed @ subset_normed.T
    triu_idx = np.triu_indices(len(subset), k=1)
    cosines = cosine_sim[triu_idx]
    print(f"\n  Pairwise cosine sim (500 random pairs):")
    print(f"    mean={cosines.mean():.4f}  std={cosines.std():.4f}  "
          f"min={cosines.min():.4f}  max={cosines.max():.4f}")

    train_mean = mean_embs[:n_train]
    dim_std_m = train_mean.std(axis=0)
    subset_m = train_mean[rng.choice(len(train_mean), min(500, len(train_mean)), replace=False)]
    norms_m = np.linalg.norm(subset_m, axis=1, keepdims=True)
    subset_m_normed = subset_m / (norms_m + 1e-8)
    cosine_m = subset_m_normed @ subset_m_normed.T
    cosines_m = cosine_m[np.triu_indices(len(subset_m), k=1)]
    print(f"\n  Mean-pool pairwise cosine sim:")
    print(f"    mean={cosines_m.mean():.4f}  std={cosines_m.std():.4f}  "
          f"min={cosines_m.min():.4f}  max={cosines_m.max():.4f}")

    # --- PCA on structured ---
    mu_s = train_struct.mean(axis=0)
    std_s = train_struct.std(axis=0)
    std_s[std_s < 1e-8] = 1.0
    struct_norm = (all_struct - mu_s) / std_s
    pca = PCA(n_components=0.90, svd_solver="full")
    all_pca = pca.fit_transform(struct_norm[:n_train])
    train_pca = all_pca
    val_pca = pca.transform(struct_norm[n_train:])
    print(f"\nPCA: {len(NUMERIC_FEATURES)} → {pca.n_components_} components "
          f"({pca.explained_variance_ratio_.sum():.2%})")

    # --- Check 2: CLS probes ---
    print("\n" + "=" * 60)
    print("CHECK 2: CLS probes")
    print("=" * 60)
    run_probes(cls_embs, "CLS", train_pca, val_pca, n_train)

    # --- Check 3: Mean-pool probes ---
    print("\n" + "=" * 60)
    print("CHECK 3: Mean-pool probes")
    print("=" * 60)
    run_probes(mean_embs, "mean-pool", train_pca, val_pca, n_train)


if __name__ == "__main__":
    main()
