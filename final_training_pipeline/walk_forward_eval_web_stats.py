"""
Walk-forward validation for the web-stats predictor: predict 2021->2025
growth rates using a head trained on 2018 filings to predict 2018->2021 growth.

Pipeline:
  1. Load the T5 encoder and the trained web-stats head checkpoint.
  2. Extract "## Website Statistics" tokens from both the 2018 and 2021
     document sets, encode them through the frozen T5 encoder (CLS embedding).
  3. For companies present in BOTH periods with valid growth rates, fit a
     linear regression  2021_emb @ W + b ~ 2018_emb  on the overlap set.
  4. Feed adapted 2021 embeddings through the trained head to predict
     2021->2025 growth.
  5. Report MSE / MAE / R^2 versus actual 2021->2025 growth and baselines.

Usage:
    python -m final_training_pipeline.walk_forward_eval_web_stats \
        --encoder-checkpoint checkpoints/t5_cls/checkpoint_epoch5/full_model.pt \
        --head-checkpoint checkpoints/web_stats_predictor/checkpoint_best/web_stats_model.pt \
        --data-2018 mlm_data/documents.pt \
        --data-2021 mlm_data/documents_base2021.pt
"""
import argparse
import math
import re
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from split_utils import split_documents
from final_training_pipeline.web_stats_model import load_encoder, WebStatsPredictor, build_head
from final_training_pipeline.train_web_stats import (
    WEB_STATS_MARKER, find_marker, extract_web_stats_chunk,
    form_encoding_batches, PRETRAINED_ID,
)
from chunk_utils import get_token_info


# ── helpers ──────────────────────────────────────────────────────────────────

def extract_company_id(filename: str) -> str | None:
    if filename.endswith(".txt"):
        return None
    m = re.search(r"_(\d{6,8})_\d{8}", filename)
    if m:
        return m.group(1)
    m = re.match(r"^(\d+)_", filename)
    return m.group(1) if m else None


# ── extract web-stats chunks keyed by company_id ────────────────────────────

def extract_company_chunks(documents, cls_id, sep_id, split=True, val_ratio=0.1):
    """Extract web-stats chunks for each company with valid growth_rate.

    If split=True, reproduces the train/val split and returns separate maps
    (needed for 2018 data to match training). If split=False, uses the full
    list without splitting (for 2021 data).

    Returns: dict  company_id -> (chunk_dict, growth_rate)
    """
    if split:
        train_docs, val_docs = split_documents(documents, val_ratio)
        all_docs = list(train_docs) + list(val_docs)
    else:
        all_docs = documents

    cmap = {}
    n_no_stats = 0
    n_nan = 0
    n_no_cid = 0
    for doc in all_docs:
        cid = extract_company_id(doc["source_file"])
        if cid is None:
            n_no_cid += 1
            continue
        rate = doc.get("growth_rate", float("nan"))
        if math.isnan(rate):
            n_nan += 1
            continue
        pos = find_marker(doc["input_ids"], WEB_STATS_MARKER)
        if pos < 0:
            n_no_stats += 1
            continue
        chunk = extract_web_stats_chunk(doc, pos, cls_id, sep_id)
        cmap[cid] = (chunk, rate)

    print(f"  {len(cmap)} companies with web stats + growth rate "
          f"(skipped: {n_no_stats} no stats, {n_nan} no rate, {n_no_cid} no company id)")
    return cmap


# ── batch-encode chunks via frozen T5 encoder ───────────────────────────────

@torch.no_grad()
def encode_company_chunks(encoder_model, cmap, token_budget, device):
    """Encode all chunks, return {company_id -> CLS embedding (D,)} on CPU."""
    cids = sorted(cmap.keys())
    items = [(cmap[cid][0], 0.0) for cid in cids]  # rate unused, just for batching

    batches = form_encoding_batches(items, token_budget)

    all_embs = []
    for input_ids, is_number_mask, number_values, attention_mask, _ in tqdm(
            batches, desc="  Encoding", unit="batch"):
        input_ids = input_ids.to(device)
        is_number_mask = is_number_mask.to(device)
        number_values = number_values.to(device)
        attention_mask = attention_mask.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            embeds = encoder_model._build_embeds(
                input_ids, number_values, is_number_mask,
                encoder_model._get_encoder_tok_embeddings(),
                encoder_model.encoder.number_embedder,
            )
            out = encoder_model.encoder.modernbert(
                inputs_embeds=embeds, attention_mask=attention_mask,
            )
        all_embs.append(out.last_hidden_state[:, 0, :].float().cpu())

    flat_embs = torch.cat(all_embs, dim=0)

    # form_encoding_batches sorts by seq_length — recover original company order
    sorted_indices = sorted(range(len(items)), key=lambda i: items[i][0]["seq_length"])
    result = {}
    for flat_idx, orig_idx in enumerate(sorted_indices):
        result[cids[orig_idx]] = flat_embs[flat_idx]

    return result


# ── domain adaptation ────────────────────────────────────────────────────────

def fit_linear_transform(X_source, X_target, reg_lambda=1e3):
    N, D = X_source.shape
    R = X_target - X_source
    X_aug = np.hstack([X_source, np.ones((N, 1))])
    penalty = np.zeros(D + 1)
    penalty[:D] = reg_lambda
    A = X_aug.T @ X_aug + np.diag(penalty)
    B = X_aug.T @ R
    delta_Wb = np.linalg.solve(A, B)
    W = np.eye(D) + delta_Wb[:D]
    b = delta_Wb[D]

    sv = np.linalg.svd(W, compute_uv=False)
    delta_norm = np.linalg.norm(delta_Wb[:D], 'fro')
    print(f"  Linear transform fit: {N} samples, λ={reg_lambda:.0e}")
    print(f"  ||W - I||_F = {delta_norm:.4f}, "
          f"top-5 singular values of W: {sv[:5].round(4)}")
    return W, b


# ── main ─────────────────────────────────────────────────────────────────────

def walk_forward_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("medium")
    print(f"Device: {device}\n")

    token_info = get_token_info(PRETRAINED_ID)
    cls_id = token_info["cls_id"]
    sep_id = token_info["sep_id"]

    # ── 1. Load documents + extract web stats chunks ─────────────────────
    print("Loading 2018 documents...")
    docs_2018 = torch.load(args.data_2018, map_location="cpu", weights_only=False)
    print(f"  {len(docs_2018)} documents")
    print("Extracting 2018 web-stats chunks...")
    cmap_2018 = extract_company_chunks(docs_2018, cls_id, sep_id,
                                        split=True, val_ratio=args.val_ratio)
    del docs_2018

    print("\nLoading 2021 documents...")
    docs_2021 = torch.load(args.data_2021, map_location="cpu", weights_only=False)
    print(f"  {len(docs_2021)} documents")
    print("Extracting 2021 web-stats chunks...")
    cmap_2021 = extract_company_chunks(docs_2021, cls_id, sep_id, split=False)
    del docs_2021

    # ── 2. Find overlapping companies ────────────────────────────────────
    overlap_cids = sorted(set(cmap_2018.keys()) & set(cmap_2021.keys()))
    print(f"\n2018 companies with web stats: {len(cmap_2018)}")
    print(f"2021 companies with web stats: {len(cmap_2021)}")
    print(f"Overlapping companies: {len(overlap_cids)}")
    if len(overlap_cids) == 0:
        print("ERROR: No overlapping companies found.")
        return

    # ── 3. Extract growth rates before encoding (cmap has them) ─────────
    rate_2018_map = {cid: rate for cid, (_, rate) in cmap_2018.items()}
    rate_2021_map = {cid: rate for cid, (_, rate) in cmap_2021.items()}

    # ── 4. Load T5 encoder ───────────────────────────────────────────────
    print(f"\nLoading T5 encoder from {args.encoder_checkpoint}...")
    encoder_model, config = load_encoder(args.encoder_checkpoint, device)

    # ── 5. Encode all web-stats chunks ───────────────────────────────────
    print("\nEncoding 2018 web-stats chunks...")
    emb_2018 = encode_company_chunks(encoder_model, cmap_2018,
                                      args.token_budget, device)
    del cmap_2018

    print("Encoding 2021 web-stats chunks...")
    emb_2021 = encode_company_chunks(encoder_model, cmap_2021,
                                      args.token_budget, device)
    del cmap_2021, encoder_model
    torch.cuda.empty_cache()

    # ── 6. Load trained head ─────────────────────────────────────────────
    print(f"\nLoading head from {args.head_checkpoint}...")
    ckpt = torch.load(args.head_checkpoint, map_location="cpu", weights_only=False)
    head = build_head(config.hidden_size)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval().to(device)
    print("  Head loaded.")

    # ── 7. Gather aligned embeddings ─────────────────────────────────────
    X_2018_list, X_2021_list = [], []
    rates_2018_list, rates_2021_list = [], []
    used_cids = []

    for cid in overlap_cids:
        if cid not in emb_2018 or cid not in emb_2021:
            continue
        X_2018_list.append(emb_2018[cid].numpy())
        X_2021_list.append(emb_2021[cid].numpy())
        rates_2018_list.append(rate_2018_map[cid])
        rates_2021_list.append(rate_2021_map[cid])
        used_cids.append(cid)

    n_matched = len(used_cids)
    print(f"Companies with embeddings in BOTH periods: {n_matched}")
    if n_matched == 0:
        print("ERROR: No matched embeddings.")
        return

    X_2018 = np.stack(X_2018_list)
    X_2021 = np.stack(X_2021_list)
    rates_2018 = np.array(rates_2018_list)
    rates_2021 = np.array(rates_2021_list)
    D = X_2018.shape[1]

    del emb_2018, emb_2021

    # ── 8. Fit linear domain adaptation ──────────────────────────────────
    print(f"\nFitting linear transform (2021 emb -> 2018 emb) on {n_matched} "
          f"companies, D={D}...")
    W, b = fit_linear_transform(X_2021, X_2018, reg_lambda=args.adapt_lambda)
    X_2021_adapted = X_2021 @ W + b

    recon_mse = ((X_2021_adapted - X_2018) ** 2).mean()
    print(f"  Reconstruction MSE (on fitting set): {recon_mse:.6f}")

    # ── 9. Predict 2021->2025 growth ─────────────────────────────────────
    print("\nPredicting 2021->2025 growth via adapted embeddings + head...")
    adapted_tensor = torch.from_numpy(X_2021_adapted).float().to(device)
    raw_tensor = torch.from_numpy(X_2021).float().to(device)

    with torch.no_grad():
        preds_adapted = head(adapted_tensor).squeeze(-1).cpu().numpy()
        preds_raw = head(raw_tensor).squeeze(-1).cpu().numpy()

    # ── 10. Evaluate ─────────────────────────────────────────────────────
    actual = rates_2021

    def metrics(name, predictions):
        mse = ((predictions - actual) ** 2).mean()
        mae = np.abs(predictions - actual).mean()
        ss_res = ((predictions - actual) ** 2).sum()
        ss_tot = ((actual - actual.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        print(f"  {name:40s}  MSE={mse:.6f}  MAE={mae:.6f}  R2={r2:.4f}")
        return mse, mae, r2

    print(f"\n{'='*80}")
    print(f"Walk-forward evaluation (web stats): {n_matched} companies")
    print(f"{'='*80}")

    print(f"\nActual 2021->2025 growth stats:")
    print(f"  mean={actual.mean():.4f}  median={np.median(actual):.4f}  "
          f"std={actual.std():.4f}  min={actual.min():.4f}  max={actual.max():.4f}")
    print(f"\nActual 2018->2021 growth stats:")
    print(f"  mean={rates_2018.mean():.4f}  median={np.median(rates_2018):.4f}  "
          f"std={rates_2018.std():.4f}  min={rates_2018.min():.4f}  max={rates_2018.max():.4f}")

    print(f"\n--- Model predictions ---")
    metrics("Adapted head (2021 -> linear -> head)", preds_adapted)
    metrics("Raw head (2021 -> head, no adaptation)", preds_raw)

    print(f"\n--- Baselines ---")
    pred_median = np.full_like(actual, np.median(actual))
    metrics("Median baseline (oracle)", pred_median)
    metrics("Naive persistence (2021 = 2018 growth)", rates_2018)

    x_mr = rates_2018
    y_mr = actual
    X_mr_aug = np.stack([x_mr, np.ones_like(x_mr)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(X_mr_aug, y_mr, rcond=None)
    a_mr, c_mr = coeffs
    pred_mr = a_mr * rates_2018 + c_mr
    print(f"  (mean-reversion fit: y = {a_mr:.4f} * x + {c_mr:.4f})")
    metrics("Mean reversion (affine fit, oracle)", pred_mr)

    # ── 11. Per-decile breakdown ────────────────────────────────────────
    print(f"\n--- Per-decile breakdown (adapted head) ---")
    order = np.argsort(actual)
    n_dec = max(1, n_matched // 10)
    print(f"  {'Decile':>8s}  {'N':>5s}  {'Actual':>8s}  {'Pred':>8s}  "
          f"{'MAE':>8s}  {'MSE':>10s}")
    for d in range(10):
        lo = d * n_dec
        hi = min((d + 1) * n_dec, n_matched)
        if lo >= hi:
            continue
        idx = order[lo:hi]
        a_d = actual[idx]
        p_d = preds_adapted[idx]
        mse_d = ((p_d - a_d) ** 2).mean()
        mae_d = np.abs(p_d - a_d).mean()
        print(f"  {d+1:>8d}  {hi-lo:>5d}  {a_d.mean():>8.4f}  {p_d.mean():>8.4f}  "
              f"{mae_d:>8.4f}  {mse_d:>10.6f}")

    print(f"\nCorrelation (adapted predictions vs actual): "
          f"{np.corrcoef(preds_adapted, actual)[0, 1]:.4f}")
    print(f"Correlation (raw predictions vs actual):     "
          f"{np.corrcoef(preds_raw, actual)[0, 1]:.4f}")
    print(f"Correlation (2018 growth vs 2021 growth):    "
          f"{np.corrcoef(rates_2018, actual)[0, 1]:.4f}")

    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(
        description="Walk-forward validation for web-stats predictor")

    parser.add_argument("--encoder-checkpoint", required=True,
                        help="Path to T5-style checkpoint (full_model.pt)")
    parser.add_argument("--head-checkpoint", required=True,
                        help="Path to web_stats_model.pt (trained head)")
    parser.add_argument("--data-2018", required=True,
                        help="Path to documents.pt (2018 filings)")
    parser.add_argument("--data-2021", required=True,
                        help="Path to documents_base2021.pt (2021 filings)")
    parser.add_argument("--token-budget", type=int, default=8192,
                        help="Max padded tokens per encoder batch")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--adapt-lambda", type=float, default=1e3,
                        help="Ridge penalty toward identity for domain adaptation")

    args = parser.parse_args()
    walk_forward_eval(args)


if __name__ == "__main__":
    main()
