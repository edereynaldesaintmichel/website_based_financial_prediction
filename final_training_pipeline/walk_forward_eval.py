"""
Walk-forward validation: predict 2021->2025 growth rates using a model
trained on 2018 filings to predict 2018->2021 growth.

Pipeline:
  1. Load the best GrowthPredictor checkpoint (trained on 2018 data).
  2. For companies present in BOTH the 2018 and 2021 datasets with valid
     growth rates, compute aggregated doc embeddings (aggregator + mean-pool)
     from pre-computed CLS caches.
  3. Fit a linear regression  2021_emb @ W + b ~ 2018_emb  on those
     overlapping companies, so transformed 2021 embeddings "look like" 2018
     embeddings to the trained head.
  4. Feed the adapted 2021 embeddings through the regression head to predict
     2021->2025 growth.
  5. Report MSE / MAE versus actual 2021->2025 growth and three baselines:
       - Median: predict the median 2021->2025 growth for every company.
       - Naive persistence: predict that 2021->2025 growth = 2018->2021 growth.
       - Mean reversion: affine fit of actual 2021->2025 on 2018->2021 growth
         (fit on the full dataset of overlapping companies).

Prerequisites:
  - 2018 CLS cache: produced by cls_aggregator_training_pipeline on
    documents.pt (already exists as cls_cache_{train,val}_epoch{N}.pt).
  - 2021 CLS cache: same format, produced by running the same encoder on
    documents_base2021.pt. Must be generated separately (same pipeline).

Usage:
    python -m final_training_pipeline.walk_forward_eval \
        --checkpoint checkpoints/growth_predictor/checkpoint_best/full_model.pt \
        --data-2018 mlm_data/documents.pt \
        --data-2021 mlm_data/documents_base2021.pt \
        --cls-cache-2018-train cls_cache_train_epoch0.pt \
        --cls-cache-2018-val cls_cache_val_epoch0.pt \
        --cls-cache-2021 cls_cache_2021.pt \
        --cls-budget 256
"""
import argparse
import math
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cls_aggregator_jepa.aggregator import CLSAggregator as JEPAAggregator
from cls_aggregator_training_pipeline.aggregator import CLSAggregator as CLSTokenAggregator
from final_training_pipeline.model import GrowthPredictor, GrowthPredictorCLS
from final_training_pipeline.train_jepa import form_doc_batches
from split_utils import split_documents


# ── helpers ───────────────────────────────────────────────────────────────────

def extract_company_id(filename: str) -> str | None:
    """Extract company ID from source_file.

    SEC:  '1000045_2018-06-27.md' -> '1000045'
    UK:   'Prod224_0050_00331602_20170630.md' -> '00331602'
    Wiki: '*.txt' -> None
    """
    if filename.endswith(".txt"):
        return None
    m = re.search(r"_(\d{6,8})_\d{8}", filename)
    if m:
        return m.group(1)
    m = re.match(r"^(\d+)_", filename)
    return m.group(1) if m else None


def load_predictor(checkpoint_path: str, device: torch.device,
                   aggregator_type: str = "jepa"):
    """Load a full GrowthPredictor from a training checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args", {})

    agg_kwargs = dict(
        hidden_size=saved_args.get("hidden_size", 768),
        num_heads=saved_args.get("num_heads", 16),
        num_layers=saved_args.get("num_layers", 12),
        ffn_mult=saved_args.get("ffn_mult", 4),
        dropout=saved_args.get("aggregator_dropout", 0.3),
    )

    if aggregator_type == "cls":
        aggregator = CLSTokenAggregator(**agg_kwargs)
        predictor = GrowthPredictorCLS(
            aggregator=aggregator,
            hidden_size=agg_kwargs["hidden_size"],
        )
    else:
        aggregator = JEPAAggregator(**agg_kwargs)
        predictor = GrowthPredictor(
            aggregator=aggregator,
            hidden_size=agg_kwargs["hidden_size"],
        )

    state_dict = {k.removeprefix("_orig_mod."): v
                  for k, v in ckpt["model_state_dict"].items()}
    predictor.load_state_dict(state_dict)
    predictor.eval().to(device)
    print(f"Loaded predictor ({aggregator_type}) from {checkpoint_path}")
    print(f"  hidden_size={agg_kwargs['hidden_size']}, "
          f"num_layers={agg_kwargs['num_layers']}, "
          f"num_heads={agg_kwargs['num_heads']}")
    return predictor


# ── embedding computation ─────────────────────────────────────────────────────

@torch.no_grad()
def compute_doc_embeddings(predictor, cls_cache: dict, cls_budget: int,
                           device: torch.device):
    """Run aggregator + mean-pool on a CLS cache.

    Args:
        cls_cache: {idx -> Tensor(n_chunks, D)}

    Returns:
        embeddings: dict {idx -> Tensor(D,)} on CPU
    """
    # Build ordered lists for batching
    keys = sorted(cls_cache.keys())
    doc_cls = [cls_cache[k] for k in keys]
    # dummy rates (not used for loss, just needed by form_doc_batches)
    doc_rates = [0.0] * len(keys)

    batches = form_doc_batches(doc_cls, doc_rates, cls_budget, shuffle=False)

    embeddings = {}
    global_idx = 0
    for cls_tokens, attention_mask, _ in batches:
        cls_tokens = cls_tokens.to(device)
        attention_mask = attention_mask.to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            out = predictor(cls_tokens, attention_mask=attention_mask)
        doc_emb = out["doc_embedding"].float().cpu()
        for i in range(doc_emb.shape[0]):
            embeddings[keys[global_idx]] = doc_emb[i]
            global_idx += 1

    return embeddings


# ── document index maps ───────────────────────────────────────────────────────

def build_company_maps(documents, val_ratio: float = 0.1):
    """Build maps from company_id to document info for a documents.pt file.

    The CLS cache is keyed by doc_idx within the train or val split.  We need
    to know which doc_idx corresponds to which company_id and growth_rate.

    Returns:
        train_map: {company_id -> (doc_idx_in_train_split, growth_rate)}
        val_map:   {company_id -> (doc_idx_in_val_split, growth_rate)}

    If a company appears multiple times in a split, the last occurrence wins
    (shouldn't happen in practice).
    """
    train_docs, val_docs = split_documents(documents, val_ratio)

    train_map = {}
    for idx, doc in enumerate(train_docs):
        cid = extract_company_id(doc["source_file"])
        rate = doc.get("growth_rate", float("nan"))
        if cid is not None and not math.isnan(rate):
            train_map[cid] = (idx, rate)

    val_map = {}
    for idx, doc in enumerate(val_docs):
        cid = extract_company_id(doc["source_file"])
        rate = doc.get("growth_rate", float("nan"))
        if cid is not None and not math.isnan(rate):
            val_map[cid] = (idx, rate)

    return train_map, val_map


def build_company_map_unsplit(documents):
    """Build {company_id -> (global_idx, growth_rate)} without splitting.

    Used for the 2021 dataset where we don't split into train/val, and the CLS
    cache is expected to be keyed by the global document index.
    """
    cmap = {}
    for idx, doc in enumerate(documents):
        cid = extract_company_id(doc["source_file"])
        rate = doc.get("growth_rate", float("nan"))
        if cid is not None and not math.isnan(rate):
            cmap[cid] = (idx, rate)
    return cmap


# ── domain adaptation via linear regression ───────────────────────────────────

def fit_linear_transform(X_source: np.ndarray, X_target: np.ndarray,
                         reg_lambda: float = 1e3):
    """Fit  X_source @ W + b ~ X_target  with ridge penalty toward identity.

    Solves:  min ||X W + b - Y||² + λ ||W - I||²_F
    by substituting ΔW = W - I and solving the standard ridge problem
    on the residual R = Y - X (what identity leaves unexplained).

    Returns (W, b) where W is (D, D) and b is (D,).
    """
    N, D = X_source.shape
    R = X_target - X_source  # residual under identity mapping

    X_aug = np.hstack([X_source, np.ones((N, 1))])  # (N, D+1)
    # Penalise ΔW but not bias
    penalty = np.zeros(D + 1)
    penalty[:D] = reg_lambda
    A = X_aug.T @ X_aug + np.diag(penalty)           # (D+1, D+1)
    B = X_aug.T @ R                                   # (D+1, D)
    delta_Wb = np.linalg.solve(A, B)                  # (D+1, D)

    W = np.eye(D) + delta_Wb[:D]
    b = delta_Wb[D]

    sv = np.linalg.svd(W, compute_uv=False)
    delta_norm = np.linalg.norm(delta_Wb[:D], 'fro')
    print(f"  Linear transform fit: {N} samples, λ={reg_lambda:.0e}")
    print(f"  ||W - I||_F = {delta_norm:.4f}, "
          f"top-5 singular values of W: {sv[:5].round(4)}")
    return W, b


def apply_linear_transform(X: np.ndarray, W: np.ndarray, b: np.ndarray):
    return X @ W + b


# ── main ──────────────────────────────────────────────────────────────────────

def walk_forward_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("medium")
    print(f"Device: {device}\n")

    # ── 1. Load documents ─────────────────────────────────────────────────
    print("Loading 2018 documents...")
    docs_2018 = torch.load(args.data_2018, map_location="cpu", weights_only=False)
    print(f"  {len(docs_2018)} documents")

    print("Loading 2021 documents...")
    docs_2021 = torch.load(args.data_2021, map_location="cpu", weights_only=False)
    print(f"  {len(docs_2021)} documents")

    # ── 2. Build company_id -> (doc_idx, growth_rate) maps ────────────────
    # 2018: the CLS cache was built per-split, so we need to know the split
    train_map_2018, val_map_2018 = build_company_maps(docs_2018, args.val_ratio)
    # Merge train + val for the 2018 side (we want all companies that overlap)
    all_map_2018 = {}
    all_map_2018_split = {}  # cid -> ("train"|"val", doc_idx, rate)
    for cid, (idx, rate) in train_map_2018.items():
        all_map_2018[cid] = (idx, rate)
        all_map_2018_split[cid] = ("train", idx, rate)
    for cid, (idx, rate) in val_map_2018.items():
        all_map_2018[cid] = (idx, rate)
        all_map_2018_split[cid] = ("val", idx, rate)

    map_2021 = build_company_map_unsplit(docs_2021)

    print(f"\n2018 companies with valid growth rates: {len(all_map_2018)}")
    print(f"2021 companies with valid growth rates: {len(map_2021)}")

    # Free memory -- we only need the maps now
    del docs_2018, docs_2021

    # ── 3. Find overlapping companies ─────────────────────────────────────
    overlap_cids = sorted(set(all_map_2018.keys()) & set(map_2021.keys()))
    print(f"Overlapping companies (both 2018 and 2021): {len(overlap_cids)}")
    if len(overlap_cids) == 0:
        print("ERROR: No overlapping companies found. Cannot proceed.")
        return

    # ── 4. Load predictor ─────────────────────────────────────────────────
    print(f"\nLoading predictor from {args.checkpoint}...")
    predictor = load_predictor(args.checkpoint, device,
                               aggregator_type=args.aggregator_type)

    # ── 5. Load CLS caches ────────────────────────────────────────────────
    print(f"\nLoading 2018 CLS cache(s)...")
    # The 2018 cache is split into train/val files. Load whichever the user
    # supplied. If a single file is given, we try to use it for all companies;
    # if the user provides both, we use both.
    cls_cache_2018_train = None
    cls_cache_2018_val = None

    if args.cls_cache_2018_train:
        cls_cache_2018_train = torch.load(
            args.cls_cache_2018_train, map_location="cpu", weights_only=False)
        print(f"  Train cache: {len(cls_cache_2018_train)} entries")
    if args.cls_cache_2018_val:
        cls_cache_2018_val = torch.load(
            args.cls_cache_2018_val, map_location="cpu", weights_only=False)
        print(f"  Val cache: {len(cls_cache_2018_val)} entries")

    if cls_cache_2018_train is None and cls_cache_2018_val is None:
        print("ERROR: At least one of --cls-cache-2018-train / --cls-cache-2018-val "
              "must be provided.")
        return

    print(f"Loading 2021 CLS cache from {args.cls_cache_2021}...")
    cls_cache_2021 = torch.load(
        args.cls_cache_2021, map_location="cpu", weights_only=False)
    print(f"  2021 cache: {len(cls_cache_2021)} entries")

    # ── 6. Compute document embeddings ────────────────────────────────────
    print("\nComputing 2018 document embeddings...")
    emb_2018_train = (compute_doc_embeddings(predictor, cls_cache_2018_train,
                                              args.cls_budget, device)
                      if cls_cache_2018_train else {})
    emb_2018_val = (compute_doc_embeddings(predictor, cls_cache_2018_val,
                                            args.cls_budget, device)
                    if cls_cache_2018_val else {})
    del cls_cache_2018_train, cls_cache_2018_val

    print("Computing 2021 document embeddings...")
    emb_2021 = compute_doc_embeddings(predictor, cls_cache_2021,
                                       args.cls_budget, device)
    del cls_cache_2021

    # ── 7. Gather aligned embeddings for overlapping companies ────────────
    # For each overlapping company, look up its embedding in the correct
    # 2018 split cache and in the 2021 cache.
    X_2018_list, X_2021_list = [], []
    rates_2018_list, rates_2021_list = [], []
    used_cids = []

    for cid in overlap_cids:
        # 2021 side
        idx_2021, rate_2021 = map_2021[cid]
        if idx_2021 not in emb_2021:
            continue

        # 2018 side -- find the right cache (train or val)
        split, idx_2018, rate_2018 = all_map_2018_split[cid]
        if split == "train" and idx_2018 in emb_2018_train:
            e2018 = emb_2018_train[idx_2018]
        elif split == "val" and idx_2018 in emb_2018_val:
            e2018 = emb_2018_val[idx_2018]
        else:
            continue

        X_2018_list.append(e2018.numpy())
        X_2021_list.append(emb_2021[idx_2021].numpy())
        rates_2018_list.append(rate_2018)
        rates_2021_list.append(rate_2021)
        used_cids.append(cid)

    n_matched = len(used_cids)
    print(f"\nCompanies with embeddings in BOTH periods: {n_matched}")
    if n_matched == 0:
        print("ERROR: No matched embeddings. Check that CLS caches correspond "
              "to the document files.")
        return

    X_2018 = np.stack(X_2018_list)       # (N, D)
    X_2021 = np.stack(X_2021_list)       # (N, D)
    rates_2018 = np.array(rates_2018_list)
    rates_2021 = np.array(rates_2021_list)
    D = X_2018.shape[1]

    del emb_2018_train, emb_2018_val, emb_2021
    del X_2018_list, X_2021_list, rates_2018_list, rates_2021_list

    # ── 8. Fit linear domain adaptation: 2021_emb -> 2018_emb ─────────────
    print(f"\nFitting linear transform (2021 emb -> 2018 emb) on {n_matched} "
          f"companies, D={D}...")
    W, b = fit_linear_transform(X_2021, X_2018, reg_lambda=args.adapt_lambda)

    # Transform 2021 embeddings
    X_2021_adapted = apply_linear_transform(X_2021, W, b)

    # Sanity: reconstruction error on the fitting set
    recon_mse = ((X_2021_adapted - X_2018) ** 2).mean()
    print(f"  Reconstruction MSE (on fitting set): {recon_mse:.6f}")

    # ── 9. Predict 2021->2025 growth via the trained head ─────────────────
    print("\nPredicting 2021->2025 growth rates via adapted embeddings + head...")
    adapted_tensor = torch.from_numpy(X_2021_adapted).float().to(device)

    # Extract head from predictor
    unwrapped = (predictor._orig_mod
                 if hasattr(predictor, "_orig_mod") else predictor)
    head = unwrapped.head

    with torch.no_grad():
        preds_adapted = head(adapted_tensor).squeeze(-1).cpu().numpy()

    # Also predict directly from raw (unadapted) 2021 embeddings for comparison
    raw_tensor = torch.from_numpy(X_2021).float().to(device)
    with torch.no_grad():
        preds_raw = head(raw_tensor).squeeze(-1).cpu().numpy()

    # ── 10. Evaluate ──────────────────────────────────────────────────────
    actual = rates_2021  # actual 2021->2025 growth

    def metrics(name, predictions):
        mse = ((predictions - actual) ** 2).mean()
        mae = np.abs(predictions - actual).mean()
        # R^2 relative to the mean baseline
        ss_res = ((predictions - actual) ** 2).sum()
        ss_tot = ((actual - actual.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        print(f"  {name:40s}  MSE={mse:.6f}  MAE={mae:.6f}  R2={r2:.4f}")
        return mse, mae, r2

    print(f"\n{'='*80}")
    print(f"Walk-forward evaluation: {n_matched} companies")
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

    # Baseline 1: median of 2021->2025 growth (oracle, uses test labels)
    pred_median = np.full_like(actual, np.median(actual))
    metrics("Median baseline (oracle)", pred_median)

    # Baseline 2: naive persistence (2021->2025 = 2018->2021)
    metrics("Naive persistence (2021 = 2018 growth)", rates_2018)

    # Baseline 3: mean reversion (affine fit of 2021->2025 on 2018->2021)
    # y = a * x + c, fit on the full dataset
    x_mr = rates_2018
    y_mr = actual
    X_mr_aug = np.stack([x_mr, np.ones_like(x_mr)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(X_mr_aug, y_mr, rcond=None)
    a_mr, c_mr = coeffs
    pred_mr = a_mr * rates_2018 + c_mr
    print(f"  (mean-reversion fit: y = {a_mr:.4f} * x + {c_mr:.4f})")
    metrics("Mean reversion (affine fit, oracle)", pred_mr)

    # ── 11. Per-decile breakdown ──────────────────────────────────────────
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
        description="Walk-forward validation: predict 2021->2025 growth using "
                    "a model trained on 2018->2021 growth")

    parser.add_argument("--checkpoint", required=True,
                        help="Path to checkpoint_best/full_model.pt")
    parser.add_argument("--data-2018", required=True,
                        help="Path to documents.pt (2018 filings)")
    parser.add_argument("--data-2021", required=True,
                        help="Path to documents_base2021.pt (2021 filings)")
    parser.add_argument("--cls-cache-2018-train",
                        help="Path to 2018 train CLS cache "
                             "(e.g. cls_cache_train_epoch0.pt)")
    parser.add_argument("--cls-cache-2018-val",
                        help="Path to 2018 val CLS cache "
                             "(e.g. cls_cache_val_epoch0.pt)")
    parser.add_argument("--cls-cache-2021", required=True,
                        help="Path to 2021 CLS cache (same format as 2018). "
                             "Generate with cls_aggregator_training_pipeline "
                             "on documents_base2021.pt first.")
    parser.add_argument("--cls-budget", type=int, default=256,
                        help="Max CLS tokens per batch for aggregator forward")
    parser.add_argument("--val-ratio", type=float, default=0.1,
                        help="Must match the val_ratio used during training")
    parser.add_argument("--adapt-lambda", type=float, default=1e3,
                        help="Ridge penalty toward identity for domain adaptation")
    parser.add_argument("--aggregator-type", choices=["jepa", "cls"], default="jepa",
                        help="Which aggregator architecture the checkpoint uses")

    args = parser.parse_args()
    walk_forward_eval(args)


if __name__ == "__main__":
    main()
