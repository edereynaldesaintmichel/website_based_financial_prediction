"""
JEPA-style CLS embedding training for FinancialModernBert.

Fine-tunes an MLM-pretrained encoder so that CLS embeddings capture
document-level semantics. Two views of each chunk (different dropout masks)
should produce similar CLS vectors, and different chunks from the same
document should cluster near their document centroid.

Loss:
    L = MSE_dropout(same chunk, two dropout views)
      + λ_centroid · MSE_centroid(chunk embeddings vs. document centroid)
      + λ_sigreg  · SIGReg(across-document CLS embeddings)

Batching:  chunks sorted by (length, doc_idx), greedily packed with a token
budget and at most 2 chunks per document per batch.

Usage:
    python -m cls_training_pipeline.train \
        --data mlm_data/documents.pt \
        --encoder_checkpoint checkpoints/mlm_full_baseline/checkpoint_epoch3/full_model.pt
"""
import argparse
import math
import os
import random
import sys
import time
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from financial_bert import (
    FinancialModernBert,
    FinancialModernBertConfig,
)
from chunk_utils import (
    get_token_info, get_boundaries, chunk_spans, extract_chunk, pad_and_collate,
)
from cls_aggregator_training_pipeline.muon import Muon, CombinedOptimizer
from split_utils import split_documents

PRETRAINED_ID = "answerdotai/ModernBERT-base"
CHUNK_MIN = 128
CHUNK_MAX = 1024
MAX_SAME_DOC_PER_BATCH = 2
MIN_SIGREG_SAMPLES = 32


# ─── Model loading ─────────────────────────────────────────────────────────

def load_encoder(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        num_mag_bins = ckpt.get("args", {}).get("num_magnitude_bins", 128)
    else:
        state = ckpt
        num_mag_bins = 128
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    del ckpt

    config = FinancialModernBertConfig.from_pretrained(PRETRAINED_ID)
    config.num_magnitude_bins = num_mag_bins
    model = FinancialModernBert(config)
    model.load_state_dict(state, strict=True)
    del state

    model.to(device)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Loaded encoder: {n:.1f}M params")
    return model


def enable_encoder_dropout(model, dropout_prob=0.1):
    config = model.modernbert.config
    config.attention_dropout = dropout_prob
    config.embedding_dropout = dropout_prob
    config.mlp_dropout = dropout_prob
    config.classifier_dropout = dropout_prob
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = dropout_prob


def get_cls_embeddings(model, input_ids, number_values, is_number_mask,
                       attention_mask, mask_prob=0.0):
    """Forward pass through the encoder, return CLS hidden states (B, D)."""
    text_embeds = model._get_embedding_layer()(input_ids)
    num_embeds = model.number_embedder(number_values)
    D = model.config.hidden_size
    mask = is_number_mask.unsqueeze(-1).expand(-1, -1, D).bool()
    embeds = torch.where(mask, num_embeds, text_embeds)

    if mask_prob > 0.0 and model.training:
        B, L = input_ids.shape
        token_mask = torch.rand(B, L, device=embeds.device) < mask_prob
        # Never mask position 0 (CLS) or padding positions
        token_mask[:, 0] = False
        token_mask = token_mask & (attention_mask == 1)
        embeds = embeds * (~token_mask).unsqueeze(-1)

    out = model.modernbert(inputs_embeds=embeds, attention_mask=attention_mask)
    return out.last_hidden_state[:, 0, :]


# ─── Chunking ──────────────────────────────────────────────────────────────

def chunk_documents(documents, tok_info, seed):
    cls_id, sep_id = tok_info["cls_id"], tok_info["sep_id"]
    nl_ids = tok_info["newline_ids"]
    rng = random.Random(seed)
    all_chunks = []
    for doc_idx, doc in enumerate(documents):
        content_len = len(doc["input_ids"]) - 2
        if content_len < 1:
            continue
        boundaries = get_boundaries(doc["input_ids"], nl_ids)
        spans = chunk_spans(
            content_len, boundaries,
            lambda: rng.randint(CHUNK_MIN, CHUNK_MAX),
        )
        for ci, (s, e) in enumerate(spans):
            chunk = extract_chunk(doc, s, e, cls_id, sep_id)
            chunk["doc_idx"] = doc_idx
            all_chunks.append(chunk)
    return all_chunks


# ─── Batching ──────────────────────────────────────────────────────────────

def form_batches(chunks, token_budget):
    """Sort by (length, doc_idx), greedily pack with a token budget and at
    most MAX_SAME_DOC_PER_BATCH chunks per document per batch.

    Chunks that would violate the per-doc cap are deferred and retried in a
    second pass.
    """
    chunks_sorted = sorted(chunks, key=lambda c: (c["seq_length"], c["doc_idx"]))
    batches = []
    deferred = []

    def _pack(items):
        nonlocal batches
        local_deferred = []
        batch = []
        batch_max_len = 0
        doc_counts = {}

        for chunk in items:
            l = chunk["seq_length"]
            d = chunk["doc_idx"]
            new_max = max(batch_max_len, l)

            if batch and new_max * (len(batch) + 1) > token_budget:
                batches.append(batch)
                batch = [chunk]
                batch_max_len = l
                doc_counts = {d: 1}
                continue

            if doc_counts.get(d, 0) >= MAX_SAME_DOC_PER_BATCH:
                local_deferred.append(chunk)
                continue

            batch.append(chunk)
            batch_max_len = new_max
            doc_counts[d] = doc_counts.get(d, 0) + 1

        if batch:
            batches.append(batch)
        return local_deferred

    deferred = _pack(chunks_sorted)
    if deferred:
        _pack(deferred)

    random.shuffle(batches)
    return batches


# ─── SIGReg ────────────────────────────────────────────────────────────────

def sigreg_loss(x, sketch_dim=64):
    """ECF-based regularization toward standard Gaussian. x: (N, C)."""
    N, C = x.shape
    A = torch.randn(C, sketch_dim, device=x.device, dtype=x.dtype)
    A = A / (A.norm(p=2, dim=0, keepdim=True) + 1e-6)

    t = torch.linspace(-5, 5, 17, device=x.device, dtype=x.dtype)
    exp_f = torch.exp(-0.5 * t * t)

    proj = x @ A
    args = proj.unsqueeze(2) * t.view(1, 1, -1)
    ecf = torch.exp(1j * args.float()).mean(dim=0)

    diff_sq = (ecf - exp_f.float().unsqueeze(0)).abs().square()
    err = diff_sq * exp_f.float().unsqueeze(0)
    loss = torch.trapz(err, t.float(), dim=1) * N
    return loss.mean()


# ─── LR schedule ───────────────────────────────────────────────────────────

def get_cosine_schedule(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─── Epoch ─────────────────────────────────────────────────────────────────

def run_epoch(model, documents, device, tok_info, args,
              optimizer=None, scheduler=None, epoch=0, global_step=0,
              training=True):
    prefix = "Train" if training else "Val"
    model.train() if training else model.eval()

    chunk_seed = args.seed + epoch + (0 if training else 10000)
    all_chunks = chunk_documents(documents, tok_info, chunk_seed)
    n_chunks = len(all_chunks)
    avg_len = sum(c["seq_length"] for c in all_chunks) / max(n_chunks, 1)
    print(f"  {prefix}: {n_chunks} chunks (avg {avg_len:.0f} tokens)")

    batches = form_batches(all_chunks, args.token_budget)
    del all_chunks
    print(f"  {len(batches)} batches (token_budget={args.token_budget})")

    pad_id = tok_info["pad_id"]
    totals = dict(loss=0.0, mse_drop=0.0, mse_cent=0.0, reg=0.0, n=0)
    recent = {k: deque(maxlen=100) for k in ("loss", "mse_drop", "mse_cent", "reg")}
    accum = 0

    prev_grad = torch.is_grad_enabled()
    if not training:
        torch.set_grad_enabled(False)
    if training:
        optimizer.zero_grad()

    try:
        pbar = tqdm(batches, desc=f"  {prefix} epoch {epoch+1}", unit="batch")
        for batch_chunks in pbar:
            ids, num_mask, num_vals, attn_mask = pad_and_collate(batch_chunks, pad_id)
            ids = ids.to(device)
            num_mask = num_mask.to(device)
            num_vals = num_vals.to(device)
            attn_mask = attn_mask.to(device)

            doc_ids = torch.tensor(
                [c["doc_idx"] for c in batch_chunks],
                dtype=torch.long, device=device,
            )

            # Two forward passes with different dropout + token masks
            mp = args.mask_prob if training else 0.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls_a = get_cls_embeddings(
                    model, ids, num_vals, num_mask, attn_mask, mask_prob=mp)
                cls_b = get_cls_embeddings(
                    model, ids, num_vals, num_mask, attn_mask, mask_prob=mp)
            cls_a = cls_a.float()
            cls_b = cls_b.float()

            # ── Loss 1: dropout consistency (same chunk, two views) ────
            mse_drop = F.mse_loss(cls_a, cls_b)

            # ── Loss 2: centroid pull (same-doc chunks → shared centroid)
            # For each doc with ≥2 chunks in the batch, compute centroid
            # of mean-of-views, then MSE each mean-of-views to centroid.
            chunk_repr = (cls_a + cls_b) / 2  # (B, D)
            unique_docs = doc_ids.unique()
            centroid_losses = []
            for d in unique_docs:
                mask_d = doc_ids == d
                if mask_d.sum() < 2:
                    continue
                reprs = chunk_repr[mask_d]       # (K, D)
                centroid = reprs.mean(dim=0)      # (D,)
                centroid_losses.append(
                    (reprs - centroid.unsqueeze(0)).square().mean())
            if centroid_losses:
                mse_cent = torch.stack(centroid_losses).mean()
            else:
                mse_cent = cls_a.new_zeros(())

            # ── Loss 3: SIGReg anti-collapse ───────────────────────────
            all_cls = torch.cat([cls_a, cls_b], dim=0)
            if all_cls.shape[0] >= MIN_SIGREG_SAMPLES:
                reg = sigreg_loss(all_cls)
            else:
                reg = cls_a.new_zeros(())

            loss = (mse_drop
                    + args.centroid_lambda * mse_cent
                    + args.sigreg_lambda * reg)

            if training:
                accum += 1
                (loss / args.grad_accum_steps).backward()
                if accum % args.grad_accum_steps == 0:
                    nn.utils.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

            for k, v in [("loss", loss), ("mse_drop", mse_drop),
                         ("mse_cent", mse_cent), ("reg", reg)]:
                val = v.item() if torch.is_tensor(v) else float(v)
                totals[k] += val
                recent[k].append(val)
            totals["n"] += 1

            if totals["n"] % 20 == 0:
                ma = {k: sum(recent[k]) / len(recent[k]) for k in recent}
                postfix = dict(
                    drop=f"{ma['mse_drop']:.4f}",
                    cent=f"{ma['mse_cent']:.4f}",
                    reg=f"{ma['reg']:.4f}",
                )
                if training and scheduler is not None:
                    postfix["lr"] = f"{scheduler.get_last_lr()[0]:.2e}"
                pbar.set_postfix(postfix)

        if training and accum % args.grad_accum_steps != 0:
            nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1
    finally:
        torch.set_grad_enabled(prev_grad)

    n = max(totals["n"], 1)
    metrics = {k: totals[k] / n for k in ("loss", "mse_drop", "mse_cent", "reg")}
    metrics["n_batches"] = totals["n"]
    return metrics, global_step


# ─── Checkpoint ────────────────────────────────────────────────────────────

def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step,
                    val_metrics=None, args=None):
    os.makedirs(path, exist_ok=True)
    unwrapped = model._orig_mod if hasattr(model, "_orig_mod") else model
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": unwrapped.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    if val_metrics is not None:
        state["val_metrics"] = val_metrics
    if args is not None:
        state["args"] = vars(args)
    torch.save(state, os.path.join(path, "full_model.pt"))
    print(f"  Saved checkpoint to {path}")


# ─── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="JEPA-style CLS embedding training")
    parser.add_argument("--data", required=True)
    parser.add_argument("--encoder_checkpoint", required=True,
                        help="Path to MLM checkpoint (full_model.pt)")
    parser.add_argument("--output_dir", default="checkpoints/cls_jepa")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="AdamW LR for 1D params (norms, biases).")
    parser.add_argument("--muon_lr", type=float, default=0.02,
                        help="Muon LR for 2D hidden matrices.")
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--token_budget", type=int, default=16384)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--centroid_lambda", type=float, default=0.5,
                        help="Weight for same-doc centroid MSE.")
    parser.add_argument("--sigreg_lambda", type=float, default=0.1,
                        help="Weight for SIGReg anti-collapse.")
    parser.add_argument("--encoder_dropout", type=float, default=0.3)
    parser.add_argument("--mask_prob", type=float, default=0.15)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--checkpoint_minutes", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"Device: {device}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"\nLoading documents from {args.data}...")
    documents = torch.load(args.data, map_location="cpu", weights_only=False)
    train_docs, val_docs = split_documents(documents, args.val_ratio)
    del documents
    print(f"  {len(train_docs)} train, {len(val_docs)} val documents")

    tok_info = get_token_info(PRETRAINED_ID)

    print(f"\nLoading encoder from {args.encoder_checkpoint}...")
    model = load_encoder(args.encoder_checkpoint, device)
    enable_encoder_dropout(model, args.encoder_dropout)
    print(f"  Encoder dropout: {args.encoder_dropout}, mask_prob: {args.mask_prob}")

    # Drop heads not needed for CLS training — saves memory and avoids
    # wasting optimizer state on unused parameters.
    del model.lm_head, model.number_head
    torch.cuda.empty_cache()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params (encoder only): {n_train/1e6:.1f}M")

    if args.compile:
        print("Compiling model with torch.compile...")
        model = torch.compile(model, dynamic=True)

    # Muon for 2D hidden matrices, AdamW for the rest.
    muon_params = [p for p in model.parameters()
                   if p.requires_grad and p.ndim == 2]
    adamw_params = [p for p in model.parameters()
                    if p.requires_grad and p.ndim != 2]
    print(f"Optimizer: Muon ({sum(p.numel() for p in muon_params)/1e6:.1f}M) "
          f"+ AdamW ({sum(p.numel() for p in adamw_params)/1e6:.2f}M)")
    optimizer = CombinedOptimizer([
        Muon(muon_params, lr=args.muon_lr, momentum=0.95,
             weight_decay=args.weight_decay),
        torch.optim.AdamW(adamw_params, lr=args.lr,
                          weight_decay=args.weight_decay),
    ])

    # Estimate total steps for LR schedule.
    total_content = sum(len(d["input_ids"]) - 2 for d in train_docs)
    avg_chunk_len = (CHUNK_MIN + CHUNK_MAX) / 2
    est_chunks = total_content / avg_chunk_len
    est_batches = est_chunks * avg_chunk_len / args.token_budget
    steps_per_epoch = int(est_batches / args.grad_accum_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))

    scheduler = get_cosine_schedule(optimizer, warmup_steps, total_steps)
    os.makedirs(args.output_dir, exist_ok=True)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")

    if args.resume_from:
        ckpt_file = os.path.join(args.resume_from, "full_model.pt")
        print(f"\nResuming from {ckpt_file}...")
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        unwrapped = model._orig_mod if hasattr(model, "_orig_mod") else model
        state = {k.removeprefix("_orig_mod."): v
                 for k, v in ckpt["model_state_dict"].items()}
        unwrapped.load_state_dict(state)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"]
        global_step = ckpt["global_step"]
        best_val_loss = ckpt.get("val_metrics", {}).get("loss", float("inf"))
        print(f"  Resumed at epoch={start_epoch}, step={global_step}")
        del ckpt

    print(f"\nTraining: {args.epochs} epochs, ~{steps_per_epoch} steps/epoch")
    print(f"token_budget={args.token_budget}, grad_accum={args.grad_accum_steps}")
    print(f"LR: AdamW {args.lr}, Muon {args.muon_lr}, warmup {warmup_steps}")
    print(f"centroid_lambda={args.centroid_lambda}, "
          f"sigreg_lambda={args.sigreg_lambda}")
    print()

    last_ckpt_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*70}")

        t0 = time.time()
        tr, global_step = run_epoch(
            model, train_docs, device, tok_info, args,
            optimizer=optimizer, scheduler=scheduler,
            epoch=epoch, global_step=global_step, training=True)
        t_train = time.time() - t0
        print(f"\n  Train: loss={tr['loss']:.4f} "
              f"drop={tr['mse_drop']:.4f} cent={tr['mse_cent']:.4f} "
              f"reg={tr['reg']:.4f} [{t_train:.0f}s]")

        va = None
        if val_docs:
            t0 = time.time()
            va, _ = run_epoch(
                model, val_docs, device, tok_info, args,
                epoch=epoch, training=False)
            t_val = time.time() - t0
            print(f"  Val:   loss={va['loss']:.4f} "
                  f"drop={va['mse_drop']:.4f} cent={va['mse_cent']:.4f} "
                  f"reg={va['reg']:.4f} [{t_val:.0f}s]")

        val_loss = va["loss"] if va else tr["loss"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                os.path.join(args.output_dir, "best"),
                model, optimizer, scheduler,
                epoch + 1, global_step, val_metrics=va, args=args)
            print(f"  New best (loss={val_loss:.4f})")
        else:
            print(f"  Val loss {val_loss:.4f} ≥ best {best_val_loss:.4f}")

        if (args.checkpoint_minutes > 0
                and time.time() - last_ckpt_time >= args.checkpoint_minutes * 60):
            save_checkpoint(
                os.path.join(args.output_dir, "checkpoint_latest"),
                model, optimizer, scheduler,
                epoch + 1, global_step, val_metrics=va, args=args)
            last_ckpt_time = time.time()

    save_checkpoint(
        os.path.join(args.output_dir, f"checkpoint_epoch{args.epochs}"),
        model, optimizer, scheduler,
        args.epochs, global_step, val_metrics=va, args=args)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
