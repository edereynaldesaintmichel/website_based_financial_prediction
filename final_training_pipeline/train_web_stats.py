"""
Training script for growth rate prediction from website statistics only.

Extracts the "## Website Statistics" portion of each document, encodes it
through the frozen T5 encoder (CLS embedding), and trains a linear head.

Only documents that contain website statistics (token sequence [817, 25729,
23363] = "## Website Statistics") are used.

Usage:
    python -m final_training_pipeline.train_web_stats \
        --data mlm_data/documents.pt \
        --encoder-checkpoint checkpoints/t5_cls/checkpoint_epoch5/full_model.pt
"""
import argparse
import math
import os
import random
import sys
import time
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from split_utils import split_documents
from final_training_pipeline.web_stats_model import build_web_stats_predictor
from chunk_utils import pad_and_collate, get_token_info

PRETRAINED_ID = "answerdotai/ModernBERT-base"

# "## Website Statistics" tokenized by ModernBERT
WEB_STATS_MARKER = [817, 25729, 23363]


# ---------------------------------------------------------------------------
# Extract website-stats tokens from a document
# ---------------------------------------------------------------------------

def find_marker(input_ids, marker):
    """Find start index of marker subsequence in input_ids tensor. Returns -1 if not found."""
    marker_t = torch.tensor(marker, dtype=input_ids.dtype)
    windows = input_ids.unfold(0, len(marker), 1)
    matches = (windows == marker_t).all(dim=1).nonzero(as_tuple=False)
    if len(matches) == 0:
        return -1
    return matches[0].item()


def extract_web_stats_chunk(doc, marker_start, cls_id, sep_id):
    """Extract tokens from marker_start to end of document, wrapped with CLS/SEP."""
    end = len(doc["input_ids"])
    # Strip trailing SEP if present
    if doc["input_ids"][-1] == sep_id:
        end -= 1

    chunk_ids = doc["input_ids"][marker_start:end]
    chunk_mask = doc["is_number_mask"][marker_start:end]
    chunk_vals = doc["number_values"][marker_start:end]

    chunk_ids = torch.cat([
        torch.tensor([cls_id], dtype=chunk_ids.dtype), chunk_ids,
        torch.tensor([sep_id], dtype=chunk_ids.dtype),
    ])
    chunk_mask = torch.cat([
        torch.tensor([False]), chunk_mask.bool(),
        torch.tensor([False]),
    ])
    chunk_vals = torch.cat([
        torch.tensor([0.0]), chunk_vals.float(),
        torch.tensor([0.0]),
    ])

    return {
        "input_ids": chunk_ids,
        "is_number_mask": chunk_mask,
        "number_values": chunk_vals,
        "seq_length": len(chunk_ids),
    }


# ---------------------------------------------------------------------------
# Build dataset: extract web stats from each doc
# ---------------------------------------------------------------------------

def build_web_stats_dataset(split_docs, cls_id, sep_id):
    """Returns list of (chunk_dict, growth_rate) for docs with web stats and valid growth_rate."""
    items = []
    n_no_stats = 0
    n_nan = 0
    for doc in split_docs:
        rate = doc.get("growth_rate", float("nan"))
        if math.isnan(rate):
            n_nan += 1
            continue
        pos = find_marker(doc["input_ids"], WEB_STATS_MARKER)
        if pos < 0:
            n_no_stats += 1
            continue
        chunk = extract_web_stats_chunk(doc, pos, cls_id, sep_id)
        items.append((chunk, rate))
    print(f"  {len(items)} docs with web stats + growth rate "
          f"(skipped: {n_no_stats} no stats, {n_nan} no growth rate)")
    return items


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

def form_encoding_batches(items, token_budget):
    """Pack items into batches respecting token budget (deterministic, sorted by length)."""
    sorted_items = sorted(range(len(items)), key=lambda i: items[i][0]["seq_length"])

    batch_indices = []
    current = []
    current_max = 0

    for idx in sorted_items:
        l = items[idx][0]["seq_length"]
        new_max = max(current_max, l)
        if current and new_max * (len(current) + 1) > token_budget:
            batch_indices.append(current)
            current = [idx]
            current_max = l
        else:
            current.append(idx)
            current_max = new_max
    if current:
        batch_indices.append(current)

    token_info = get_token_info(PRETRAINED_ID)
    pad_id = token_info["pad_id"]

    batches = []
    for bi in batch_indices:
        chunks = [items[i][0] for i in bi]
        rates = [items[i][1] for i in bi]
        input_ids, is_number_mask, number_values, attention_mask = pad_and_collate(chunks, pad_id)
        targets = torch.tensor(rates, dtype=torch.float32)
        batches.append((input_ids, is_number_mask, number_values, attention_mask, targets))
    return batches


@torch.no_grad()
def encode_dataset(predictor, items, token_budget, device):
    """Run frozen encoder once over all items, return list of (cls_embedding, growth_rate)."""
    batches = form_encoding_batches(items, token_budget)
    all_embs = []
    all_rates = []
    for input_ids, is_number_mask, number_values, attention_mask, targets in tqdm(
            batches, desc="  Encoding", unit="batch"):
        input_ids = input_ids.to(device)
        is_number_mask = is_number_mask.to(device)
        number_values = number_values.to(device)
        attention_mask = attention_mask.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cls_emb = predictor.encode(input_ids, is_number_mask, number_values,
                                       attention_mask)
        all_embs.append(cls_emb.cpu())
        all_rates.append(targets)
    return torch.cat(all_embs, dim=0), torch.cat(all_rates, dim=0)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = min(1.0, float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        ))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def save_checkpoint(path, head, optimizer, scheduler, epoch, global_step,
                    val_loss=None, args=None):
    os.makedirs(path, exist_ok=True)
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "head_state_dict": head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    if val_loss is not None:
        state["val_loss"] = val_loss
    if args is not None:
        state["args"] = vars(args)
    torch.save(state, os.path.join(path, "web_stats_model.pt"))
    print(f"  Saved checkpoint to {path}")


# ---------------------------------------------------------------------------
# Epoch
# ---------------------------------------------------------------------------

def run_epoch(head, embeddings, targets, device, args, batch_size=256,
              training=True, optimizer=None, scheduler=None, epoch=0,
              global_step=0):
    prefix = "Train" if training else "Val"
    N = len(embeddings)

    if training:
        head.train()
        perm = torch.randperm(N)
    else:
        head.eval()
        perm = torch.arange(N)

    total_loss = 0.0
    total_mae = 0.0
    n_batches = 0

    prev_grad = torch.is_grad_enabled()
    if not training:
        torch.set_grad_enabled(False)
    if training:
        optimizer.zero_grad()

    try:
        n_full = (N + batch_size - 1) // batch_size
        pbar = tqdm(range(0, N, batch_size), desc=f"  {prefix} epoch {epoch+1}",
                     unit="batch", total=n_full)
        for batch_idx, start in enumerate(pbar):
            idx = perm[start:start + batch_size]
            emb = embeddings[idx].to(device)
            tgt = targets[idx].to(device)

            prediction = head(emb).squeeze(-1)
            loss = nn.functional.mse_loss(prediction, tgt)

            if training:
                (loss / args.grad_accum_steps).backward()
                if (batch_idx + 1) % args.grad_accum_steps == 0:
                    nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

            with torch.no_grad():
                batch_mae = (prediction - tgt).abs().mean().item()

            total_loss += loss.item()
            total_mae += batch_mae
            n_batches += 1

            if n_batches % 10 == 0 or start + batch_size >= N:
                postfix = dict(
                    loss=f"{total_loss / n_batches:.4f}",
                    mae=f"{total_mae / n_batches:.4f}",
                )
                if training and scheduler is not None:
                    postfix["lr"] = f"{scheduler.get_last_lr()[0]:.2e}"
                pbar.set_postfix(postfix)

        if training and (batch_idx + 1) % args.grad_accum_steps != 0:
            nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

    finally:
        torch.set_grad_enabled(prev_grad)

    n = max(n_batches, 1)
    metrics = {"loss": total_loss / n, "mae": total_mae / n}
    return metrics, global_step


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("medium")
    print(f"Device: {device}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Documents ---
    t0 = time.time()
    print(f"\nLoading documents from {args.data}...")
    documents = torch.load(args.data, map_location="cpu", weights_only=False)
    print(f"  [TIMING] torch.load: {time.time() - t0:.1f}s")

    train_docs, val_docs = split_documents(documents, args.val_ratio)
    del documents
    print(f"  Split: {len(train_docs)} train, {len(val_docs)} val")

    token_info = get_token_info(PRETRAINED_ID)
    cls_id = token_info["cls_id"]
    sep_id = token_info["sep_id"]

    print("\nBuilding web-stats datasets...")
    train_dataset = build_web_stats_dataset(train_docs, cls_id, sep_id)
    val_dataset = build_web_stats_dataset(val_docs, cls_id, sep_id)
    del train_docs, val_docs

    if not train_dataset:
        print("ERROR: No training documents with website statistics.")
        return

    # --- Encoder: run once to cache CLS embeddings, then free ---
    print("\nBuilding WebStatsPredictor...")
    predictor = build_web_stats_predictor(args.encoder_checkpoint, device)
    predictor = predictor.to(device)

    print("\nEncoding train set (one-time)...")
    t0 = time.time()
    train_embs, train_targets = encode_dataset(
        predictor, train_dataset, args.token_budget, device)
    print(f"  {len(train_embs)} embeddings, {time.time() - t0:.1f}s")

    val_embs, val_targets = None, None
    if val_dataset:
        print("Encoding val set (one-time)...")
        t0 = time.time()
        val_embs, val_targets = encode_dataset(
            predictor, val_dataset, args.token_budget, device)
        print(f"  {len(val_embs)} embeddings, {time.time() - t0:.1f}s")

    del train_dataset, val_dataset
    del predictor.encoder_model
    torch.cuda.empty_cache()
    head = predictor.head
    print("Encoder freed — training head only on cached embeddings.\n")

    # --- Optimizer ---
    batch_size = 256
    steps_per_epoch = max(1, (len(train_embs) + batch_size - 1) // batch_size
                          // args.grad_accum_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-6,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"Training: {args.epochs} epochs, ~{steps_per_epoch} steps/epoch, "
          f"~{total_steps} total steps")
    print(f"batch_size: {batch_size}, grad_accum: {args.grad_accum_steps}")
    print(f"LR: {args.lr}, warmup: {warmup_steps} steps\n")

    # --- Training loop ---
    best_val_loss = float("inf")
    best_val_mae = float("inf")

    for epoch in range(args.epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*70}")

        t0 = time.time()
        train_metrics, global_step = run_epoch(
            head, train_embs, train_targets, device, args,
            batch_size=batch_size, training=True,
            optimizer=optimizer, scheduler=scheduler,
            epoch=epoch, global_step=0,
        )
        t_train = time.time() - t0
        print(f"\n  Train: loss={train_metrics['loss']:.4f} "
              f"mae={train_metrics['mae']:.4f} [{t_train:.1f}s]")

        if val_embs is not None:
            t0 = time.time()
            val_metrics, _ = run_epoch(
                head, val_embs, val_targets, device, args,
                batch_size=batch_size, training=False, epoch=epoch,
            )
            t_val = time.time() - t0
            val_loss = val_metrics["loss"]
            print(f"  Val:   loss={val_loss:.4f} "
                  f"mae={val_metrics['mae']:.4f} [{t_val:.1f}s]")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_mae = val_metrics["mae"]
                if not args.no_save:
                    save_checkpoint(
                        os.path.join(args.output_dir, "checkpoint_best"),
                        head, optimizer, scheduler,
                        epoch + 1, global_step, val_loss=val_loss, args=args)

    if best_val_loss < float("inf"):
        print(f"\nBest val loss: {best_val_loss:.4f} (MAE={best_val_mae:.4f})")
    print("\nTraining complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Growth rate prediction from website statistics (T5 encoder CLS)")

    parser.add_argument("--data", required=True,
                        help="Path to documents.pt")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--encoder-checkpoint", required=True,
                        help="Path to T5-style checkpoint (full_model.pt)")

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--output-dir", default="checkpoints/web_stats_predictor")
    parser.add_argument("--no-save", action="store_true")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
