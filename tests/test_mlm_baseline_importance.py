"""
Baseline MLM reconstruction test (no CLS conditioning).

Same setup as test_cls_importance.py but uses the plain FinancialModernBert MLM
model: mask the input, predict masked tokens directly.  This gives a baseline to
compare against the T5-style correct-CLS / wrong-CLS results.

Usage:
    python -m tests.test_mlm_baseline_importance
"""
import os
import random
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from financial_bert import FinancialBertTokenizer, FinancialModernBertConfig, FinancialModernBert
from chunk_utils import get_token_info, get_boundaries, chunk_spans, extract_chunk
from t5_style_training_pipeline.train import create_masked_inputs


CHECKPOINT = "checkpoints/mlm_full/checkpoint_epoch3/full_model.pt"
PRETRAINED_ID = "answerdotai/ModernBERT-base"
DOCUMENTS_PATH = "mlm_data/documents.pt"
NUM_TRIALS = 5
MASK_RATES = [0.15, 0.25, 0.45, 0.60, 0.80]
DOC_INDICES = [8059, 7925]
CHUNK_TARGET = 512


def load_model(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = FinancialModernBertConfig.from_pretrained(PRETRAINED_ID)
    if "args" in ckpt and isinstance(ckpt["args"], dict):
        config.num_magnitude_bins = ckpt["args"].get("num_magnitude_bins", 128)

    model = FinancialModernBert(config)

    state_dict = {k.removeprefix("_orig_mod."): v
                  for k, v in ckpt["model_state_dict"].items()}
    del ckpt
    model.load_state_dict(state_dict)
    del state_dict
    model.eval()
    print(f"  Loaded {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")
    return model


def chunk_to_batch(chunk):
    return {
        "input_ids": chunk["input_ids"].unsqueeze(0).long(),
        "is_number_mask": chunk["is_number_mask"].unsqueeze(0).long(),
        "number_values": chunk["number_values"].unsqueeze(0).float(),
        "attention_mask": torch.ones(1, chunk["seq_length"], dtype=torch.long),
    }


def evaluate_reconstruction(model, encoded, device, config,
                            tokenizer, mask_prob, num_trials=NUM_TRIALS):
    input_ids = encoded["input_ids"].to(device)
    number_values = encoded["number_values"].to(device)
    is_number_mask = encoded["is_number_mask"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    mask_token_id = tokenizer.mask_token_id
    pad_token_id = tokenizer.pad_token_id
    magnitude_sentinel = config.magnitude_max + 1.0
    vocab_size = config.vocab_size
    mag_min = config.magnitude_min
    mag_max = config.magnitude_max

    totals = {"loss": 0.0, "loss_text": 0.0, "loss_mag": 0.0,
              "text_acc": 0.0, "n_text_masked": 0, "n_num_masked": 0}

    for _ in range(num_trials):
        (masked_input_ids, masked_number_values, masked_is_number_mask,
         labels_text, labels_magnitude) = create_masked_inputs(
            input_ids, is_number_mask, number_values,
            mask_token_id=mask_token_id, pad_token_id=pad_token_id,
            magnitude_sentinel=magnitude_sentinel, vocab_size=vocab_size,
            magnitude_min=mag_min, magnitude_max=mag_max,
            mask_prob_min=mask_prob, mask_prob_max=mask_prob,
        )

        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "mps"):
            outputs = model(
                input_ids=masked_input_ids,
                number_values=masked_number_values,
                is_number_mask=masked_is_number_mask,
                attention_mask=attention_mask,
            )
        text_logits = outputs["text_logits"].float()
        mag_logits = outputs["magnitude_logits"].float()

        # Text loss & accuracy
        text_mask = labels_text.view(-1) != -100
        if text_mask.any():
            masked_logits = text_logits.view(-1, vocab_size)[text_mask]
            masked_labels = labels_text.view(-1)[text_mask]
            loss_text = F.cross_entropy(masked_logits, masked_labels).item()
            acc = (masked_logits.argmax(dim=-1) == masked_labels).float().mean().item()
            n_text = text_mask.sum().item()
        else:
            loss_text, acc, n_text = 0.0, 0.0, 0

        # Magnitude loss
        mag_mask = labels_magnitude.view(-1) != -100
        if mag_mask.any():
            target_mags = labels_magnitude.view(-1)[mag_mask]
            pred_mag_logits = mag_logits.view(-1, config.num_magnitude_bins)[mag_mask]
            n_bins = config.num_magnitude_bins
            norm_pos = (target_mags.clamp(mag_min, mag_max) - mag_min) / (mag_max - mag_min) * (n_bins - 1)
            lower_idx = norm_pos.floor().long()
            upper_idx = norm_pos.ceil().long()
            weight_upper = norm_pos - lower_idx.float()
            weight_lower = 1.0 - weight_upper
            log_probs = F.log_softmax(pred_mag_logits, dim=-1)
            loss_mag = -(
                weight_lower * log_probs.gather(1, lower_idx.unsqueeze(1)).squeeze(1)
                + weight_upper * log_probs.gather(1, upper_idx.unsqueeze(1)).squeeze(1)
            ).mean().item()
            n_num = mag_mask.sum().item()
        else:
            loss_mag, n_num = 0.0, 0

        totals["loss"] += loss_text + loss_mag
        totals["loss_text"] += loss_text
        totals["loss_mag"] += loss_mag
        totals["text_acc"] += acc
        totals["n_text_masked"] += n_text
        totals["n_num_masked"] += n_num

    n = num_trials
    return {k: v / n for k, v in totals.items()}


def chunk_document(doc, token_info, chunk_target):
    content_len = doc["seq_length"] - 2
    boundaries = get_boundaries(doc["input_ids"], token_info["newline_ids"])
    spans = chunk_spans(content_len, boundaries, lambda: chunk_target)
    chunks = [
        extract_chunk(doc, s, e, token_info["cls_id"], token_info["sep_id"])
        for s, e in spans
    ]
    return chunks


def main():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    print(f"\nLoading model from {CHECKPOINT}...")
    model = load_model(CHECKPOINT)
    model = model.to(device)
    config = model.config
    tokenizer = FinancialBertTokenizer(PRETRAINED_ID)

    print(f"\nLoading documents from {DOCUMENTS_PATH}...")
    documents = torch.load(DOCUMENTS_PATH, map_location="cpu", weights_only=False)
    print(f"  {len(documents)} documents total")
    selected = [documents[i] for i in DOC_INDICES]
    del documents

    filenames = [d["source_file"] for d in selected]
    print(f"\nSelected {len(filenames)} documents:")
    for f in filenames:
        print(f"  {f}")

    token_info = get_token_info(PRETRAINED_ID)
    print(f"\nChunking documents (target={CHUNK_TARGET} tokens)...")
    all_chunks = []

    for doc in selected:
        fname = doc["source_file"]
        raw_chunks = chunk_document(doc, token_info, CHUNK_TARGET)
        print(f"\n  {fname}: {len(raw_chunks)} chunks")

        for ci, chunk in enumerate(raw_chunks):
            encoded = chunk_to_batch(chunk)
            seq_len = chunk["seq_length"]
            n_nums = chunk["is_number_mask"].sum().int().item()
            print(f"    chunk {ci:2d}: seq_len={seq_len:4d}, numbers={n_nums:3d}")
            all_chunks.append(encoded)

    total_chunks = len(all_chunks)
    print(f"\nTotal: {total_chunks} chunks across {len(filenames)} documents")

    print(f"\n{'='*80}")
    print(f"  MLM BASELINE SWEEP: {total_chunks} chunks x {len(MASK_RATES)} mask rates")
    print(f"  {NUM_TRIALS} masking trials per condition")
    print(f"  No CLS conditioning (standard MLM)")
    print(f"{'='*80}")

    results = {rate: {"loss": 0, "text": 0, "mag": 0, "acc": 0, "n": 0}
               for rate in MASK_RATES}

    for rate in MASK_RATES:
        print(f"\n--- Mask rate: {rate*100:.0f}% ---")
        for ci, enc in enumerate(all_chunks):
            m = evaluate_reconstruction(
                model, enc, device, config, tokenizer, mask_prob=rate)
            if device.type == "mps":
                torch.mps.empty_cache()

            results[rate]["loss"] += m["loss"]
            results[rate]["text"] += m["loss_text"]
            results[rate]["mag"] += m["loss_mag"]
            results[rate]["acc"] += m["text_acc"]
            results[rate]["n"] += 1

            seq_len = enc["input_ids"].shape[1]
            print(f"  chunk {ci+1:2d}/{total_chunks} (len={seq_len})  "
                  f"loss={m['loss']:.3f} text_loss={m['loss_text']:.3f} "
                  f"acc={m['text_acc']:.1%} mag_loss={m['loss_mag']:.3f}")

    print(f"\n{'='*80}")
    print(f"  RESULTS (averaged over {total_chunks} chunks from {len(filenames)} documents)")
    print(f"  checkpoint: {CHECKPOINT}")
    print(f"  chunk_target={CHUNK_TARGET}")
    print(f"{'='*80}")
    print(f"\n  {'Mask%':>6}  {'Loss':>10}  {'Text Loss':>10}  {'Text Acc':>9}  {'Mag Loss':>9}")
    print(f"  {'-'*55}")

    for rate in MASK_RATES:
        n = results[rate]["n"]
        avg = {k: v / n for k, v in results[rate].items() if k != "n"}
        print(f"  {rate*100:5.0f}%  {avg['loss']:10.4f}  {avg['text']:10.4f}  "
              f"{avg['acc']:8.1%}  {avg['mag']:9.4f}")


if __name__ == "__main__":
    main()
