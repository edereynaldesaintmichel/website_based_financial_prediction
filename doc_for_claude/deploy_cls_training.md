# Remote Deployment — JEPA-Style CLS Embedding Training

Fine-tunes the MLM-pretrained FinancialModernBert encoder so that CLS
embeddings capture document-level semantics. Two forward passes per chunk
with different dropout masks produce two views; loss is:

    L = MSE(same-chunk dropout views)
      + λ_centroid · MSE(chunk repr vs. document centroid)
      + λ_sigreg  · SIGReg(across-document embeddings)

Batches contain at most 2 chunks per document (soft positives for the
centroid term). No decoder, no aggregator — just the encoder.

## Prerequisites

- `HF_TOKEN` with read access to the `edereynal/financial_prediction`
  dataset. Artifacts needed: `documents.pt` and
  `mlm_encoder/full_model.pt`.

## Steps

1. **Connect** via SSH (details provided per-session).

2. **Clone repo and run setup** on the remote. `setup.sh` is gitignored
   (contains the HF token), so rsync it from the local repo first.

   On the remote:
   ```
   cd /workspace && git clone https://github.com/edereynaldesaintmichel/website_based_financial_prediction.git
   ```

   From your local machine (project root):
   ```
   rsync -avz cls_training_pipeline/setup.sh \
       <user>@<remote>:/workspace/website_based_financial_prediction/cls_training_pipeline/setup.sh
   ```

   Back on the remote (activate venv first — all commands below assume it):
   ```
   source /venv/main/bin/activate
   cd /workspace/website_based_financial_prediction && bash cls_training_pipeline/setup.sh
   ```

   Populates:
   - `/workspace/data/documents.pt`
   - `/workspace/data/encoder_checkpoint/full_model.pt` (MLM-pretrained encoder)

3. **Check GPUs**:
   ```
   nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
   ```

4. **Token budget and VRAM**:
   - The encoder is ~150M params (~300 MB in bf16). VRAM is dominated by
     activations from two full forward passes per batch (dropout views).
   - `--token_budget`: max padded tokens per batch. Two forward passes
     through the full encoder means ~2× the memory of a single-pass MLM
     batch at the same token budget.
   - Starting points:
     - **80 GB H100**: `--token_budget 8192`
     - **48 GB A40/L40**: `--token_budget 4096`
     - **24 GB 4090**: `--token_budget 2048`, `--grad_accum_steps 2`
   - If OOM, halve `--token_budget` and double `--grad_accum_steps`.
   - LR does not need to scale with batch size (Muon is scale-invariant
     for the 2D params that dominate the parameter count).

5. **Training command** (user runs in their SSH session — do NOT run
   yourself). All commands assume `source /venv/main/bin/activate`.

   ```
   cd /workspace/website_based_financial_prediction && nohup python \
       -m cls_training_pipeline.train \
       --data /workspace/data/documents.pt \
       --encoder_checkpoint /workspace/data/encoder_checkpoint/full_model.pt \
       --output_dir /workspace/data/cls_jepa \
       --token_budget 4096 \
       --compile \
       > train_cls.log 2>&1 &
   ```

   Key flags:
   - `--muon_lr 0.02` (default) — Muon LR for 2D weight matrices.
   - `--lr 3e-4` (default) — AdamW LR for 1D params (norms, biases).
   - `--centroid_lambda 0.5` — weight for same-doc centroid MSE.
   - `--sigreg_lambda 1.0` — weight for SIGReg anti-collapse.
   - `--encoder_dropout 0.3` — dropout for augmentation views.
   - `--mask_prob 0.15` — probability of zeroing token embeddings (independent per view).
   - `--epochs 5` (default).

6. **Retrieve the checkpoint** after training:
   ```
   rsync -avz <user>@<remote>:/workspace/data/cls_jepa/best/ checkpoints/cls_jepa/best/
   ```

   Or push to HF:
   ```
   hf upload edereynal/financial_prediction \
       /workspace/data/cls_jepa/best/full_model.pt \
       cls_jepa/full_model.pt --repo-type dataset
   ```

## Resuming

Re-run the same command with
`--resume_from /workspace/data/cls_jepa/checkpoint_latest`. A periodic
checkpoint is saved every `--checkpoint_minutes` (default 30). The
checkpoint restores encoder weights + optimizer + scheduler state.

## Notes

- Single-GPU training (no DDP). The encoder fits comfortably on one GPU;
  the bottleneck is the two forward passes per batch.
- Optimizer: Muon for 2D hidden matrices + AdamW for 1D params
  (LayerNorm, biases), via `CombinedOptimizer`. Cosine LR schedule with
  warmup.
- `lm_head` and `number_head` are dropped at startup — only the encoder
  backbone + `number_embedder` are kept and trained. The saved checkpoint
  is a `FinancialModernBert` state dict (minus the heads).
- The output checkpoint can be loaded downstream by the T5 pipeline
  (as `--encoder_checkpoint`) or by any pipeline that consumes
  `FinancialModernBert` weights — heads are re-initialized from
  pretrained weights by those pipelines.
- SSH + `HF_TOKEN` per-session; PyTorch + CUDA pre-installed on vast.ai.
