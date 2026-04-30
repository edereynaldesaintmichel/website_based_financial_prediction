# Remote Deployment — Web Stats Predictor Training

Trains a linear regression head on top of the frozen T5 encoder's CLS
embedding, using only the website-statistics portion of each document.
The encoder runs at train time (not from cached CLS embeddings), so this
pipeline requires the T5 checkpoint on the node.

Each document's `input_ids` are scanned for the token sequence
`[817, 25729, 23363]` ("## Website Statistics"). Everything from that
marker to end-of-document is extracted, wrapped with CLS/SEP, and fed
through the frozen T5 encoder. Documents without the marker or without
a valid `growth_rate` are skipped.

## Prerequisites

- `HF_TOKEN` with read access to the `edereynal/financial_prediction`
  dataset. Needed to pull `documents.pt`, `documents_base2021.pt`, and
  the T5 encoder checkpoint.

## Steps

1. **Connect** via SSH (details provided per-session).

2. **Clone and install dependencies** on the remote:

   ```
   cd /workspace && git clone https://github.com/edereynaldesaintmichel/website_based_financial_prediction.git
   source /venv/main/bin/activate
   pip install transformers tqdm beautifulsoup4 huggingface_hub
   ```

3. **Download artifacts:**

   ```
   source /venv/main/bin/activate
   export HF_TOKEN=<token>

   REPO="edereynal/financial_prediction"
   DATA_DIR="/workspace/data"
   mkdir -p "${DATA_DIR}"

   # Tokenized documents (growth rates embedded per document)
   hf download "${REPO}" documents.pt documents_base2021.pt \
       --repo-type dataset --local-dir "${DATA_DIR}"

   # T5 encoder checkpoint
   hf download "${REPO}" t5_cls/full_model.pt \
       --repo-type dataset --local-dir "${DATA_DIR}"
   ```

   Populates:
   - `/workspace/data/documents.pt` (2018 train fold)
   - `/workspace/data/documents_base2021.pt` (2021 validation fold)
   - `/workspace/data/t5_cls/full_model.pt` (T5-style encoder weights)

4. **Check GPUs:**
   ```
   nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
   ```

5. **Token budgets:**
   - The T5 encoder (~149M) runs inference per batch. Memory is dominated
     by the encoder forward pass on padded web-stats sequences.
   - `--token-budget`: max total padded tokens per batch (same semantics
     as the aggregator pipeline's `--encoder-token-budget`).
   - Starting points:
     - **192 GB B200**: `--token-budget 32768`
     - **32 GB 5090**:  `--token-budget 8192`
   - If OOM, halve `--token-budget` and bump `--grad-accum-steps`.

6. **Training command** (user runs in their SSH session — do NOT run yourself).
   All commands assume `source /venv/main/bin/activate` has been run.

   ```
   cd /workspace/website_based_financial_prediction && python \
       -m final_training_pipeline.train_web_stats \
       --data /workspace/data/documents.pt \
       --encoder-checkpoint /workspace/data/t5_cls/full_model.pt \
       --output-dir /workspace/data/web_stats_predictor \
       --token-budget 8192 \
       --lr 1e-3 \
       --epochs 30
   ```

   The encoder is always frozen — only the linear head trains.

7. **Retrieve the checkpoint** after training:
   ```
   hf upload edereynal/financial_prediction \
       /workspace/data/web_stats_predictor/checkpoint_best/web_stats_model.pt \
       web_stats_predictor/web_stats_model.pt --repo-type dataset
   ```

## Notes

- Single-GPU, no DDP. The encoder is frozen and runs in `torch.no_grad()`,
  so memory footprint is modest.
- Only documents containing the "## Website Statistics" marker are used.
  Wikipedia regularization documents and financial filings without appended
  stats are automatically excluded.
- Optimizer is `AdamW` on the head parameters only, with cosine LR schedule
  and `--warmup-ratio` warmup.
- The head is `Dropout(0.2) → Linear(768, 1)` — under 1K parameters.
- The checkpoint saves only the head weights, optimizer, and scheduler
  (not the encoder, which is loaded separately from the T5 checkpoint).
- `--val_ratio` must match the value used by other pipelines (default `0.1`)
  to get the same train/val split.
