# Remote Deployment — CLS-vs-Structured Probe (SEC financials)

Probes how much of a company's structured financials is recoverable from the
CLS embedding of a model that *reads the financials as a table*. Each row of
`flat_data.pt` (≈335k company-years × 101 fields) is rendered as an HTML table
of (field name, value) pairs — field names humanised from CamelCase
(`costOfRevenue` → "Cost of Revenue") — then encoded. We fit Ridge + MLP from
the CLS embedding to PCA(structured financials) and report R² / correlation.

Two variants share the rendering/loading code in
`final_training_pipeline/sec_table_data.py`:

- **`cls_vs_structured.py`** — FinancialBERT (T5-style) encoder. Values are
  wrapped in `<number>…</number>` so the number-aware tokenizer encodes them as
  log-magnitude number tokens (sign emitted as a leading `-` text token).
  Requires the T5 encoder checkpoint on the node.
- **`cls_vs_structured_vanilla.py`** — off-the-shelf ModernBERT. Values written
  in US notation (`1,200` for 1.2e3) as plain text. No checkpoint needed.

## Prerequisites

- `HF_TOKEN` with **write** access to the `edereynal/financial_prediction`
  dataset. Used to pull `flat_data.pt` and the T5 encoder checkpoint, and to
  upload the trained MLP at the end of the run (see step 7 / Notes). Read-only
  is enough if you pass `--no-upload`.

## Steps

1. **Connect** via SSH (details provided per-session).

2. **Clone the repo** on the remote:

   ```
   cd /workspace && git clone https://github.com/edereynaldesaintmichel/website_based_financial_prediction.git
   ```

3. **Rsync the setup script** from your local checkout. `setup_cls_vs_structured.sh`
   is **gitignored** (it embeds `HF_TOKEN`), so it is *not* part of the clone —
   copy it over explicitly:

   ```
   # from your local machine (adjust host/port to the per-session SSH details)
   rsync -avP -e "ssh -p <port>" \
       final_training_pipeline/setup_cls_vs_structured.sh \
       root@<host>:/workspace/website_based_financial_prediction/final_training_pipeline/
   ```

4. **Run setup** on the remote — installs deps and downloads the artifacts:

   ```
   cd /workspace/website_based_financial_prediction
   bash final_training_pipeline/setup_cls_vs_structured.sh
   ```

   Populates:
   - `/workspace/data/flat_data.pt` (SEC financial fundamentals, 334724 × 101)
   - `/workspace/data/t5_cls/full_model.pt` (T5-style encoder weights; FinancialBERT variant only)

5. **Check GPUs:**
   ```
   nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
   ```

6. **Token budgets:**
   - Both scripts encode every selected row through a frozen model in
     `torch.no_grad()`; memory is dominated by the encoder forward pass on
     padded table sequences.
   - `--token-budget`: max total padded tokens per batch.
     FinancialBERT tables tokenize to ~900 tokens; vanilla (US-text numbers)
     to ~2.3k tokens — so the vanilla run packs fewer rows per batch.
   - Starting points:
     - **192 GB B200**: `--token-budget 32768`
     - **32 GB 5090**:  `--token-budget 8192`
   - If OOM, halve `--token-budget`.
   - `--max-samples N` caps how many rows are used (default: all ≈335k). Use a
     small value (e.g. `--max-samples 5000`) for a quick sanity run; encoding
     all 335k rows is the bottleneck.

7. **Run commands** (user runs in their SSH session — do NOT run yourself).
   All commands assume `source /venv/main/bin/activate` has been run.

   **FinancialBERT (number-aware) variant:**
   ```
   cd /workspace/website_based_financial_prediction && python \
       -m final_training_pipeline.cls_vs_structured \
       --data /workspace/data/flat_data.pt \
       --encoder-checkpoint /workspace/data/t5_cls/full_model.pt \
       --token-budget 32768
   ```

   **Vanilla ModernBERT variant:**
   ```
   cd /workspace/website_based_financial_prediction && python \
       -m final_training_pipeline.cls_vs_structured_vanilla \
       --data /workspace/data/flat_data.pt \
       --token-budget 32768
   ```

## Notes

- Single-GPU, no DDP. Both encoders are frozen / off-the-shelf and run in
  `torch.no_grad()`.
- **CLS embedding cache.** Encoding ≈335k tables is the run's bottleneck, so the
  CLS embeddings are cached full-N (indexed by original row index) at
  `--cls-cache` (default `checkpoints/cls_cache_financialbert.pt`) and mirrored
  to the HF dataset repo at `--cls-cache-hf-path` (default
  `cls/cls_cache_financialbert.pt`). On startup the cache is loaded
  local→HF; only rows still missing are encoded, then the extended cache is
  written back and re-uploaded. A fingerprint (encoder checkpoint name + size,
  `max_length`, row count) ties the cache to what produced it — any mismatch
  forces a clean recompute. So the first full run pays the encoding cost once;
  later runs (e.g. PCA/MLP-hyperparameter sweeps) load embeddings in seconds.
  Pass `--no-cls-cache` to disable, or `--no-upload` to keep the cache local
  only. The HF cache needs the same write-access `HF_TOKEN` as the MLP upload.
- Results (R² / correlation per PCA component) are printed to stdout; capture
  the log if you want to keep them.
- At the end of each run the best MLP is saved locally and uploaded to the HF
  dataset repo. The bundle holds the MLP `state_dict` + config plus everything
  needed to turn its output back into real financials (PCA basis and per-feature
  mean/std), `feature_names`, and `metrics`. Destinations:
  - FinancialBERT → `mlp/cls_to_structured_financialbert.pt`
  - vanilla ModernBERT → `mlp/cls_to_structured_vanilla.pt`

  Override with `--save-path` (local) / `--hf-repo-path` (in-repo), or skip the
  upload with `--no-upload` (still writes the local file). Upload failures are
  non-fatal — the local file is kept either way.
- Train/val split is a deterministic seeded permutation over row indices
  (`split_indices`, seed 42), so both variants and repeated runs see the same
  split. Tune with `--val-ratio` (default `0.1`).
- The regression target is the 99 numeric financial fields; `calendarYear` and
  `reportedCurrency` are rendered into the table for context but excluded from
  the target. NaN values are mapped to 0.
- The MLP trains for 10k full-batch epochs (hardcoded in each `main`); this is
  cheap relative to the encoding pass.
