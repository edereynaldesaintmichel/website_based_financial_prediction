# Financial Growth Prediction from Unstructured Data

(Failing at) Predicting 5-year revenue growth of companies from unstructured data — full-text financial filings (SEC 10-K, UK Companies House) and website statistics — using a multi-stage NLP pipeline built on a numerically-augmented ModernBERT.

Spent 9 months trying to solve an unsolvable problem. It's been a lot of fun nonetheless, and I've learned a lot.

## Results

| Stage | Metric | Status |
|-------|--------|--------|
| Number-aware MLM | Text loss 0.86→0.5, number loss ~0.83 (floor ~0.5) | Success |
| T5-style CLS training | Participation 128/768, low reconstruction loss, good entropy (~ 0 average cosine sim) | Success |
| Document aggregation (LeJEPA) | MSE 0.05, participation ~56, good entropy (~ 0 average cosine sim) | Success |
| Growth prediction (in-distribution) | r=0.18, 28% MSE reduction vs. mean baseline | Partial |
| Growth prediction (walk-forward) | No generalization to unseen periods | Failed |

The final walk-forward failure suggests that company-level growth rates are dominated by macroeconomic regime shifts (2018–2021 vs. 2021–2025 growth are uncorrelated across companies), rather than stable "company quality" signals extractable from filings.

A lot more data is needed to confirm these findings across periods.

## Architecture

```
Raw financial filings (HTML)
        │
        ▼
┌─────────────────────────────────┐
│  Preprocessing                  │  ← HTML cleaning, number tagging,
│  SEC: custom JS sanitization    │     OCR for Companies House filings
│  CH: GLM-OCR (RTX 5090)        │     (HTML too broken to parse)
└───────────────┬─────────────────┘
                │ clean markdown with tagged numbers
                ▼
┌─────────────────────────────────┐
│  FinancialModernBert (MLM)      │  ← Number encoder + magnitude head
│  Vocab: ModernBERT + table      │     added on top of ModernBERT-base
│  tokens + <number> tags         │
└───────────────┬─────────────────┘
                │ chunk-level CLS embeddings
                ▼
┌─────────────────────────────────┐
│  T5-style Encoder-Decoder       │  ← Expanded-memory cross-attention
│  + Supervised Contrastive Loss  │     (64 independent linear projections
│                                 │      of CLS per layer)
└───────────────┬─────────────────┘
                │ trained CLS embeddings
                ▼
┌─────────────────────────────────┐
│  CLS Aggregator (LeJEPA)        │  ← 6-layer transformer with RoPE
│  Multi-view self-supervised     │     Mean-pool → document embedding
└───────────────┬─────────────────┘
                │ document-level embedding (768d)
                ▼
┌─────────────────────────────────┐
│  Linear Regression Head         │  → 5-year growth rate
└─────────────────────────────────┘
```

## Key Technical Contributions

### Numerically-Augmented ModernBERT (`financial_bert.py`)

- **Number encoding:** Numbers in text are tagged and converted to log-magnitude (base 10, range [-12, +12]), mapped to 128 discrete bins. Each bin has its own learned embedding vector; the final number embedding is a linear interpolation between the two nearest bin embeddings (weighted by fractional bin position).
- **Number head:** Predicts magnitude via gated projection with soft-label cross-entropy loss (see [loss floor note](#number-loss-floor)).
- **Table-aware tokenization:** Parses HTML tables into grid structure with tab/newline delimiters. Handles colspan/rowspan. Validated that standard RoPE encodes tabular structure without additional 2D positional embeddings.
- **Pre-Validated on synthetic arithmetic:** The number encoder/head achieves predictions within 10% error after 30 minutes of L4 training on a synthetic dataset (add/subtract/multiply/divide).

### T5-style CLS Training (`t5_style_training_pipeline/`)

- **Expanded-memory cross-attention:** The CLS embedding (768d) is expanded to 64 independent full-rank memory slots per decoder layer, allowing the decoder to attend to different projections of the document representation at each position.
- **Frequency bias mitigation:** Aggressive decoder masking leads to over-encoding of high-frequency information (analogous to pixel-level noise retaining low-frequency content in images). Mitigated with supervised contrastive loss: positives = chunks from same document, negatives = chunks from different documents.
- **Efficient batching:** Dynamic batching ensures sufficient same-document positives for contrastive loss while minimizing padding waste.

### Document Aggregation (`cls_aggregator_training_pipeline/`)

- **LeJEPA objective:** Two independent random masks per document; MSE between mean-pooled outputs enforces view consistency. SIGReg regularization prevents representation collapse.
- **Architecture:** 6-layer transformer, 16 heads, SwiGLU FFN, Flash Attention via SDPA. Learnable mask token. No [CLS] token — uses mean pooling over valid positions.

## Project Structure

```
├── financial_bert.py                  # Core model: ModernBERT + number encoder/head
├── mlm_training_pipeline/             # Stage 1: MLM fine-tuning
│   ├── prepare_dataset.py             #   Multiprocess tokenization → documents.pt
│   └── train_mlm_full.py             #   Dynamic chunking, token-budget batching
├── t5_style_training_pipeline/        # Stage 2: CLS embedding training
│   ├── decoder.py                     #   Expanded-memory cross-attention decoder
│   └── train.py                       #   T5 training + SupCon loss
├── cls_aggregator_training_pipeline/  # Stage 3: Document-level aggregation
│   ├── aggregator.py                  #   Transformer aggregator architecture
│   ├── train.py                       #   LeJEPA training loop (multi-GPU)
│   └── muon.py                        #   Muon optimizer
├── final_training_pipeline/           # Stage 4: Growth prediction
│   ├── model.py                       #   GrowthPredictor (aggregator + linear head)
│   ├── train.py                       #   Training on pre-cached embeddings
│   ├── walk_forward_eval.py           #   Out-of-sample temporal evaluation
│   ├── train_web_stats.py             #   Website-stats-only baseline
│   └── walk_forward_eval_web_stats.py #   Walk-forward for web stats model
├── website_stats_mlp/                 # Baseline: MLP on 53 numeric website features
├── common_crawl_pipeline/             # Data: HTML fetch + website stats extraction
├── SEC_pipeline/                      # Data: SEC 10-K filings (US public companies)
├── companies_house_pipeline/          # Data: UK Companies House filings
├── chunk_utils.py                     # Shared: table-aware chunking utilities
├── split_utils.py                     # Shared: MD5-based deterministic train/val split
└── tests/                             # Unit and integration tests
```

## Data

- **US public companies:** SEC 10-K annual filings (EDGAR), with growth rates computed from market data. The raw HTML is heavily sanitized using custom JavaScript (table normalization, boilerplate removal, structural cleanup).
- **UK private companies:** Companies House full-text filings, with growth rates from reported financials. The HTML from Companies House is fucked beyond reasonable repair, so all filings were OCR'd using GLM-OCR on an RTX 5090.
- **Website statistics:** 53 features per domain (DOM depth, table count, script size, meta tags, etc.) extracted from Common Crawl/Wayback Machine snapshots close to the filing dates.
- **Wikipedia:** Used as a regularization corpus during MLM training to prevent catastrophic forgetting.

## Negative Results & Lessons Learned

1. **2D positional encodings for tables don't help.** Tested 2D RoPE with interleaved rotation pairs: a sub-90° angle between the x-axis and y-axis rotation frequencies, making cell positions form a parallelogram rather than a rectangle from the model's perspective. This was designed to mimic human reading order (left-to-right, top-to-bottom) while minimizing the amount of re-training needed. Also tested learned positional encodings injected right before attention. Neither outperformed standard RoPE with tab/newline delimiters.

2. **Walk-forward validation fails.** In-distribution correlation (r=0.18) does not transfer across time periods. Company growth rates between 2018–2021 and 2021–2025 are uncorrelated, suggesting no stable "company quality" signal exists that transcends macroeconomic regimes.

3. **Frequency bias in encoder-decoder training.** When the decoder sees heavily-masked input, the encoder only needs to encode what the decoder can't infer from context — which biases toward high-frequency detail. Contrastive loss is a necessary corrective.

## Number Loss Floor

The number head uses a smooth cross-entropy loss where targets are distributed across two adjacent bins (linear interpolation). For a number at fractional bin position `p + α` (where `p` is the integer bin and `0 ≤ α ≤ 1`):

```
target = (1-α) · one_hot(p) + α · one_hot(p+1)
```

Even with a perfect prediction, the loss is:

```
L = -(1-α)·log(1-α) - α·log(α)
```

This is the binary entropy H(α), which is zero only when α=0 (number lands exactly on a bin). For uniformly distributed fractional positions, the expected floor is `E[H(α)] ≈ 0.5 nats`. The observed ~0.83 indicates the model is close to but not yet at the theoretical optimum.

## Setup

```bash
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

Training was performed on Vast.ai across B200, H100, RTX 6000 Pro Blackwell, and RTX 5090 GPUs (~$300 total compute). Preliminary number encoder validation used an L4.