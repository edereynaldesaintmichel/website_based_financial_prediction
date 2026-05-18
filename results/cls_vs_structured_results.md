# CLS Embedding vs Structured Web Stats

How much structured website information does the frozen encoder capture in its CLS token?

We extract the "## Website Statistics" section from each document, encode it through the frozen encoder, and fit an MLP from the 768-dim CLS embedding to PCA'd structured web-stats vectors (51 features -> ~28 PCA components at 90% variance explained).

## Setup

- **Encoder**: T5-style frozen encoder (189.7M params, ModernBERT-base backbone with number embeddings)
- **Data**: ~3,600 matched train / ~400 val documents (deterministic MD5-hash split)
- **Target**: 51 structured web-stats features (element counts, DOM depth, byte sizes, etc.), PCA'd to ~28 components
- **MLP training**: Full-batch, AdamW with cosine LR schedule, MSE loss

## Key Finding: Index-Scrambling Bug

The original `encode_dataset` function sorted chunks by sequence length for GPU packing but returned embeddings in sorted order, not original order. This scrambled the CLS-to-structured alignment, producing R² ~ -0.22 (random). Fixing the index tracking immediately gave R² ~ 0.59.

## Architecture Search

### Round 1: Broad exploration (4k epochs, patience=300)

| Config | R² | Corr | Params | Val Loss |
|--------|-----|------|--------|----------|
| MLP [256] drop=0.1 lr=1e-3 | 0.5113 | 0.5113 | 205K | 0.6537 |
| MLP [512] drop=0.1 lr=1e-3 | 0.5151 | 0.5212 | 409K | 0.6486 |
| MLP [256->128] drop=0.1 lr=5e-4 | 0.5307 | 0.5622 | 234K | 0.6277 |
| **MLP [512->256] drop=0.1 lr=5e-4** | **0.5707** | **0.5946** | **534K** | **0.5743** |
| MLP [256->128->64] drop=0.1 lr=5e-4 | 0.5544 | 0.5698 | 241K | 0.5961 |
| MLP [512->256->128] drop=0.1 lr=5e-4 | 0.5592 | 0.5770 | 563K | 0.5896 |
| MLP [128->64->32] drop=0.05 lr=5e-4 | 0.4824 | 0.4822 | 110K | 0.6924 |
| MLP [128->128->64->32] drop=0.05 lr=5e-4 | 0.5158 | 0.5116 | 127K | 0.6477 |
| MLP [256->128->64->32] drop=0.05 lr=3e-4 | 0.5004 | 0.4930 | 242K | 0.6683 |
| MLP [64->32->32] drop=0.1 lr=5e-4 | 0.4904 | 0.4672 | 54K | 0.6817 |
| MLP [512->64->512] drop=0.1 lr=5e-4 | 0.5515 | 0.5723 | 476K | 0.6000 |
| MLP [256->32->256] drop=0.05 lr=5e-4 | 0.5062 | 0.5254 | 222K | 0.6605 |

**Lesson**: Width >> depth. 2-layer networks dominate. [512->256] is the clear winner.

### Round 3: Fine-tuning around [1024->512] (4k epochs, patience=300)

| Config | R² | Corr | Params | Val Loss |
|--------|-----|------|--------|----------|
| drop=0.0 | 0.4881 | 0.4857 | 1.33M | 0.6847 |
| drop=0.05 | 0.5741 | 0.5925 | 1.33M | 0.5698 |
| drop=0.1 lr=1e-3 | 0.5785 | 0.5991 | 1.33M | 0.5638 |
| drop=0.1 lr=3e-4 | 0.5746 | 0.5944 | 1.33M | 0.5691 |
| drop=0.1 lr=1e-4 | 0.5651 | 0.5849 | 1.33M | 0.5818 |
| **drop=0.15** | **0.5902** | **0.6144** | **1.33M** | **0.5481** |
| drop=0.2 | 0.5866 | 0.6091 | 1.33M | 0.5531 |
| **drop=0.3** | **0.5904** | **0.6154** | **1.33M** | **0.5480** |
| [2048->1024] drop=0.1 | 0.5880 | 0.6118 | 3.71M | 0.5512 |
| [1024->1024] drop=0.1 | 0.5883 | 0.6091 | 1.87M | 0.5507 |
| drop=0.1 noBN | 0.5684 | 0.5937 | 1.33M | 0.5774 |
| drop=0.0 noBN | 0.4872 | 0.4819 | 1.33M | 0.6860 |

**Lessons**:
- **Dropout 0.1-0.3** all equivalent (~0.59 R²); 0.0 catastrophically overfits
- **LR 5e-4** optimal; 1e-3 slightly worse, 1e-4 too slow
- **BatchNorm** helps modestly (+0.02 R²)
- **Scaling beyond 1.3M params** shows no improvement (3.7M [2048->1024] = same R²)

## Final Runs: 10k Epochs, No Early Stopping

Best config with full cosine schedule (10,000 epochs):

| Config | R² | Corr | Params | Val Loss | Best Epoch |
|--------|-----|------|--------|----------|------------|
| **FinancialBERT [1024->512]** | **0.5976** | **0.6270** | **1.33M** | **0.5383** | **5921** |
| FinancialBERT [512->256] | 0.5805 | 0.6025 | 534K | 0.5612 | 6409 |
| Vanilla ModernBERT [1024->512] | 0.4693 | 0.5004 | 1.33M | 0.7099 | 4288 |

Longer training squeezed out ~0.7 more R² points vs early stopping (0.5904 -> 0.5976).

## FinancialBERT vs Vanilla ModernBERT

The vanilla baseline uses the same ModernBERT-base weights without fine-tuning or number embeddings. FinancialBERT-tokenized chunks are converted to plain text by removing table markers (`[unused0]`/`[unused1]`) and converting log-magnitude numbers back to comma-formatted integers.

### Per-Component Analysis

| Metric | Vanilla | FinancialBERT | Gap | % Change |
|--------|---------|---------------|-----|----------|
| Val Loss | 0.7099 | 0.5383 | -0.172 | -24.2% |
| Overall R² | 0.4693 | 0.5976 | +0.128 | +27.3% |
| Mean per-comp R² | 0.2639 | 0.4095 | +0.146 | +55.2% |
| Median per-comp R² | 0.2092 | 0.3678 | +0.159 | +75.8% |
| Min per-comp R² | 0.0543 | 0.0270 | -0.027 | -50.3% |
| Max per-comp R² | 0.8949 | 0.9447 | +0.050 | +5.6% |
| Mean per-comp corr | 0.5004 | 0.6270 | +0.127 | +25.3% |
| Median per-comp corr | 0.4651 | 0.6182 | +0.153 | +32.9% |

Both models capture the dominant PCA components well (max R² ~ 0.89-0.94). The fine-tuning advantage is strongest in the **middle of the distribution** (median R²: 0.21 -> 0.37) — subtler structural patterns that vanilla ModernBERT can barely see but the number embedder and domain training help capture.

## Conclusions

1. The frozen FinancialBERT CLS embedding captures **~60% of variance** in structured web stats (R² = 0.60).
2. Vanilla ModernBERT still captures **~47%** — pretrained representations already encode substantial structural information from raw text.
3. The fine-tuning lift is **+13 R² points**, driven primarily by better encoding of mid-importance structural features.
4. The information ceiling is real: no architecture, regularization, or training duration breaks through R² ~ 0.60.
5. Width matters more than depth for this probe; [1024->512] with BatchNorm and moderate dropout is optimal.
