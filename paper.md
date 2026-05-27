# FinancialBERT: Numeracy-Aware Embeddings for Quantitative Extraction from Financial Filings

**Eloi de Reynal**

*Technical report summarizing a longer project write-up. Full details, code walkthrough, and failed experiments: [blog post](https://www.eloidereynal.com/p/i-spent-1-year-trying-to-predict).*

## Abstract

We present FinancialBERT, a 150M-parameter encoder model that produces embeddings capturing both semantic and numerical content from financial filings. Standard text embedding models treat numbers as discrete tokens, destroying magnitude information — BGE-base-v1.5 assigns nearly identical embeddings to "$1 billion revenue" and "$100 billion revenue". We address this with (1) a log-magnitude number encoding that replaces subword tokenization for numbers, (2) an autoencoder-based unsupervised training objective for CLS embeddings that avoids the need for curated positive pairs, and (3) a contrastive regularization term that corrects the high-frequency bias inherent to masked autoencoding. A frozen CLS embedding from a single filing section can recover 60% of the variance in a structured feature vector extracted from the same section (R²=0.60 vs. 0.47 for vanilla ModernBERT) — quantitative information survives the encoding without task-specific fine-tuning. On supporting benchmarks, FinancialBERT passes 83% of numerical ordering tests (vs. 58% for BGE-base) and achieves 72% recall@1 on financial retrieval (vs. 15% for ModernBERT), making it the only tested model with adequate performance on both. Total compute cost was ~$400. Model weights and dataset are publicly available.

## 1. Introduction

Financial filings — SEC 10-Ks, UK Companies House accounts — are the primary public record of a company's operations. They are also deeply numerical: revenue figures, margin percentages, debt maturity schedules, headcount. A useful embedding model must handle both natural language and numbers.

Current text embedding models do not. They inherit subword tokenizers that break numbers nonsensically: `1000` becomes `['100', '0']` while `999` becomes `['999']`. The cross-entropy training objective rewards exact token prediction, not numerical proximity. Even strong embedding models — BGE, E5, GTE — produce representations where `$9,234` and `$9,235` are no more similar than `$9,234` and `$9,334`.

This report describes a model that jointly captures financial language and financial numbers, trained unsupervised on real filings, with a total compute budget under $500.

Our contributions:

1. **A log-magnitude number encoding** that replaces subword tokenization for numbers, with interpolated bin embeddings and a smooth cross-entropy prediction head.
2. **An autoencoder-based CLS training objective** that produces good sequence embeddings without requiring curated positive pairs, along with an analysis of its frequency bias and a contrastive correction.
3. **Evaluation** showing that FinancialBERT is the only tested model that performs well on both numerical ordering and semantic retrieval tasks, along with a structured extraction probe demonstrating that frozen CLS embeddings capture 60% of quantitative information.

## 2. Number Encoding

### 2.1 The Problem

Financial numbers span many orders of magnitude — from 0.1% margins to $400B revenues. What matters is almost always relative error, not absolute error: the difference between $416.161B and $416.162B in revenue is negligible, but the difference between 0% and 10% EBITDA margin is not.

Standard tokenizers are blind to this structure. They break numbers into subword tokens with no magnitude semantics, and cross-entropy loss penalizes near-miss predictions identically to wildly wrong ones.

### 2.2 Log-Magnitude Bin Embeddings

We encode numbers on a logarithmic scale, spanning a 24-OOM window from 10⁻¹² to 10¹². This range is partitioned into 128 uniform bins in log-space (plus one reserved mask bin for MLM training).

**Embedder.** Each bin maps to a learned 768-dimensional vector via a standard embedding table. Since nearly all numbers fall between two bins, the input embedding is a linear interpolation of the two nearest bin embeddings, weighted by proximity:

$$e(x) = w_\text{lo} \cdot E[b_\text{lo}] + w_\text{hi} \cdot E[b_\text{hi}]$$

where $b_\text{lo}, b_\text{hi}$ are the floor and ceiling bin indices for $\log_{10}|x|$, and $w_\text{lo} + w_\text{hi} = 1$.

This adds 98K parameters (128 × 768) with negligible compute cost. Sign is not encoded — the model infers sign from surrounding text tokens ('-', '(', ')'), matching how financial tables are typically read.

**Prediction head.** A gated MLP (SiLU gate × linear value → LayerNorm → linear projection to 128 bins) predicts magnitude bin logits. Training uses smooth cross-entropy over the two nearest bins, rewarding proximity rather than exact bin prediction.

### 2.3 Integration with ModernBERT

Numbers in the input text are wrapped in `<number>...</number>` tags during preprocessing. The tokenizer replaces number tokens with a placeholder; the forward pass substitutes the standard text embedding with the interpolated magnitude embedding at those positions. The rest of the transformer architecture is unchanged.

The backbone is ModernBERT-base (155M parameters): 8,192-token context via Flash Attention and local attention layers, RoPE position encoding, trained on trillions of tokens.

### 2.4 Validation on Synthetic Numeracy

To validate that the encoding is learnable, we fine-tuned on a synthetic arithmetic dataset: natural-language problems ("16 plus 24 gives [MASK]", "1,234,345 divided by 567 gives [MASK]") over numbers ranging from 10⁻⁴ to 10⁶. The model reached ~10% MRE after 30 GPU-minutes on an L4, confirming that the transformer can learn numerical reasoning through this encoding.

## 3. Data

### 3.1 Sources

- **SEC 10-K filings (2018):** All annual filings for the year, HTML-sanitized. Tables were parsed via headless Chromium with custom JS injection to handle colspan/rowspan attributes. Non-table sections were extracted via `element.textContent`.
- **UK Companies House accounts (2018):** All AA accounts for 50+ employee companies. The source HTML uses absolute positioning and is not directly parseable; we converted HTML → PDF → OCR → Markdown using GLM-OCR on vLLM with an RTX 5090.
- **Wikipedia (regularization):** 100M tokens of English Wikipedia to prevent catastrophic forgetting during domain fine-tuning.
- **Website statistics:** For companies with an archived website (via CommonCrawl / Wayback Machine circa 2018), we appended web-analytics statistics — DOM structure metrics, text-to-HTML ratios, page counts — to the filing text.

Total dataset size: **316M tokens**. Published on HuggingFace.

### 3.2 Sanitization Details

**Website pages:** Redundant headers/footers were removed by diffing each page against the landing page. Boilerplate pages (privacy, cookies, sitemaps) were regex-filtered. Information density was assessed by comparing each page's gzip compression ratio to a baseline curve built from Wikipedia articles at the same text length — pages significantly more compressible than Wikipedia at that length were filtered out.

**All numbers** were wrapped in `<number>...</number>` tags for the custom tokenizer. Tables were delimited with special tokens marking cell and row boundaries.

## 4. MLM Pre-Training

The model was full-fine-tuned on the 316M token dataset with a standard MLM objective (15% masking rate, 80/10/10 corruption strategy) plus the number prediction head. LoRA and staged freezing were tested; full fine-tuning with Wikipedia regularization gave strictly better results.

Training took ~2 hours on an RTX 6000. The model's text loss improved from ModernBERT's 0.65 to 0.50, and the number prediction loss reached 0.85 (with a theoretical floor of ~0.5 due to the smooth label entropy from bin interpolation).

Model weights are published on HuggingFace.

## 5. CLS Embedding Training

### 5.1 Motivation

After MLM pre-training, the model's hidden states contain token-prediction-specific information irrelevant for sequence representation, and transformers tend to collapse the effective dimensionality of their outputs. A fine-tuning step is needed to produce CLS embeddings that are both informative about the sequence and discriminative across sequences.

The standard approach is supervised contrastive learning on curated positive pairs. We use an unsupervised alternative to avoid imposing assumptions about relevance.

### 5.2 JEPA (Failed)

We first tried JEPA: the model receives augmented versions of the same text (different dropout masks, different chunk boundaries) and is trained to produce similar embeddings, with a SIGReg term to prevent collapse.

JEPA trained well by its own metrics (low MSE, acceptable SIGReg, participation ratio ≥128) but failed on downstream benchmarks. The likely cause is the discontinuity between "very close" positive pairs (augmentations of the same chunk) and "vaguely related" pairs (different chunks from the same document). Unlike image crops, which share a subject, different text chunks from the same document may share almost nothing locally.

### 5.3 Autoencoder

The architecture is an encoder-decoder where:
- The **encoder** (FinancialBERT) encodes an unmasked chunk, producing a CLS embedding.
- The **decoder** receives the CLS embedding and a heavily masked version of the same chunk (mask rate sampled uniformly from 15–85%), and must reconstruct the original.

The CLS token is the only information channel between encoder and decoder. The decoder is bidirectional (not autoregressive), initialized from the encoder weights.

**Decoder conditioning.** A single CLS vector attending to all decoder positions yields `softmax(single_score) = 1` everywhere, rendering cross-attention degenerate. We expand the CLS into 16 memory slots via a learned full-rank projection (768 → 16×768) at each decoder layer. This outperformed all alternatives tested (direct MLP updates, component-wise attention, shared-weight slot projections, lower-rank higher-count slots). The condition numbers of the learned slot transformations are small, suggesting the solution is well-conditioned.

Cross-attention output projections are zero-initialized so the decoder starts as a pure MLM model, gradually learning to use the CLS signal.

### 5.4 The Frequency Bias Problem

The autoencoder objective makes the encoder focus on what the decoder cannot infer from context. Most financial boilerplate ("the company has adopted ASC 606...") is predictable from a few visible tokens, so the encoder has no incentive to encode it.

This is analogous to image denoising: the encoder transmits high-frequency details (textures, edges) because the decoder can reconstruct low-frequency content (sky, grass) from the noisy input alone.

But **low-frequency information matters**: "this is an energy company" vs. "this is a bank" is crucial semantic content that the autoencoder objective alone will not capture.

**Contrastive correction.** A contrastive loss term (λ=0.15, temperature=0.07) uses in-batch positives: 2–3 chunks from the same document per batch form positive pairs. This forces the encoder to represent document-level identity — inherently low-frequency content — because that is what makes same-document chunks similar.

### 5.5 Training Details

- Encoder and decoder initialized from the MLM checkpoint (Section 4)
- Optimizer: AdamW, lr=5e-5, cosine schedule with 6% warmup
- 5 epochs, 4096 tokens/batch, max grad norm 1.0
- Chunk sizes: random in [128, 1024] tokens, table-aware boundaries
- Encoder dropout: 0.1 (also serves as augmentation for contrastive pairs)
- Loss: reconstruction (text CE + number bin loss) + 0.15 × contrastive

### 5.6 Reconstruction Results

At 80% masking: ~66% text token accuracy and near-perfect number reconstruction. Substituting a random CLS token barely affects text accuracy but destroys number accuracy — the CLS carries essentially all numerical information, while the decoder recovers text from context alone.

This suggests that the information content of financial filings is concentrated in the numbers. Most text is low-entropy boilerplate recoverable from a few tokens of context.

## 6. Evaluation

### 6.1 Financial Numeracy Ordering

**Task.** Given three sentences describing the same financial metric at low, medium, and high values (e.g., "$1B revenue", "$15B revenue", "$100B revenue"), check whether the model's embedding distances preserve the ordering: d(low, mid) < d(low, high) AND d(mid, high) < d(low, high).

65 test triplets spanning absolute figures (revenue, assets, capex), ratios (margins, coverage), per-share metrics, and full financial tables.

**Criteria.** HARD: both inequalities hold. SOFT: avg(d(low,mid), d(mid,high)) < d(low,high).

| Model | Params | HARD | SOFT |
|-------|--------|------|------|
| BGE-base-v1.5 | 110M | 25/65 (38%) | 38/65 (58%) |
| ModernBERT-base | 149M | 23/65 (35%) | 32/65 (49%) |
| FinancialBERT-MLM | 150M | 36/65 (55%) | 50/65 (77%) |
| **FinancialBERT (ours)** | **150M** | **34/65 (52%)** | **54/65 (83%)** |
| FinancialBERT-JEPA | 150M | 21/65 (32%) | 32/65 (49%) |

FinancialBERT passes 83% of soft ordering tests vs. 58% for the next best model. The MLM-pretrained checkpoint (before CLS training) already reaches 77% soft — most of the numeracy gain comes from the number encoding itself. BGE-base's inter-example distances are ~0.0003 across all triplets — it simply cannot distinguish numbers at all.

### 6.2 Financial Retrieval

**Task.** 67 financial sentence pairs (query + paraphrase) covering corporate actions, sector-specific KPIs, financial instruments, and macro events. Retrieve the correct paraphrase from all 67 candidates. No fine-tuning for retrieval.

| Model | Recall@1 | MRR | Mean Rank |
|-------|----------|-----|-----------|
| BGE-base-v1.5 | 65/67 (97%) | 0.985 | 1.0 |
| ModernBERT-base | 10/67 (15%) | 0.238 | 18.0 |
| FinancialBERT-MLM | 23/67 (34%) | 0.450 | — |
| **FinancialBERT (ours)** | **48/67 (72%)** | **0.786** | **3.1** |
| FinancialBERT-JEPA | 9/67 (13%) | 0.295 | 13.2 |

BGE-base dominates retrieval, as expected from a model specifically trained with contrastive learning on large-scale paraphrase data. FinancialBERT reaches 72% recall@1 without any retrieval-specific training. The MLM checkpoint sits halfway (34%), confirming that the CLS bottleneck objective is responsible for the retrieval gain.

### 6.3 The Trade-Off That Isn't

The key result is not either benchmark in isolation. It's the joint picture:

| Model | Numeracy (SOFT) | Retrieval (R@1) | Good at both? |
|-------|-----------------|-----------------|---------------|
| BGE-base-v1.5 | 58% | 97% | No — numeracy fails |
| ModernBERT-base | 49% | 15% | No — both fail |
| FinancialBERT-MLM | 77% | 34% | No — retrieval fails |
| **FinancialBERT** | **83%** | **72%** | **Yes** |
| FinancialBERT-JEPA | 49% | 13% | No — both fail |

No other tested model achieves adequate performance on both tasks. BGE-base's embedding distances for numerical triplets are in the 0.0002–0.0006 range regardless of magnitude. FinancialBERT's distances are 10–100× larger and monotonically ordered.

### 6.4 Structured Information Extraction

**Task.** Encode the website statistics section of filings (2 structured tables, 51 features) with the frozen CLS encoder. Train a small MLP probe (1024→512, BatchNorm, GELU, dropout=0.15) to reconstruct a PCA-reduced structured vector (28 components, 90% variance explained) from the 768-dim CLS embedding.

| Model | R² | Mean per-component R² | Median per-component R² |
|-------|----|-----------------------|-------------------------|
| Vanilla ModernBERT | 0.47 | 0.26 | 0.21 |
| **FinancialBERT** | **0.60** | **0.41** | **0.37** |

FinancialBERT's frozen CLS embeddings capture ~54% of the total quantitative information in the structured tables (R²=0.60 × 90% PCA variance). The advantage is largest in the middle of the per-component distribution (median R²: 0.21 → 0.37, +76%), indicating that number encoding and domain training help capture subtler structural patterns.

## 7. Related Work

**Number encoding in transformers.** Several approaches exist for making transformers handle numbers: digit-level tokenization (Nogueira et al., 2021), character-level encoding, and learned magnitude embeddings. xVal (Golkar et al., 2024) proposes a continuous number encoding. Our approach is closest to xVal but uses discrete bins with interpolation, which integrates cleanly with the existing embedding table and allows a smooth cross-entropy training objective.

**Financial NLP.** FinBERT (Yang et al., 2020) fine-tunes BERT for financial sentiment. BloombergGPT (Wu et al., 2023) trains a 50B-parameter model on financial data. Our work differs in targeting quantitative extraction rather than sentiment or generation, and operates at 300× fewer parameters than BloombergGPT.

**Document embedding.** Sentence-BERT (Reimers & Gurevych, 2019) and successors (BGE, E5, GTE) use contrastive learning on curated pairs. EmbeddingGemma (Lee et al., 2025) uses a CLS bottleneck autoencoder — our approach is similar but adds the frequency-bias analysis and contrastive correction, and operates in a domain where numerical content dominates.

**Self-supervised representation learning.** JEPA (Balestriero & LeCun, 2025) learns representations by predicting embeddings of augmented views. In our experiments it was poorly suited to text, where the dependency structure between chunks is weaker than between image crops.

## 8. Limitations

- **Benchmark size.** The benchmarks (65 + 67 examples) are small. They cover the breadth of financial metrics and language, but larger-scale evaluation would strengthen the claims.
- **Retrieval gap.** FinancialBERT's 72% recall@1 vs. BGE's 97% leaves room for improvement. A contrastive fine-tuning step on financial paraphrases would likely close this gap.
- **Single domain.** We evaluate only on financial text. The number encoding is domain-agnostic, but the CLS training was done exclusively on financial data.
- **English only.** All data is from US (SEC) and UK (Companies House) sources.

## 9. Conclusion

FinancialBERT demonstrates that bridging the semantic-numerical gap in text embeddings is feasible at modest cost. A 150M-parameter model, trained on $400 of compute, produces the only embeddings tested that simultaneously capture numerical magnitude and semantic content. The key ingredients are a log-magnitude number encoding with smooth cross-entropy training, and an autoencoder-based CLS objective with contrastive correction for frequency bias.

Frozen CLS embeddings recover 60% of structured quantitative information from unstructured filing sections, without task-specific fine-tuning.

**Reproducibility.** Reproducing these results from the published model and dataset costs <$25 of compute. Model weights, dataset, training code, and benchmarks are publicly available.

- Model: https://huggingface.co/edereynal/financial_bert
- Dataset: https://huggingface.co/datasets/edereynal/financial_prediction
- Code: https://github.com/edereynaldesaintmichel/website_based_financial_prediction

## References

- Balestriero, R. & LeCun, Y. (2025). LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. arXiv:2511.08544.
- Golkar, S. et al. (2024). xVal: A Continuous Number Encoding for Large Language Models. ICLR.
- Lee, J. et al. (2025). Embedding Gemma. arXiv.
- Nogueira, R. et al. (2021). Investigating the Limitations of Transformers with Simple Arithmetic Tasks. arXiv.
- Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.
- Warner, B. et al. (2024). ModernBERT. arXiv.
- Wu, S. et al. (2023). BloombergGPT: A Large Language Model for Finance. arXiv.
- Yang, Y. et al. (2020). FinBERT: A Pretrained Language Model for Financial Communications. arXiv.
