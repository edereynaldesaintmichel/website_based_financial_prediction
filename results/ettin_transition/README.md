# SEC pretraining after update 130,000

The checkpoint at 130,000 is the dividing line. The old 512-token training and historical validation results end there. All subsequent updates and paired validation passes use only 2,048 and 7,999 positions, including the two boundary markers.

## Training

- Use batches of eight passages at 2,048 or two at 7,999. After the switch, 9.94% of content tokens have the longer context. Each passage comes from one filing.
- Recover the exact first 130,000 batches by replaying the original deterministic sampler. Reserve outstanding 7,999-token windows and cover gaps from the first unseen position. Move the last window back to the end of the filing when necessary. Overlap is unavoidable because much of the previous reading was scattered across documents.
- Keep the through-2015 pool, then train in order from 2016 to 2024. Each later year uses 25% earlier material, excluding all validation and test companies across all years. The 256 test companies remain reserved.
- Across the entire run, 14,739,287,858 distinct content tokens are covered. The 3,464 reports shorter than 2,048 positions have 4,256,372 remaining tokens omitted. Including overlap and replay gives 18,104,099,564 content tokens in 1,108,981 updates. The old plan had 1,014,588 updates. The cosine decay follows the revised horizon and the peak rates stay unchanged.
- Restore weights, EMA, optimizer, FP8 state and CUDA RNG. Use the same FP8 implementation with seven retained final encoder segments, MuonH without BiRes, and the same AdamW rates for body and numeric parameters. The seed and global update index determine the CPU target selection.

## Which numbers are hidden

Use up to 24 tokens on each side, preserving table separators. Numbers that look like dates or references remain visible as context. Reassign only their candidate prediction slots. Give likely quantities twice the replacement weight of ambiguous numbers, with a limit on additional selections once 30% of eligible numbers in a passage have been selected. Fill remaining gaps with text. Leave genuinely unfillable slots inactive. The two loss terms still have equal weights.

A fresh check sampled one numeric tag from each of 400 distinct training filings outside both earlier reviews. Manual labels were assigned before running the classifier on this sample. It skipped 114 of 125 dates and 54 of 80 references. It retained all 185 financial or operating quantities and all ten other numbers. Of the 185 quantities, 89 received the higher replacement weight. These are sample counts. Some dates and references still get through.

## Validation

Use one fixed contiguous passage per eligible development company, 123 filed in 2025 and 120 in 2026. Thirteen other reports were too short for the paired comparison. Each 2,048-position input is the middle of its 7,999-position counterpart. Mask exactly the same targets in both. Also mask about 15% of the additional surrounding content, scoring only the shared positions. All scored targets are hidden during validation, while training retains the original 80/10/10 corruption.

Each length scores 71,570 text targets and 3,031 numeric targets. The quantity column covers 1,301 of those numeric targets with clear financial or operating cues. The combined score is mean text cross-entropy plus mean smoothed numeric cross-entropy. The quantity column is diagnostic and adds nothing to the combined score.

The initial EMA evaluation runs immediately after restoring the checkpoint, before the first new update. The recurring evaluation uses the same inputs and masks every 1,000 updates and at annual boundaries. Compare each length to its own baseline. The earlier historical series used different companies, dates, masks and context lengths.

## Host files and reproduction

On the 5090, run `~/loss` to see both lengths, `~/loss --history` for paired validation history or `~/loss --health` for numerical diagnostics. The previous dashboard is `~/loss-fp8`.

- The original checkpoint stays at `runs/ettin_fp8/resume.pt`. The new run lives in `runs/ettin_context130`. Its first recovery file is a hard link to the original, replaced atomically at the next save. The baseline is in `baseline.json` and all metrics are in `training.jsonl`.
- The host uses the isolated package in `transition130/code`. The dispatcher checks the previous trainer's identity and GPU lock, waits for a complete save, then starts the new process. The prior trainer is the fallback for a failed startup.
- Required private inputs are the corrected manifest and shards, the original 512-company split, the matching packed cache, the donor weights, the original plan and the recovery checkpoint. No raw passages, weights, or market data are committed here.

To regenerate the CPU inputs in a separate working directory containing those inputs and this code, use the same NumPy, tokenizer and PyTorch versions as the training environment. The lookup uses the ModernBERT-base tokenizer from revision `8949b909ec900327062f0ebf497f51aef5e6f0c8`. Keep the validated files fixed after launch.

```bash
python -m results.ettin_transition.vocabulary /path/to/tokenizer.json
python -m mlm_training_pipeline.annual_windows
python -m mlm_training_pipeline.annual_validation
python -m mlm_training_pipeline.annual_focus
python -m results.ettin_transition.check
python -m results.ettin_transition.unseen
python -m results.ettin_transition.score
```

The last two commands regenerate the blind draw and check its checksum against the labels. The input text and the vocabulary lookup stay local. The preflight and data checks use only the CPU. Training requires the explicit `--execute` flag and a valid recovery checkpoint.

## Optional 2,048-token attention test

The host marker `transition130/test_kernel` enables a one-time test on the 5090. It scores the checkpoint EMA on the paired validation panel, then collects query, key and value tensors from a separate training example. The test subprocess has up to 52 seconds. The temporary sample is deleted as soon as it returns. The candidate changes only the backward pass of local attention at 2,048 positions. Both synthetic and real model inputs must pass the numerical, memory and timing checks in `results/ettin_kernel130/bench.py`. Gradient rounding may differ from PyTorch.

The result is saved in the run directory as `kernel.json`. The trainer uses the existing FlashAttention implementation on rejection and also if no test was requested. The ordinary baseline runs after restoring every buffer and before training. Compare it with `before_kernel.json` for an additional consistency check. The first 1,000 updates after migration record CUDA timing per length. These timings cover the optimizer preparation and training graph only. Use the overall positions per second for the training loop including data loading.

## Measurements at step 130,000

On the RTX 5090 the [pre-benchmark scores](before_kernel.json) matched the [restored EMA baseline](baseline.json) exactly, including every target count.

| Context | Text | Numeric | Combined | Likely quantities only |
|---:|---:|---:|---:|---:|
| 2,048 | 0.44149 | 1.25152 | 1.69301 | 1.40785 |
| 7,999 | 0.40690 | 1.19357 | 1.60047 | 1.33224 |

The same model scored 0.09254 lower with the longer view. The two lengths test access to context at evaluation time. Isolating the benefit of changing the training recipe would require an unchanged control run.

The [guarded benchmark](kernel.json) measured 710.34 µs for the reference and 527.39 µs for the candidate per local attention backward call on real EMA inputs with random output gradients. The candidate won nine of nine timed rounds on both real and synthetic inputs. The incremental peak allocation fell from 281.75 to 169.75 MiB. Forward values matched exactly. The largest relative L2 error over the three gradients on the real input was 0.0000466. The 25.8% time reduction applies only to this operation.
