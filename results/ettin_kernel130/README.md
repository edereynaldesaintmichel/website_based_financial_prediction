# 2,048-token local attention backward on SM120

[local2048.py](local2048.py) uses the same Triton kernels as the [512-token path](../../mlm_training_pipeline/fast_local.py) with the token count specialized to 2,048. Each of 7,168 programs owns a tile of 64 positions in one head. All 32 tiles per head use the existing triangular neighbor masks. ATen still performs the forward pass. The candidate avoids the extra query-gradient workspace and atomics of the ordinary backward.

The opt-in `install()` changes dispatch in the current process only. It requires SM120 and limits the new path to tuned, unpadded, bidirectional radius-64 attention on contiguous CUDA BF16 Q/K/V with shape 8×2,048×28×64. Unexpected output or log-sum-exp layouts fall back to the original backward. Standard no-grad forwards, global attention, padded batches and other shapes retain their previous path. There is no optimizer, parameter, recovery format or masking change.

## Checks

```bash
CUDA_VISIBLE_DEVICES='' env/bin/python -B -m unittest -v results.ettin_kernel130.test_local2048
```

Five CPU checks passed. They cover input and fallback dispatch, autograd context, all 7,168 tile offsets and the rejection gates. A CPU emulation executes the original Triton kernel bodies against a dense 2,048-token BF16 reference for one head. This exercises both boundary tiles and every interior tile. It does not verify CUDA compilation or performance.

The following invocation assumes the calling process already holds the exclusive GPU lock. The caller controls the 52-second wall limit and treats a timeout, missing output or nonzero exit as rejection. The internal alarm is set to 45 seconds. No GPU execution occurs without `--execute`.

```bash
timeout --kill-after=1s 52s python -u -m results.ettin_kernel130.bench \
    --execute --sample /path/to/qkv.pt --output /path/to/fresh-result.json
```

The benchmark always runs synthetic BF16 inputs. A present sample must be a saved tuple of the three actual contiguous BF16 Q/K/V tensors. If the sample is absent, the report records `sample_used=false`. Each case uses two random output gradients. A successful run sets `approved` and `recommended` to true. Install only after a successful fresh run and before calibrating or capturing the new training graphs.

```python
from results.ettin_kernel130.local2048 import install
install()
```

Each case requires the following.

- Forward output equals the reference exactly. Candidate CUDA graph outputs equal the candidate eager gradients before and after changing the output gradient.
- Each of dQ, dK and dV is finite and has relative L2 error ≤0.0003 overall and ≤0.001 on each of the first and last 64 positions. Maximum absolute error divided by the reference peak is ≤0.016.
- Incremental peak PyTorch allocation during eager backward does not increase. Median captured backward time drops by at least 10%, winning at least seven of nine alternating CUDA event comparisons with 16 replays per interval.

[Prior 512-token measurements](../ettin_optimized/ENGINE.md#local-attention-backward) found small gradient differences from ATen because the reduction order changes. This is a numerical tolerance check, with no guarantee of identical training trajectories. Kernel timing excludes forward and all other training work. Only the caller can determine whether the end-to-end step improves.
