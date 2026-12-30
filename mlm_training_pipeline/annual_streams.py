"""Schedule independent Stack9 matrix steps after the single global clip."""

from functools import lru_cache

import torch
import triton

from mlm_training_pipeline import fast_adam, fast_quick


@lru_cache
def workers(device, count):
    return tuple(torch.cuda.Stream(device=device) for _ in range(count))


@torch.no_grad()
def update(opt, count=2):
    """Run disjoint groups of matrices on streams joined inside each update."""
    if opt.quick_muonh != "stack9" or opt.muon_state or opt.anvil_state:
        raise ValueError("This step implements only matched-head Stack9")
    for p, part in zip(opt.params, opt.parts, strict=True):
        if p.grad is None or not p.grad.is_contiguous():
            raise RuntimeError("One contiguous gradient per parameter is required")
        fast_adam._sum_squares[(part.numel(),)](p.grad, part, p.numel(), 4096)
    norm = opt.partials.sum().sqrt()
    clip = (1.0 / (norm + 1e-6)).clamp_max_(1.0)
    stream = torch.cuda.current_stream()
    pool = workers(stream.device, count - 1)
    # Every gradient, all hyperparameters and the clip are now available.
    for side in pool:
        side.wait_stream(stream)
    for p, master, m, v, cache, coef in opt.state:
        fast_adam._update[(triton.cdiv(p.numel(), 1024),)](
            master, m, v, p.grad, cache, coef, clip, p.numel(), opt.beta2, 1024
        )
    states = opt.muonh
    for j, worker in enumerate((stream, *pool)):
        with torch.cuda.stream(worker):
            lo = len(states) * j // count
            hi = len(states) * (j + 1) // count
            for state in states[lo:hi]:
                fast_quick.update_matrix(*state, clip, opt.coef[-2:], opt.ns_steps, opt.quick_muonh)
    for side in pool:
        stream.wait_stream(side)
    return norm
