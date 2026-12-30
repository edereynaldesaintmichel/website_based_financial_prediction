"""Balance Ettin's V/O and GeGLU linear factors during the MuonH trial.

Adapted from https://github.com/KellerJordan/modded-nanogpt/pull/458
The gradient signal here is the norm of the fast momentum per channel. Using
the existing momentum avoids another reduction over every matrix every step.
Only GeGLU's linear half is homogeneous, so both pairs are bilinear.
"""

import torch


def _scale(first, second, *, gentle=False):
    # Equalize relative gradient norms. Under a diagonal change of variables
    # each weight and its momentum scale reciprocally. The ratio between the
    # two relative gradients therefore changes by the fourth power of c.
    _, source, a, _ = first
    _, target, b, _ = second
    n = target.shape[1]

    def relative(w, g, dim):
        if g.dtype == torch.float16:
            # One side of an attention pair can retain FP32 momentum.
            from mlm_training_pipeline.fast_stack9 import MOMENT_SCALE

            g = g.float() / MOMENT_SCALE
        return g.norm(dim=dim).clamp_min_(1e-12).log_() - w.norm(dim=dim).clamp_min_(1e-8).log_()

    delta = relative(source[-n:], a.fast[-n:], 1) - relative(target, b.fast, 0)
    # Use geometric centering and take a quarter of a full step in log space.
    return ((delta - delta.mean()) / (32 if gentle else 16)).exp_().clamp_(0.5, 2.0)


def _transport(entry, ema, scale, *, rows):
    p, master, moment, factors = entry
    region = slice(-len(scale), None) if rows else slice(None)
    multiplier = scale[:, None] if rows else scale[None, :]
    inverse = multiplier.reciprocal()
    master[region].mul_(multiplier)
    for buffer in (moment.fast, moment.slow):
        if buffer.dtype == torch.float16:
            # Preserve the common scale. Saturate before the FP16 store
            # even if repeated rescaling amplifies a channel abnormally.
            value = buffer[region].float() * inverse
            buffer[region].copy_(value.clamp_(-65504.0, 65504.0))
        else:
            buffer[region].mul_(inverse)
    if ema is not None:
        ema[region].mul_(multiplier)
    if factors is not None:
        # B is stored transposed. With W = W_base + gamma A B^T, transporting
        # A's rows or B's rows also transports the implicit base consistently.
        if rows:
            weight, m, v = factors.a, factors.ma, factors.va
        else:
            weight, m, v = factors.b, factors.mb, factors.vb
        inv = scale.reciprocal()[:, None]
        weight[region].mul_(scale[:, None])
        m[region].mul_(inv)
        v[region].mul_(inv.square())
    # Leave the storage addresses used by graph replay intact.
    p[region].copy_(master[region])


@torch.no_grad()
def apply(net, opt, ema, step, steps, *, policy="standard"):
    """Call after the EMA update, outside graph replay, with one-based step."""
    # The source schedules use a 2,480-step horizon and stop early at 2,150.
    if policy == "off":
        return
    if policy not in ("standard", "gentle"):
        raise ValueError(f"Unknown teleportation policy: {policy}")
    if step % 25 or not 50 * steps <= step * 2480 <= 1800 * steps:
        return
    entries = {entry[0]: entry for entry in opt.muonh}
    averages = dict(zip(opt.params, ema, strict=True)) if ema else {}
    for block in net.modernbert.layers:
        # QKV packs V last. GeGLU is gelu(x) * gate, with gate packed last.
        for src, dst in ((block.attn.Wqkv, block.attn.Wo), (block.mlp.Wi, block.mlp.Wo)):
            if src.weight not in entries or dst.weight not in entries:
                continue  # Frozen block or untrained member of a pair.
            if src.bias is not None:
                raise ValueError("Ettin channel balancing requires bias-free input projections")
            first, second = entries[src.weight], entries[dst.weight]
            c = _scale(first, second, gentle=policy == "gentle")
            _transport(first, averages.get(src.weight), c, rows=True)
            _transport(second, averages.get(dst.weight), c.reciprocal(), rows=False)
