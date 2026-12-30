"""Protect live encoder weight ranges after MuonH channel balancing."""

import math

import torch


@torch.no_grad()
def adjust_weights(net):
    """Keep existing scales until a live BF16 weight exceeds E4M3's finite range.

    Double only the affected scales by the smallest sufficient power of
    two. This preserves the floating-point grid for normal values in the
    shared range. Quantized subnormal values can still round differently.
    """
    pairs = [
        (layer.weight, layer.scales_x["w"])
        for layer in net.modules()
        if "w" in getattr(layer, "scales_x", {})
    ]
    if not pairs:
        raise RuntimeError("Expected encoder scales to have been calibrated")
    weights, scales = zip(*pairs, strict=True)
    peaks = torch.stack(torch._foreach_norm(weights, math.inf)).float()
    prior = torch.stack(scales)
    # log2 is only applied to values >= 1. Unaffected scales keep a
    # multiplier of exactly 1, including weights at the upper boundary.
    ratio = (peaks / prior / 448.0).clamp_min_(1.0)
    multiplier = torch.exp2(torch.ceil(torch.log2(ratio)))
    torch._foreach_mul_(scales, multiplier.unbind())
    return multiplier


def balance(net, opt, ema, step, steps, *, guard=True):
    """Balance as usual. Widen only at an active 25-update boundary, before replay."""
    if step % 25 or not 50 * steps <= step * 2480 <= 1800 * steps:
        return None
    from mlm_training_pipeline.fast_teleport import apply

    apply(net, opt, ema, step, steps)
    return adjust_weights(net) if guard else None
