"""Memory-constrained training for the chronological Ettin-1B experiment.

Keep the corruption, loss denominators, optimizer update and EMA at full
batch size. Only the lifespan of encoder intermediates changes.
"""

from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from mlm_training_pipeline import fast_fp8x, fast_model
from mlm_training_pipeline.fast_fp8max import between
from mlm_training_pipeline.fast_kernels import AddNorm, CrossEntropySum


def _attend(block, qkv, extra):
    local = block.attention_type == "sliding_attention"
    window = block.attn.config.sliding_window if local else -1
    return fast_model._attention(*qkv, window, extra, True)


def _end(x, y, block, following):
    """Unfused outer projection pair. Also the original FP8 calibration path."""
    b, s, heads, d = y.shape
    out = fast_fp8x.project(block.attn.Wo, y.reshape(b, s, heads * d))
    norm = block.mlp_norm
    x, z = AddNorm.apply(x, out, norm.weight, norm.eps)
    out = fast_fp8x.mlp(block.mlp, z)
    if following is None:
        return x + out
    norm = following.attn_norm
    return AddNorm.apply(x, out, norm.weight, norm.eps)


def _calibrate(x, normalized, *, layers, rope, extra, start, stop):
    """Use the same individual FP8 projections that set the first x/w/g scales."""
    for i in range(start, stop):
        block = layers[i]
        qkv = fast_fp8x.rotary(block.attn, normalized, *rope[block.attention_type])
        y = _attend(block, qkv, extra)
        if i + 1 == len(layers):
            return _end(x, y, block, None)
        x, normalized = _end(x, y, block, layers[i + 1])
    return x, normalized


def _group(x, y, *, layers, rope, extra, start, stop, nv4="nv4-fused"):
    for i in range(start, stop):
        following = layers[i + 1]
        x, *qkv = between(
            x, y, layers[i], following, *rope[following.attention_type], nv4
        )
        y = _attend(following, qkv, extra)
    return x, y


def _checkpoint(fn, *inputs):
    # These spans have no dropout or other RNG consumers. The projections
    # initialize scales once per module on calibration. A backward recompute
    # uses the recorded x/w scales before setting that layer's gradient scale.
    return checkpoint(fn, *inputs, use_reentrant=True, preserve_rng_state=False)


def _groups(x, y, *, layers, rope, extra, mode, group, fp8_tail):
    """Checkpoint the prefix first. The retained suffix is freed before replay."""
    stop = len(layers) - 1
    if type(group) is not int or group <= 0:
        raise ValueError("Checkpoint group size must be a positive integer")
    if type(fp8_tail) is not int or not 0 <= fp8_tail <= stop:
        raise ValueError(f"Expected 0 to {stop} retained FP8 segments")
    if fp8_tail and mode != "fp8":
        raise ValueError("Retained segments require full FP8 mode")
    common = {"layers": layers, "rope": rope, "extra": extra}
    if mode == "fp8":
        common["nv4"] = None
    split = stop - fp8_tail
    for i in range(0, split, group):
        fn = partial(_group, **common, start=i, stop=min(i + group, split))
        x, y = _checkpoint(fn, x, y)
    if fp8_tail:
        x, y = _group(x, y, **common, start=split, stop=stop)
    return x, y


def encode(net, ids, values, numbers, *, mode="optimized", group=4, fp8_tail=0):
    from mlm_training_pipeline.fast_nv4 import require_native

    if mode != "fp8":
        if fp8_tail:
            raise ValueError("Retained segments require full FP8 mode")
        require_native(ids.device)
    m = net.modernbert
    layers = m.layers
    x = torch.where(
        numbers.unsqueeze(-1),
        net.number_embedder(values),
        net._get_embedding_layer()(ids),
    )
    x = m.embeddings(inputs_embeds=x)
    positions = torch.arange(x.shape[1], device=x.device)[None, :]
    rope = {
        name: m.rotary_emb(x, positions, name) for name in set(m.config.layer_types)
    }
    x, rope, extra = fast_model._align_projections(x, rope)
    normalized = layers[0].attn_norm(x)
    common = {"layers": layers, "rope": rope, "extra": extra}
    if "g" not in getattr(layers[0].attn.Wqkv, "scales_x", {}):
        work = x, normalized
        for i in range(0, len(layers), 4):
            fn = partial(_calibrate, **common, start=i, stop=min(i + 4, len(layers)))
            work = _checkpoint(fn, *work)
        x = work
    else:
        first = layers[0]
        qkv = fast_fp8x.rotary(first.attn, normalized, *rope[first.attention_type])
        y = _attend(first, qkv, extra)
        del normalized, qkv
        if mode in ("group", "fp8"):
            x, y = _groups(x, y, **common, mode=mode, group=group, fp8_tail=fp8_tail)
        elif mode == "direct":
            x, y = _group(x, y, **common, start=0, stop=len(layers) - 1)
        else:
            from mlm_training_pipeline.annual_remat import body

            x, y = body(x, y, **common, mode=mode)
        x = _end(x, y, layers[-1], None)
    return m.final_norm(x[:, :-extra] if extra else x)


def totals(net, batch, *, mode="optimized", group=4, fp8_tail=0):
    """Full-batch training equivalent of fast_model.totals for nv4-fused."""
    ids, values, numbers, pos, text, target, tm, nm = batch
    x = encode(net, ids, values, numbers, mode=mode, group=group, fp8_tail=fp8_tail)
    hidden = x.gather(1, pos.unsqueeze(-1).expand(-1, -1, x.size(-1)))
    logits = net.lm_head(hidden)
    ce = CrossEntropySum.apply(logits, torch.where(tm, text, -100).contiguous())
    mags = net.number_head(hidden)
    if hasattr(net, "pointer"):
        mags = net.pointer(mags, x, values, numbers, pos)
    logp = F.log_softmax(mags.float(), dim=-1)
    z = (target.clamp(-12, 12) + 12) / 24 * 127
    lo, hi = z.floor().long(), z.ceil().long()
    per = -torch.lerp(
        logp.gather(-1, lo.unsqueeze(-1)).squeeze(-1),
        logp.gather(-1, hi.unsqueeze(-1)).squeeze(-1),
        z - lo,
    )
    return torch.stack((ce, (per * nm).sum(), tm.sum(), nm.sum()))
