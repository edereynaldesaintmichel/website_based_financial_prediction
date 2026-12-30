"""Pretraining-only paths. Keep original parameter names and tied embeddings."""

import hashlib
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb

from financial_bert import FinancialModernBert, FinancialModernBertConfig, build_model


def from_config(config_dir):
    """Instantiate the financial architecture from local JSON only, with tied weights."""
    config = FinancialModernBertConfig.from_pretrained(str(config_dir), local_files_only=True)
    model = FinancialModernBert(config)
    model.lm_head.decoder.weight = model._get_embedding_layer().weight
    return model


def parameter_digest(model):
    """SHA-256 over the initial CPU parameters in registration order, tied weights once."""
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(memoryview(p.detach().numpy()).cast("B"))
    return digest.hexdigest()


def from_checkpoint(path, config_dir=None):
    """Load a saved financial model on CPU without fetching donor weights."""
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if config_dir is None:
        size = ckpt["args"]["model"]
        if size not in ("base", "large"):
            raise ValueError("Pass config_dir for a custom donor")
        config_dir = (
            path.parent
            if (path.parent / "config.json").is_file() and path.name == "full_model.pt"
            else path.parent.parent / size
        )
    model = from_config(config_dir)
    if ckpt["args"].get("pointer"):
        from mlm_training_pipeline.numeric_experiment import NumericPointer

        model.pointer = NumericPointer(model.config)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.eval()


class LocalFlash(torch.autograd.Function):
    """Windowed FlashAttention in PyTorch 2.10. BSHD, bidirectional, no padding."""

    @staticmethod
    def forward(ctx, q, k, v, window, tuned=False):
        ctx.tuned = tuned
        s = q.size(1)
        out, lse, seed, extra, _ = torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            None,
            None,
            s,
            s,
            0.0,
            False,
            False,
            window_size_left=window,
            window_size_right=window,
        )
        ctx.save_for_backward(q, k, v, out, lse, seed, extra)
        ctx.window = window
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse, seed, extra = ctx.saved_tensors
        if ctx.tuned:
            from mlm_training_pipeline.fast_local import gradients

            return (*gradients(q, k, v, out, lse, do), None, None)
        s = q.size(1)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            do.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            None,
            None,
            s,
            s,
            0.0,
            False,
            seed,
            extra,
            window_size_left=ctx.window,
            window_size_right=ctx.window,
        )
        return dq, dk, dv, None


def load(args):
    # fast_compare restores saved run settings, then sets init to the trained
    # checkpoint. In that case load the weights even if its origin was random.
    fresh = getattr(args, "random_init", False)
    net = from_config(args.model) if fresh else build_model(args.model)
    if args.init:
        raw = torch.load(args.init, map_location="cpu", mmap=True, weights_only=True)
        weights = raw.get("model_state_dict", raw)
        net.load_state_dict(
            {
                k.removeprefix("_orig_mod."): v
                for k, v in weights.items()
                if not k.startswith("pointer.")
            }
        )
    if args.pointer:
        from mlm_training_pipeline.numeric_experiment import NumericPointer

        net.pointer = NumericPointer(net.config)
        if args.init and any(k.startswith("pointer.") for k in weights):
            net.pointer.load_state_dict(
                {
                    k.removeprefix("pointer."): v
                    for k, v in weights.items()
                    if k.startswith("pointer.")
                }
            )
    if fresh and not args.init:
        net.initial_sha256 = parameter_digest(net)
    return net.cuda()


def _align_projections(x, rope):
    """Align block-scaled GEMMs without introducing any new attention positions."""
    batch, length, _ = x.shape
    # NVFP4 packs both orientations, so the flattened token axis needs 128 rows.
    extra = (-length) % (128 // math.gcd(batch, 128))
    if extra:
        pad = (0, 0, 0, extra)
        x = F.pad(x, pad)
        rope = {
            kind: (F.pad(cos, pad, value=1.0), F.pad(sin, pad)) for kind, (cos, sin) in rope.items()
        }
    return x, rope, extra


def _attention(q, k, v, window, extra, tuned=False):
    """FlashAttention sees the true sequence length in both directions."""
    if not extra:
        if (
            tuned
            and window == 64
            and q.shape[1] == 512
            and q.shape[-1] == 64
            and q.dtype == torch.bfloat16
            and all(x.is_contiguous() for x in (q, k, v))
        ):
            return LocalFlash.apply(q, k, v, window, True)
        return LocalFlash.apply(q, k, v, window)
    y = LocalFlash.apply(q[:, :-extra], k[:, :-extra], v[:, :-extra], window)
    return F.pad(y, (0, 0, 0, 0, 0, extra))


def encode(net, ids, values, numbers, engine):
    # Preserve embeddings and layer weights. RoPE is constant within each attention type.
    m = net.modernbert
    segments = False
    nv4 = engine if engine in ("nv4", "nv4-backward", "nv4-tuned", "nv4-fused") else None
    if nv4 or engine == "fp8x-max":
        # First forward/backward calibrates scales using the separate operations.
        # Frozen prefixes never collect all gradients, so use that path there too.
        from mlm_training_pipeline.fast_fp8max import between

        segments = "g" in getattr(m.layers[0].attn.Wqkv, "scales_x", {})
        if nv4:
            from mlm_training_pipeline.fast_nv4 import require_native

            require_native(ids.device)
        engine = "fp8x-fused"
    fp8x = engine in ("fp8x", "fp8x-fused")
    fused = fp8x or engine in ("fused", "fp8")
    use_kernels = fused or engine == "triton"
    if use_kernels:
        from mlm_training_pipeline.fast_kernels import GeGLU, Rotate
    x = torch.where(
        numbers.unsqueeze(-1), net.number_embedder(values), net._get_embedding_layer()(ids)
    )
    if engine == "sparse":
        return m(inputs_embeds=x, attention_mask=torch.ones_like(ids)).last_hidden_state
    x = m.embeddings(inputs_embeds=x)
    b, s, h = x.shape
    positions = torch.arange(s, device=x.device)[None, :]
    rope = {name: m.rotary_emb(x, positions, name) for name in set(m.config.layer_types)}
    extra = 0
    if use_kernels:
        x, rope, extra = _align_projections(x, rope)
        s += extra
    if fused:
        from mlm_training_pipeline.fast_kernels import AddNorm

        normalized = m.layers[0].attn_norm(x)

    def linear(layer, x):
        return layer(x)

    if engine == "fp8":
        from mlm_training_pipeline.fast_fp8 import project
    elif fp8x:
        from mlm_training_pipeline.fast_fp8x import mlp, project, rotary
    # fp8x covers all four matrices in every block. The older fp8 engine
    # leaves both boundary blocks and all attention outputs at BF16.
    attn_output = project if fp8x else linear
    ready = None
    for i, block in enumerate(m.layers):
        low_precision = fp8x or (engine == "fp8" and 0 < i < len(m.layers) - 1)
        op = project if low_precision else linear
        a = block.attn
        w = m.config.sliding_window if block.attention_type == "sliding_attention" else -1
        u = normalized if fused else block.attn_norm(x)
        cos, sin = rope[block.attention_type]
        if ready is not None:
            q, k, v = ready
        elif engine == "fp8x-fused":
            q, k, v = rotary(a, u, cos, sin)
        else:
            qkv = op(a.Wqkv, u).view(b, s, 3, -1, a.head_dim)
            if use_kernels:
                q, k, v = Rotate.apply(qkv, cos, sin)
            else:
                q, k, v = qkv.unbind(2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
        y = _attention(q, k, v, w, extra, nv4 in ("nv4-tuned", "nv4-fused"))
        if segments and i + 1 < len(m.layers):
            following = m.layers[i + 1]
            x, *ready = between(x, y, block, following, *rope[following.attention_type], nv4)
            continue
        update = attn_output(a.Wo, y.reshape(b, s, h))
        if fused:
            norm = block.mlp_norm
            x, u = AddNorm.apply(x, update, norm.weight, norm.eps)
            if engine == "fp8x-fused":
                update = mlp(block.mlp, u)
            else:
                update = op(block.mlp.Wo, GeGLU.apply(op(block.mlp.Wi, u)))
            if i + 1 == len(m.layers):
                x = x + update
            else:
                norm = m.layers[i + 1].attn_norm
                x, normalized = AddNorm.apply(x, update, norm.weight, norm.eps)
            continue
        x = x + update
        if use_kernels:
            x = x + block.mlp.Wo(GeGLU.apply(block.mlp.Wi(block.mlp_norm(x))))
        else:
            x = x + block.mlp(block.mlp_norm(x))
    return m.final_norm(x[:, :-extra] if extra else x)


def totals(net, batch, engine, per_doc=False, per_target=False):
    per_doc = per_doc or per_target
    if per_doc and engine not in ("flash", "sparse"):
        raise ValueError("Document and target totals require a reference evaluation engine")
    ids, values, numbers, pos, text, target, tm, nm = batch
    if engine == "dense":
        # Original dense forward and objective, including the full vocabulary projection.
        lt = torch.full_like(ids, -100, dtype=torch.long).scatter_(
            1, pos, torch.where(tm, text, -100)
        )
        lm = torch.full_like(values, -100).scatter_(1, pos, torch.where(nm, target, -100.0))
        out = net(
            input_ids=ids,
            number_values=values,
            is_number_mask=numbers,
            attention_mask=torch.ones_like(ids),
            labels_text=lt,
            labels_magnitude=lm,
        )
        return torch.stack(
            [out["loss_text"] * tm.sum(), out["loss_mag"] * nm.sum(), tm.sum(), nm.sum()]
        )
    x = encode(net, ids, values, numbers, engine)
    hidden = x.gather(1, pos.unsqueeze(-1).expand(-1, -1, x.size(-1)))
    logits = net.lm_head(hidden)
    if engine in (
        "triton",
        "fused",
        "fp8",
        "fp8x",
        "fp8x-fused",
        "fp8x-max",
        "nv4-backward",
        "nv4",
        "nv4-tuned",
        "nv4-fused",
    ):
        from mlm_training_pipeline.fast_kernels import CrossEntropySum

        ce = CrossEntropySum.apply(logits, torch.where(tm, text, -100).contiguous())
    else:
        ce = F.cross_entropy(
            logits.flatten(0, 1),
            torch.where(tm, text, -100).flatten(),
            reduction="none" if per_doc else "sum",
        )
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
    if per_target:
        return torch.stack((ce.view_as(tm), per * nm, tm, nm), -1)
    if per_doc:
        return torch.stack((ce.view_as(tm).sum(1), (per * nm).sum(1), tm.sum(1), nm.sum(1)), 1)
    return torch.stack((ce, (per * nm).sum(), tm.sum(), nm.sum()))


def objective(stats):
    return (stats[:2] / stats[2:].clamp_min(1)).sum()
