"""Graph-capturable AdamW for the single-GPU financial MLM trainer.

Selected matrices use BF16 in both directions, as under autocast. Their
masters and all AdamW moments stay in FP32. Clipping happens in FP32 inside
the update, leaving the original gradient buffers untouched.
"""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_squares(G, S, N, BLOCK: tl.constexpr):
    bid = tl.program_id(0)
    ix = bid * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + ix, ix < N, 0.0).to(tl.float32)
    tl.store(S + bid, tl.sum(g * g, 0))


@triton.jit
def _update(P, M, V, G, Cache, Coef, Clip, N, BETA2: tl.constexpr, BLOCK: tl.constexpr):
    bc2 = tl.load(Coef + 2)
    # During graph warmup the coefficients are all zero. Leave even the
    # moments untouched until the first scheduled batch.
    if bc2 == 0.0:
        return
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ix < N
    p = tl.load(P + ix, valid, 0.0)
    m = tl.load(M + ix, valid, 0.0)
    v = tl.load(V + ix, valid, 0.0)
    g = tl.load(G + ix, valid, 0.0).to(tl.float32) * tl.load(Clip)
    m = m + 0.1 * (g - m)
    v = BETA2 * v + (1.0 - BETA2) * g * g
    p = p * tl.load(Coef) - tl.load(Coef + 1) * m / (tl.sqrt(v) * bc2 + 1e-8)
    tl.store(M + ix, m, valid)
    tl.store(V + ix, v, valid)
    tl.store(P + ix, p, valid)
    if Cache is not None:
        tl.store(Cache + ix, p.to(tl.bfloat16), valid)


class FastAdamW:
    """Fixed parameter set, one dense gradient per parameter per step.

    Pass LR multipliers for the entire run. Calling prepare(i) refreshes all
    groups' learning rates and bias corrections on device outside the graph.
    """

    def __init__(
        self,
        groups,
        matrices,
        beta2,
        multipliers,
        *,
        muon=0.0,
        ns_steps=5,
        anvil=0.0,
        fast_polar=False,
        muonh=0.0,
        quick_muonh="full",
        muonh_momentum="standard",
        layout=None,
        seed=2701,
    ):
        if not 0 <= beta2 < 1:
            raise ValueError("AdamW requires 0 <= beta2 < 1")
        self.quick_muonh = quick_muonh
        if quick_muonh in ("stack8", "stack9", "stack9-fp32") and ns_steps != 5:
            raise ValueError(
                "Stack8 and Stack9 are calibrated only for the five-step MuonH reference"
            )
        if quick_muonh != "full" and (
            not muonh
            or quick_muonh
            not in (
                "full",
                "fused",
                "sym",
                "tile",
                "compact16",
                "fp8full",
                "global8",
                "stack8",
                "stack9",
                "stack9-fp32",
                "rapid64",
                "sprint64",
                "cross256",
            )
        ):
            raise ValueError("A fast MuonH variant requires MuonH")
        if muonh_momentum != "standard" and not muonh:
            raise ValueError("A custom MuonH momentum schedule requires MuonH")
        if muonh:
            if muonh < 0 or not layout or muon or anvil or not 1 <= ns_steps < 100:
                raise ValueError("MuonH requires a layer layout and an exclusive positive rate")
            from mlm_training_pipeline import fast_muonh

            multipliers = list(multipliers)
        if anvil and (anvil < 0 or muon):
            raise ValueError("Specify only one positive matrix optimizer rate")
        if muon and (muon < 0 or not 1 <= ns_steps < 100):
            raise ValueError("Muon requires positive learning rate and 1–99 Newton-Schulz steps")
        if anvil:
            from mlm_training_pipeline.fast_anvil import momentum_schedule

            multipliers = list(multipliers)
        self.fast_polar = fast_polar
        self.ns_steps = ns_steps
        self.beta2 = beta2
        self.params = [p for group in groups for p in group["params"]]
        device = self.params[0].device
        if any(
            p.dtype != torch.float32 or not p.is_contiguous() or p.device != device
            for p in self.params
        ):
            raise ValueError("FastAdamW requires contiguous FP32 master weights on one device")
        self.masters = [p.detach() for p in self.params]
        cached = {id(p) for p in matrices}
        if muonh and cached != {id(p) for p in layout}:
            raise ValueError("MuonH layout must cover exactly the selected matrices")
        for p in self.params:
            if id(p) in cached:
                p.data = p.detach().bfloat16()

        def coefficients(factor, step):
            rows = []
            for group in groups:
                lr = group["peak"] * factor
                rows.append((1 - 0.01 * lr, lr / (1 - 0.9**step), (1 - beta2**step) ** -0.5))
            if muon or anvil:
                lr = (muon or anvil) * factor
                rows.append((1 - 0.01 * lr, lr, 1.0))
            if anvil:
                rows.append(momentum_schedule(step - 1, len(multipliers)))
            if muonh:
                rows = [(*row, 0.0) for row in rows]
                rows.extend(
                    fast_muonh.coefficients(
                        muonh * factor, step - 1, len(multipliers), muonh_momentum
                    )
                )
            return rows

        self.schedule = torch.tensor(
            [coefficients(factor, i) for i, factor in enumerate(multipliers, 1)],
            device=device,
            dtype=torch.float32,
        )
        self.coef = torch.zeros_like(self.schedule[0])
        self.state = []
        self.muonh = []
        self.muon_state = []
        self.anvil_state = []
        chunks = [triton.cdiv(p.numel(), 4096) for p in self.params]
        self.partials = torch.empty(sum(chunks), device=device, dtype=torch.float32)
        group_coef = [c for c, group in zip(self.coef, groups) for _ in group["params"]]
        self.parts = self.partials.split(chunks)
        for idx, (p, master, coef) in enumerate(
            zip(self.params, self.masters, group_coef, strict=True)
        ):
            m = torch.zeros_like(master)
            cache = p if id(p) in cached else None
            # Matrix parameters use the common scheduled matrix rate, including
            # numeric projections. Only the AdamW branch consumes group_coef.
            if muonh and cache is not None:
                depth, kind, head_dim = layout[p]
                state, bires = fast_muonh.make_state(
                    master,
                    m,
                    depth=depth,
                    kind=kind,
                    head_dim=head_dim,
                    seed=seed * 10007 + len(self.muonh),
                )
                if quick_muonh != "full" and state.writer:
                    master = master.T.contiguous().T
                    self.masters[idx] = master
                if quick_muonh in ("rapid64", "sprint64"):
                    for key in ("ma", "mb", "va", "vb"):
                        setattr(bires, key, getattr(bires, key).bfloat16())
                if quick_muonh in ("compact16", "rapid64", "sprint64"):
                    state.fast = state.fast.bfloat16()
                    state.slow = state.slow.bfloat16()
                if quick_muonh == "stack9":
                    from mlm_training_pipeline import fast_stack

                    # Store the two direct buffers in scaled FP16 only where
                    # the matching decode kernel is used. Both start at zero.
                    if fast_stack.supports(state, master.shape):
                        state.fast = state.fast.half()
                        state.slow = state.slow.half()
                self.muonh.append((p, master, state, bires))
            elif muon and cache is not None:
                self.muon_state.append((p, master, m))
            elif anvil and cache is not None:
                energy = master.new_zeros(max(master.shape))
                self.anvil_state.append((p, master, m, torch.zeros_like(master), energy))
            else:
                self.state.append((p, master, m, torch.zeros_like(master), cache, coef))

    def prepare(self, i):
        self.coef.copy_(self.schedule[i])

    @torch.no_grad()
    def step(self):
        for p, part in zip(self.params, self.parts, strict=True):
            if p.grad is None or not p.grad.is_contiguous():
                raise RuntimeError("FastAdamW requires one contiguous gradient per parameter")
            _sum_squares[(part.numel(),)](p.grad, part, p.numel(), 4096)
        norm = self.partials.sum().sqrt()
        clip = (1.0 / (norm + 1e-6)).clamp_max_(1.0)
        for p, master, m, v, cache, coef in self.state:
            _update[(triton.cdiv(p.numel(), 1024),)](
                master, m, v, p.grad, cache, coef, clip, p.numel(), self.beta2, 1024
            )
        if self.muon_state:
            from mlm_training_pipeline import fast_muon

            for state in self.muon_state:
                fast_muon.update_matrix(*state, clip, self.coef[-1], self.ns_steps, self.fast_polar)
        if self.anvil_state:
            from mlm_training_pipeline import fast_anvil

            for state in self.anvil_state:
                fast_anvil.update_matrix(*state, clip, self.coef[-2:], self.fast_polar)
        if self.muonh and self.quick_muonh == "sprint64":
            from mlm_training_pipeline import fast_sprint

            for state in self.muonh:
                fast_sprint.update_matrix(*state, clip, self.coef[-2:], self.ns_steps)
        elif self.muonh and self.quick_muonh != "full":
            from mlm_training_pipeline import fast_quick

            for state in self.muonh:
                fast_quick.update_matrix(
                    *state, clip, self.coef[-2:], self.ns_steps, self.quick_muonh
                )
        elif self.muonh:
            from mlm_training_pipeline import fast_muonh

            for state in self.muonh:
                fast_muonh.update_matrix(
                    *state, clip, self.coef[-2:], self.ns_steps, self.fast_polar
                )
        return norm

    @contextmanager
    def full_precision(self, average=()):
        """Temporarily expose FP32 masters or EMA in the ordinary model state dict."""
        train_storage = [p.detach() for p in self.params]
        try:
            for p, value in zip(self.params, average or self.masters, strict=True):
                p.data = value
            yield
        finally:
            for p, data in zip(self.params, train_storage, strict=True):
                p.data = data
