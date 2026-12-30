"""CPU emulation of the existing Triton code plus dispatch and approval checks."""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from results.ettin_kernel130 import bench
from results.ettin_kernel130 import local2048 as kernel


class Pointer:
    def __init__(self, x, offset=0):
        self.x = x.view(-1)
        self.offset = offset

    def __add__(self, i):
        return Pointer(self.x, self.offset + i)


class Language:
    """Execute the actual _delta and _backward indexing and masking on CPU."""

    pid = 0
    static_range = range
    arange = staticmethod(torch.arange)
    where = staticmethod(torch.where)
    exp2 = staticmethod(torch.exp2)
    sum = staticmethod(torch.sum)
    trans = staticmethod(torch.t)
    minimum = staticmethod(min)
    maximum = staticmethod(max)
    bfloat16 = torch.bfloat16
    float32 = torch.float32

    @classmethod
    def program_id(cls, _):
        return cls.pid

    @staticmethod
    def dot(a, b, acc=0):
        return a.float() @ b.float() + acc

    @staticmethod
    def full(shape, value, dtype):
        return torch.full(shape, value, dtype=dtype)

    @staticmethod
    def load(address):
        data, indices = address.x, address.offset
        assert indices.min() >= 0 and indices.max() < data.numel()
        return data[indices]

    @staticmethod
    def store(address, value):
        data, indices = address.x, address.offset
        assert indices.min() >= 0 and indices.max() < data.numel()
        data[indices] = value.to(data.dtype)


def emulate():
    src = Path(__file__).resolve().parents[2] / "mlm_training_pipeline/fast_local.py"
    tree = ast.parse(src.read_text())
    tree.body = [
        x for x in tree.body
        if isinstance(x, ast.FunctionDef) and x.name in {"_delta", "_backward"}
    ]
    for fn in tree.body:
        fn.decorator_list = []
        for arg in fn.args.args:
            arg.annotation = None
    ns = {"tl": Language}
    exec(compile(tree, str(src), "exec"), ns)
    return ns["_delta"], ns["_backward"]


class Checks(unittest.TestCase):
    def test_full_address_grid(self):
        # The launch has 7,168 tiles, one per (batch, head, query tile).
        b, s, h, d = kernel.SHAPE
        tile = torch.arange(b * h * s // 64)
        bh = tile // (s // 64)
        pos = (tile % (s // 64))[:, None] * 64 + torch.arange(64)
        row = ((bh // h) * s * h + bh % h)[:, None] + pos * h
        self.assertEqual(int(row.max()) * d + 63, b * s * h * d - 1)
        delta = (row // (h * s)) * h * s + (row % h) * s + (row // h) % s
        self.assertTrue(torch.equal(delta.flatten(), torch.arange(b * s * h)))

    def test_autograd_dispatch(self):
        # Confirm the context flag used by the benchmark and backward fallback.
        class LocalFlash:
            @staticmethod
            def forward(ctx, q, k, v, radius):
                assert radius == 64
                out = q + k + v
                ctx.save_for_backward(q, k, v, out, out, None, None)
                return out

            @staticmethod
            def backward(ctx, do):
                return do, do, do, None

        module = SimpleNamespace(LocalFlash=LocalFlash)
        for supported in (False, True):
            qkv = tuple(torch.randn((3, 4), requires_grad=True) for _ in range(3))
            g = torch.randn(4, 3).T
            with (
                patch.dict(sys.modules, {"mlm_training_pipeline.fast_model": module}),
                patch.object(kernel, "_operand", return_value=True),
                patch.object(kernel, "_layout", return_value=supported),
                patch.object(kernel, "_gradients", return_value=(g, g, g)) as launch,
            ):
                y = kernel._Window2048.apply(*qkv)
                result = torch.autograd.grad(y, qkv, g, retain_graph=True)
                self.assertEqual(y.grad_fn.used_2048, supported)
                self.assertEqual(launch.called, supported)
                if supported:
                    self.assertTrue(launch.call_args.args[-1].is_contiguous())
                self.assertTrue(all(torch.equal(x, g) for x in result))

    def test_dense_reference(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(303)
        delta, backward = emulate()
        s = 2048
        q, k, v, g = [torch.randn((s, 64)).bfloat16() for _ in range(4)]
        i = torch.arange(s)
        valid = (i[:, None] - i).abs() <= 64
        self.assertEqual(valid.sum(1)[[0, 63, 64, -65, -64, -1]].tolist(),
                         [65, 128, 129, 129, 128, 65])
        scores = (q.float() @ k.float().T * 0.125).masked_fill(~valid, -torch.inf)
        lse = scores.logsumexp(1)
        p = (scores - lse[:, None]).exp()
        out = (p @ v.float()).bfloat16()
        d = (out.float() * g.float()).sum(1)
        ds = (p * (g.float() @ v.float().T - d[:, None])).bfloat16().float()
        reference = (
            (ds @ k.float() * 0.125).bfloat16(),
            (ds.T @ q.float() * 0.125).bfloat16(),
            (p.bfloat16().float().T @ g.float()).bfloat16(),
        )
        tmp = torch.full_like(lse, torch.nan)
        result = [torch.full_like(q, torch.nan) for _ in range(3)]
        for tile in range(s // 64):
            Language.pid = tile
            delta(Pointer(out), Pointer(g), Pointer(tmp), s, 1, 64)
        self.assertTrue(tmp.equal(d))
        ptrs = list(map(Pointer, (q, k, v, g, tmp, lse, *result)))
        for tile in range(s // 64):
            Language.pid = tile
            for kv in (False, True):
                backward(*ptrs, s, 1, kv)
        for a, b in zip(reference, result, strict=True):
            metrics = bench.errors(a[None], b[None])
            self.assertLess(metrics["relative_l2"], 3e-4)
            self.assertLess(metrics["edge_relative_l2"], 1e-3)

    def test_guard_and_install(self):
        device = torch.device("cuda", 0)

        def tensor(shape=kernel.SHAPE, contiguous=True, dtype=torch.bfloat16, dev=device):
            return SimpleNamespace(
                shape=shape, device=dev, dtype=dtype, is_contiguous=lambda: contiguous
            )

        q = tensor()
        old = SimpleNamespace(_attention=lambda *args: "fallback")
        modules = {"mlm_training_pipeline": SimpleNamespace(fast_model=old)}
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
            patch.object(kernel._Window2048, "apply", return_value="candidate"),
        ):
            kernel.install()
            dispatch = old._attention
            kernel.install()
            self.assertIs(dispatch, old._attention)
            self.assertEqual(dispatch(q, q, q, 64, 0, True), "candidate")
            with torch.no_grad():
                self.assertEqual(dispatch(q, q, q, 64, 0, True), "fallback")
            for setting in [(64, 1, True), (64, 0, False), (-1, 0, True), (63, 0, True)]:
                self.assertEqual(dispatch(q, q, q, *setting), "fallback")
            for bad in [
                tensor((32, 512, 28, 64)), tensor((2, 7999, 28, 64)),
                tensor((8, 2048, 28, 128)), tensor(contiguous=False),
                tensor(dtype=torch.float16), tensor(dev=torch.device("cuda", 1)),
            ]:
                for where in range(3):
                    operands = [q, q, q]
                    operands[where] = bad
                    self.assertEqual(dispatch(*operands, 64, 0, True), "fallback")
        lse = tensor((8, 28, 2048), dtype=torch.float32)
        self.assertTrue(kernel._layout(q, lse, device))
        self.assertFalse(kernel._layout(q, tensor(), device))

    def test_gate(self):
        good = dict(
            forward_exact=True, replay_exact=True, baseline_peak_bytes=30,
            candidate_peak_bytes=20, wins=8, time_reduction=0.13,
        )
        for key in ("dq", "dk", "dv"):
            good[key] = dict(relative_l2=0.00004, edge_relative_l2=0.00006, peak_relative_error=0.004)
        self.assertTrue(bench.accepted(good))
        for key, bad in [
            ("forward_exact", False), ("replay_exact", False),
            ("candidate_peak_bytes", 31), ("wins", 6), ("time_reduction", 0.09),
        ]:
            self.assertFalse(bench.accepted(dict(good, **{key: bad})))
        for name in ("dq", "dk", "dv"):
            for metric in good[name]:
                for bad in (float("nan"), 1.1 * bench.LIMITS[metric]):
                    self.assertFalse(bench.accepted({**good, name: {**good[name], metric: bad}}))


if __name__ == "__main__":
    unittest.main()
