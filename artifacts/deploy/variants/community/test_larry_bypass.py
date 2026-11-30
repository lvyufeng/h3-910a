"""Portable numerical and ABI tests of true activation bypass (no torch required)."""
from __future__ import annotations
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import larry_bypass as bypass
from community_contract import LARRY, SOURCES
try:
    import numpy as np
    import numpy.testing
except ImportError:
    np = None


class Group:
    def __init__(self, ranks, rank, full=None):
        self.ranks, self.world_size, self.rank_in_group = ranks, len(ranks), rank
        self.rank = ranks[rank]
        self.full, self.gathers = full, 0
    def all_gather(self, x, dim=-1):
        assert dim == -1
        self.gathers += 1
        return self.full


class Ops:
    def linear(self, x, w):
        # Explicit operand/output FP16 boundary like 910A F.linear, reduction FP32.
        return (x.astype(np.float32) @ w.astype(np.float32).T).astype(np.float16)
    def take_rows(self, x, rows):
        return x[list(rows)].copy()
    def check_device(self, tensor):
        pass
    def contiguous(self, x):
        return np.ascontiguousarray(x)
    def cast_input(self, x, a):
        return x.astype(a.dtype)
    def add(self, output, delta):
        return (output + delta.astype(output.dtype)).astype(output.dtype)


class QKVParallelLinear:
    pass
class MergedColumnParallelLinear:
    pass
class RowParallelLinear:
    pass
class ColumnParallelLinear:
    pass
class UnquantizedLinearMethod:
    pass


def fake_module(plan, baseline, *, tuple_output=True, bias=False):
    cls = {"qkv": QKVParallelLinear, "fc1": MergedColumnParallelLinear,
           "row": RowParallelLinear, "adaln": ColumnParallelLinear}[plan.role]
    obj = cls()
    obj.input_size, obj.output_size = plan.input_size, plan.output_size
    obj.tp_rank, obj.tp_size = plan.tp_rank, plan.tp_size
    obj.weight = np.zeros(plan.local_weight_shape, dtype=np.float16)
    obj.quant_config, obj.quant_method = None, UnquantizedLinearMethod()
    obj.return_bias, obj.skip_bias_add = tuple_output, False
    obj.bias = np.zeros(plan.output_size // plan.tp_size, dtype=np.float16) if bias else None
    obj.input_is_parallel, obj.reduce_results = True, True
    obj.gather_output = plan.role == "adaln"
    obj.output_sizes = plan.parts
    obj.base_calls = 0
    def forward(x):
        obj.base_calls += 1
        return (baseline.copy(), None) if tuple_output else baseline.copy()
    obj.forward = forward
    return obj


class Plans(unittest.TestCase):
    def test_actual_qkv_and_adaln_canary_dimensions(self):
        tp = bypass.TPContext((0,), 0, "single-rank projection canary; not deployment")
        qkv = bypass.projection_plan("blocks.0.attn.qkv_proj", tp)
        self.assertEqual((qkv.input_size, qkv.output_size, qkv.rank), (5376, 21504, 64))
        adaln = bypass.projection_plan("blocks.0.adaln_proj.linear", tp)
        self.assertEqual((adaln.input_size, adaln.output_size, adaln.rank), (2688, 96768, 16))
        self.assertEqual(bypass.projection_plan("final_layer.adaln_proj.linear", tp).rank, 16)

    def test_tp2_qkv_and_fc1_separate_partition_slicing(self):
        group = Group((0, 1), 1)
        tp = bypass.TPContext((0, 1), 1, "verified test topology", group)
        qkv = bypass.projection_plan("blocks.0.attn.qkv_proj", tp)
        self.assertEqual(qkv.output_rows[:2], (3584, 3585))
        self.assertEqual(qkv.output_rows[3584:3586], (10752, 10753))
        self.assertEqual(qkv.output_rows[7168:7170], (17920, 17921))
        self.assertEqual(qkv.local_weight_shape, (10752, 5376))
        fc1 = bypass.projection_plan("blocks.0.mlp.fc1", tp)
        self.assertEqual(fc1.output_rows[:2], (7168, 7169))
        self.assertEqual(fc1.output_rows[7168:7170], (21504, 21505))

    def test_no_implicit_process_group(self):
        with self.assertRaises(ValueError):
            bypass.TPContext((0, 1), 0, "").validate()
        group = Group((0, 1), 0)
        with self.assertRaises(ValueError):
            bypass.TPContext((2, 3), 0, "wrong", group).validate()

    def test_native_abi_and_flashgen_contract_differ(self):
        text = (HERE / "larry_bypass.py").read_text()
        self.assertNotIn("load_minimax_h3_native_lora(", text)
        self.assertNotIn("DMD2SigmaSchedule", text)
        self.assertNotIn("all_reduce(", text)
        self.assertIn("sampler_modified", text)


@unittest.skipIf(np is None, "NumPy required for exact arithmetic and ABI oracle")
class Arithmetic(unittest.TestCase):
    def setUp(self):
        self.ops = Ops()
        self.rng = np.random.default_rng(116)
    def values(self, shape):
        return (self.rng.standard_normal(shape) / 8).astype(np.float16)

    def _upstream(self, base, x, a, b):
        # Extract the actual recommended _FrugalLoRA method. Only the exact
        # source method is exec'd; no torch/Comfy/UI imports or GPU code executes.
        tree = ast.parse((SOURCES / "larry_nodes.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_FrugalLoRA")
        method = copy.deepcopy(next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "bypass_forward"))
        method.decorator_list = []
        class Tensor:
            def __init__(self, arr): self.arr, self.dtype, self.shape = arr.copy(), arr.dtype, arr.shape
            def to(self, dtype): return Tensor(self.arr.astype(dtype))
            def add_(self, other, alpha): self.arr = (self.arr + other.arr * alpha).astype(self.dtype); return self
        f = SimpleNamespace(linear=lambda xx, ww: Tensor(self.ops.linear(xx.arr, ww.arr)))
        namespace = {"F": f}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), "<pinned Larry bypass method>", "exec"), namespace)
        obj = SimpleNamespace(weights=[Tensor(b), Tensor(a), None], multiplier=1.0, is_conv=False)
        return namespace["bypass_forward"](obj, lambda xx: Tensor(base), Tensor(x)).arr

    def test_single_projection_exact_recommended_upstream(self):
        tp = bypass.TPContext((0,), 0, "test")
        plan = bypass.ProjectionPlan("blocks.0.attn.qkv_proj", "qkv", 8, 12, 2, (4, 4, 4), 0, 1)
        x, a, b = self.values((5, 8)), self.values((2, 8)), self.values((12, 2))
        base = self.values((5, 12))
        module = fake_module(plan, base)
        before = module.weight.tobytes()
        old = module.forward
        handle = bypass._attach(module, a, b, plan, tp, self.ops)
        got, bias = module.forward(x)
        np.testing.assert_array_equal(got.view(np.uint16), self._upstream(base, x, a, b).view(np.uint16))
        self.assertIsNone(bias)
        self.assertEqual(module.base_calls, 1)
        self.assertEqual(module.weight.tobytes(), before)
        self.assertEqual(handle.hits, 1)
        receipt = handle.restore()
        self.assertTrue(receipt["restored"])
        self.assertIs(module.forward, old)
        np.testing.assert_array_equal(module.forward(x)[0], base)

    def test_tp2_qkv_delta_and_fc1_gate_up_rows_exact(self):
        x, a = self.values((3, 8)), self.values((2, 8))
        for role, parts in (("qkv", (4, 4, 4)), ("fc1", (6, 6))):
            b = self.values((12, 2))
            for rank in range(2):
                group = Group((0, 1), rank)
                tp = bypass.TPContext((0, 1), rank, "test", group)
                plan = bypass.ProjectionPlan("module", role, 8, 12, 2, parts, rank, 2)
                base = self.values((3, 6))
                module = fake_module(plan, base)
                handle = bypass._attach(module, a, b, plan, tp, self.ops)
                got = module.forward(x)[0]
                expected = self.ops.add(base, self.ops.linear(self.ops.linear(x, a), b[list(plan.output_rows)]))
                np.testing.assert_array_equal(got, expected)
                self.assertEqual(group.gathers, 0)
                handle.restore()

    def test_row_gather_before_A_then_add_after_base_reduce(self):
        full, a, b = self.values((5, 8)), self.values((2, 8)), self.values((6, 2))
        base = self.values((5, 6)).astype(np.float32)
        for rank in range(2):
            group = Group((0, 1), rank, full)
            tp = bypass.TPContext((0, 1), rank, "test", group)
            plan = bypass.ProjectionPlan("row", "row", 8, 6, 2, (6,), rank, 2)
            module = fake_module(plan, base, tuple_output=False)
            handle = bypass._attach(module, a, b, plan, tp, self.ops)
            got = module.forward(full[:, rank * 4:(rank + 1) * 4])
            expected = self.ops.add(base, self.ops.linear(self.ops.linear(full, a), b))
            np.testing.assert_array_equal(got, expected)
            self.assertEqual(group.gathers, 1)
            self.assertEqual(module.base_calls, 1)
            self.assertEqual(got.dtype, np.float32)
            handle.restore()

    def test_adaln_adds_after_gather_and_preserves_bias_return(self):
        x, a, b = self.values((2, 4)), self.values((2, 4)), self.values((12, 2))
        group = Group((0, 1), 0)
        tp = bypass.TPContext((0, 1), 0, "test", group)
        plan = bypass.ProjectionPlan("adaln", "adaln", 4, 12, 2, (12,), 0, 2)
        base = self.values((2, 12))
        module = fake_module(plan, base, bias=True)
        handle = bypass._attach(module, a, b, plan, tp, self.ops)
        out, returned_bias = module.forward(x)
        np.testing.assert_array_equal(out, self._upstream(base, x, a, b))
        self.assertIsNone(returned_bias)
        self.assertEqual(group.gathers, 0)
        handle.restore()

    def test_refuses_bad_abi_and_changed_restore(self):
        plan = bypass.ProjectionPlan("qkv", "qkv", 8, 12, 2, (4, 4, 4), 0, 1)
        module = fake_module(plan, self.values((3, 12)))
        tp = bypass.TPContext((0,), 0, "test")
        module.return_bias = "yes"
        with self.assertRaises(ValueError): bypass.validate_native_projection(module, plan)
        module.return_bias = True
        module.quant_config = object()
        with self.assertRaises(ValueError): bypass.validate_native_projection(module, plan)
        module.quant_config = None
        handle = bypass._attach(module, self.values((2, 8)), self.values((12, 2)), plan, tp, self.ops)
        module.forward = lambda xx: xx
        with self.assertRaises(RuntimeError): handle.restore()

    def test_cache_disablement_restore_and_refuse_partial_restore(self):
        plan = bypass.ProjectionPlan("adaln", "adaln", 4, 12, 2, (12,), 0, 1)
        module = fake_module(plan, self.values((2, 12)), bias=True)
        tp = bypass.TPContext((0,), 0, "test")
        binding = bypass._attach(module, self.values((2, 4)), self.values((12, 2)), plan, tp, self.ops)
        class Cache:
            clears = 0
            def clear(self): self.clears += 1
        cache = Cache()
        owner = SimpleNamespace(_adaln_cache=None)
        installation = bypass.BypassInstallation([binding], [(owner, "_adaln_cache", cache)], {})
        owner._adaln_cache = object()
        with self.assertRaises(RuntimeError): installation.restore()
        self.assertFalse(binding.restored)
        owner._adaln_cache = None
        receipt = installation.restore()
        self.assertTrue(receipt["restored"])
        self.assertIs(owner._adaln_cache, cache)
        self.assertEqual(cache.clears, 1)

    def test_rank_space_allreduce_can_change_half_rounding(self):
        # No claim that A(x0+x1) with one rounding equals h0+h1 with several.
        # A reproducible finite reduced counterexample is kept as a guard.
        a = self.values((3, 16))
        x = self.values((7, 16))
        full = self.ops.linear(x, a)
        split = (self.ops.linear(x[:, :8], a[:, :8]) + self.ops.linear(x[:, 8:], a[:, 8:])).astype(np.float16)
        self.assertGreater(int(np.count_nonzero(full.view(np.uint16) != split.view(np.uint16))), 0)


if __name__ == "__main__":
    unittest.main()
