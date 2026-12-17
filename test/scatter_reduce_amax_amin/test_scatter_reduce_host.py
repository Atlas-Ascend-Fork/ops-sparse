# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Host-isolated regression tests for scatter_reduce dispatch routing and inplace autograd checks."""

import importlib.util
import subprocess
import sys
import types
import unittest
from pathlib import Path

import torch
from torch.library import Library


def _has_kernel(schema, dispatch_key):
    c_mod = getattr(torch, "_C")
    has_kernel = getattr(c_mod, "_dispatch_has_kernel_for_dispatch_key")
    try:
        return bool(has_kernel(schema, dispatch_key))
    except RuntimeError:
        return False


def _tensor_version(tensor):
    return getattr(tensor, "_version")


def _load_scatter_reduce_module():
    autoloaded = sys.modules.get("cann_ops_sparse.ops.sparse.scatter_reduce_amax_amin.scatter_reduce")
    if autoloaded is not None:
        return autoloaded
    if "cann_ops_sparse.op_builder" not in sys.modules:
        pkg = types.ModuleType("cann_ops_sparse")
        pkg.__path__ = []
        op_builder_mod = types.ModuleType("cann_ops_sparse.op_builder")

        class _StubOpBuilder:
            def __init__(self, name, category="sparse"):
                self.name = name
                self.category = category

            def load(self):
                raise RuntimeError(f"mock extension for {self.name} must be injected in host tests")

        op_builder_mod.OpBuilder = _StubOpBuilder
        sys.modules["cann_ops_sparse"] = pkg
        sys.modules["cann_ops_sparse.op_builder"] = op_builder_mod

    mod_path = (
        Path(__file__).resolve().parents[2] / "sparse/scatter_reduce_amax_amin/torch_extension/scatter_reduce.py"
    )
    spec = importlib.util.spec_from_file_location("_host_scatter_reduce_under_test", mod_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeCpuExt:
    """Simulated extension forwarding amax/amin calls to CPU ATen while recording invocations."""

    def __init__(self):
        self.calls = []
        self.bwd_saved_src = []

    def scatter_reduce_two(self, self_t, dim, index, src, reduce, include_self):
        self.calls.append(("two", reduce))
        return torch.scatter_reduce(self_t, dim, index, src, reduce=reduce, include_self=include_self)

    def scatter_reduce_two_out(self, self_t, dim, index, src, reduce, include_self, out):
        self.calls.append(("two_out", reduce))
        ver_before = _tensor_version(out)
        if out.shape != self_t.shape:
            out.resize_(self_t.shape)
        res = torch.scatter_reduce(
            self_t.detach(), dim, index, src.detach(), reduce=reduce, include_self=include_self
        )
        out.data.copy_(res)
        if _tensor_version(out) == ver_before:
            out.detach().add_(0)
        return out

    def scatter_reduce_inplace_two(self, self_t, dim, index, src, reduce, include_self, bump_version=True):
        self.calls.append(("inplace_two", reduce))
        self_t.data.scatter_reduce_(dim, index, src.detach(), reduce=reduce, include_self=include_self)
        if bump_version:
            self_t.detach().add_(0)
        return self_t

    def scatter_reduce_backward(self, *args):
        grad_output, self_saved, dim, index, src, _, reduce, include_self, need_self, need_src = args
        self.calls.append(("backward", reduce))
        self.bwd_saved_src.append(src.detach().clone())
        with torch.enable_grad():
            x_ref = self_saved.detach().clone().requires_grad_(True)
            s_ref = src.detach().clone().requires_grad_(True)
            y_ref = torch.scatter_reduce(x_ref, dim, index, s_ref, reduce=reduce, include_self=include_self)
            gx_ref, gs_ref = torch.autograd.grad(y_ref, (x_ref, s_ref), grad_output.detach())
        return (gx_ref if need_self else None, gs_ref if need_src else None)

    def clone_strided(self, tensor):
        self.calls.append(("clone_strided",))
        return tensor.clone()


def _install_mock_sum_mean_ops(sum_calls):
    class _MockSumMeanFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, self_t, dim, index, src_t, reduce, include_self, is_inplace):
            sum_calls.append(("sum_mean_fwd", reduce, is_inplace))
            if is_inplace:
                self_t.data.scatter_reduce_(dim, index, src_t.detach(), reduce=reduce, include_self=include_self)
                ctx.mark_dirty(self_t)
                return self_t
            return torch.scatter_reduce(
                self_t.detach(), dim, index, src_t.detach(), reduce=reduce, include_self=include_self
            )

        @staticmethod
        def backward(ctx, grad_out):
            sum_calls.append(("sum_mean_bwd",))
            grads = (grad_out * 2.0, None, None, torch.ones_like(grad_out) * 3.0, None, None, None)
            return grads

    def _sum_two(self_t, dim, index, src_t, reduce, include_self):
        if reduce in ("sum", "mean"):
            return _MockSumMeanFn.apply(self_t, dim, index, src_t, reduce, include_self, False)
        return None

    def _sum_inp(self_t, dim, index, src_t, reduce, include_self):
        if reduce in ("sum", "mean"):
            _MockSumMeanFn.apply(self_t, dim, index, src_t, reduce, include_self, True)
            return True
        return False

    sum_lib = Library("ops_sparse", "FRAGMENT")
    if not _has_kernel("ops_sparse::scatter_reduce_sum_mean_two", "CompositeImplicitAutograd"):
        sum_lib.define(
            "scatter_reduce_sum_mean_two(Tensor self, int dim, Tensor index, Tensor src, "
            "str reduce, bool include_self) -> Tensor?"
        )
        sum_lib.define(
            "scatter_reduce_sum_mean_inplace_two(Tensor(a!) self, int dim, Tensor index, Tensor src, "
            "str reduce, bool include_self) -> bool"
        )
    sum_lib.impl("scatter_reduce_sum_mean_two", _sum_two, "CompositeImplicitAutograd")
    sum_lib.impl("scatter_reduce_sum_mean_inplace_two", _sum_inp, "CompositeImplicitAutograd")
    return sum_lib


def _install_mock_sum_mean_router():
    router_lib = Library("ops_sparse", "FRAGMENT")
    router_lib.define("scatter_reduce_autograd_router_installed() -> bool")
    router_lib.impl("scatter_reduce_autograd_router_installed", lambda: True, "CompositeImplicitAutograd")

    def _route_two(keyset, self_t, dim, index, src_t, reduce, include_self=True):
        if reduce in ("amax", "amin"):
            return torch.ops.ops_sparse.scatter_reduce_amax_amin_two(
                self_t, dim, index, src_t, reduce, include_self
            )
        return torch.ops.ops_sparse.scatter_reduce_sum_mean_two(self_t, dim, index, src_t, reduce, include_self)

    def _route_inp(keyset, self_t, dim, index, src_t, reduce, include_self=True):
        if reduce in ("amax", "amin"):
            return torch.ops.ops_sparse.scatter_reduce_amax_amin_inplace_two(
                self_t, dim, index, src_t, reduce, include_self
            )
        torch.ops.ops_sparse.scatter_reduce_sum_mean_inplace_two(self_t, dim, index, src_t, reduce, include_self)
        return self_t

    ag_lib = Library("aten", "IMPL", "AutogradPrivateUse1")
    ag_lib.impl("scatter_reduce.two", _route_two, with_keyset=True)
    ag_lib.impl("scatter_reduce_.two", _route_inp, with_keyset=True)
    return router_lib, ag_lib, _route_two, _route_inp


def _verify_coexistence_in_fresh_process(order):
    sum_calls = []
    if order == "sum_first":
        sum_lib = _install_mock_sum_mean_ops(sum_calls)
        router_lib, ag_lib, two_cb, inp_cb = _install_mock_sum_mean_router()
        mod = _load_scatter_reduce_module()
        if getattr(mod, "_AUTOGRAD_LIB") is not None:
            raise AssertionError("amax/amin module must not overwrite an existing AutogradPrivateUse1 router")
    else:
        mod = _load_scatter_reduce_module()
        sum_lib = _install_mock_sum_mean_ops(sum_calls)
        router_lib, ag_lib = None, None
        two_cb = getattr(mod, "_scatter_reduce_two_autograd")
        inp_cb = getattr(mod, "_scatter_reduce_inplace_two_autograd")

    fake_ext = _FakeCpuExt()
    setattr(mod, "_SCATTER_REDUCE_EXT", fake_ext)
    keys = torch.DispatchKeySet(torch.DispatchKey.CPU)
    idx = torch.tensor([0, 1], dtype=torch.int64)
    for mode in ("sum", "mean"):
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        s = torch.tensor([3.0, 4.0], requires_grad=True)
        y = two_cb(keys, x, 0, idx, s, mode, include_self=True)
        gx, gs = torch.autograd.grad(y.sum(), (x, s))
        if gx.tolist() != [2.0, 2.0] or gs.tolist() != [3.0, 3.0]:
            raise AssertionError(f"unexpected sum/mean normal grad for {order}/{mode}")
        base = torch.tensor([1.0, 2.0], requires_grad=True)
        yi = inp_cb(keys, base.clone(), 0, idx, s, mode, include_self=True)
        gb, gsi = torch.autograd.grad(yi.sum(), (base, s))
        if gb.tolist() != [2.0, 2.0] or gsi.tolist() != [3.0, 3.0]:
            raise AssertionError(f"unexpected sum/mean inplace grad for {order}/{mode}")
    if len([c for c in sum_calls if c[0] == "sum_mean_bwd"]) != 4 or fake_ext.calls:
        raise AssertionError(f"unexpected sum/mean routing stats for {order}: {sum_calls}, {fake_ext.calls}")
    for mode in ("amax", "amin"):
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        s = torch.tensor([3.0, 1.0], requires_grad=True)
        y = two_cb(keys, x, 0, idx, s, mode, include_self=True)
        torch.autograd.grad(y.sum(), (x, s))
        base = torch.tensor([1.0, 2.0], requires_grad=True)
        yi = inp_cb(keys, base.clone(), 0, idx, s, mode, include_self=True)
        torch.autograd.grad(yi.sum(), (base, s))
    if len([c for c in fake_ext.calls if c[0] == "backward"]) != 4:
        raise AssertionError(f"unexpected amax/amin backward count for {order}: {fake_ext.calls}")
    return sum_lib, router_lib, ag_lib


class TestScatterReduceHostDispatch(unittest.TestCase):
    """Verify selective amax/amin routing and pre-mutation validation without an NPU."""

    @classmethod
    def setUpClass(cls):
        cls.preexisting_lib = None
        if not _has_kernel("aten::scatter_reduce.two", "PrivateUse1"):
            cls.preexisting_lib = Library("aten", "IMPL", "PrivateUse1")
            cls.preexisting_lib.impl("scatter_reduce.two", lambda *args, **kwargs: None)
            cls.preexisting_lib.impl("scatter_reduce.two_out", lambda *args, **kwargs: None)
            cls.preexisting_lib.impl("scatter_reduce_.two", lambda *args, **kwargs: None)
        cls.mod = _load_scatter_reduce_module()

    def setUp(self):
        self.fake_ext = _FakeCpuExt()
        self.orig_get_ext = getattr(self.mod, "_get_ext")
        setattr(self.mod, "_get_ext", lambda: self.fake_ext)

    def tearDown(self):
        setattr(self.mod, "_get_ext", self.orig_get_ext)

    def test_existing_privateuse1_backend_not_overwritten(self):
        self.assertIsNone(getattr(self.mod, "_PRIVATEUSE1_LIB"))
        c_mod = getattr(torch, "_C")
        has_kernel = getattr(c_mod, "_dispatch_has_kernel_for_dispatch_key")
        for schema in (
            "aten::scatter_reduce.two",
            "aten::scatter_reduce.two_out",
            "aten::scatter_reduce_.two",
        ):
            self.assertTrue(has_kernel(schema, "PrivateUse1"))
            self.assertTrue(has_kernel(schema, "AutogradPrivateUse1"))

    def test_other_modes_preserve_backend_across_normal_inplace_and_out(self):
        keys = torch.DispatchKeySet(torch.DispatchKey.CPU)
        two_cb = getattr(self.mod, "_scatter_reduce_two_autograd")
        out_cb = getattr(self.mod, "_scatter_reduce_two_out_autograd")
        inp_cb = getattr(self.mod, "_scatter_reduce_inplace_two_autograd")

        x = torch.tensor([1.0, 2.0, 3.0])
        s = torch.tensor([4.0, 5.0])
        idx = torch.tensor([0, 2], dtype=torch.int64)

        for mode in ("sum", "prod", "mean"):
            ref = torch.scatter_reduce(x, 0, idx, s, reduce=mode, include_self=True)
            y_fn = two_cb(keys, x, 0, idx, s, mode, include_self=True)
            self.assertTrue(torch.equal(y_fn, ref))

            y_out = torch.empty_like(x)
            ret_out = out_cb(keys, x, 0, idx, s, mode, include_self=True, out=y_out)
            self.assertIs(ret_out, y_out)
            self.assertTrue(torch.equal(y_out, ref))

            y_in = x.clone()
            ret_in = inp_cb(keys, y_in, 0, idx, s, mode, include_self=True)
            self.assertIs(ret_in, y_in)
            self.assertTrue(torch.equal(y_in, ref))

            # Autograd for sum/prod/mean remains functional through AutogradOther
            xg = x.clone().requires_grad_(True)
            sg = s.clone().requires_grad_(True)
            yg = two_cb(keys, xg, 0, idx, sg, mode, include_self=True)
            gx, gs = torch.autograd.grad(yg.sum(), (xg, sg))
            ref_x = x.clone().requires_grad_(True)
            ref_s = s.clone().requires_grad_(True)
            ref_y = torch.scatter_reduce(ref_x, 0, idx, ref_s, reduce=mode, include_self=True)
            ref_gx, ref_gs = torch.autograd.grad(ref_y.sum(), (ref_x, ref_s))
            torch.testing.assert_close(gx, ref_gx)
            torch.testing.assert_close(gs, ref_gs)

        self.assertEqual(self.fake_ext.calls, [])

    def test_amax_amin_route_to_extension_across_all_entries(self):
        keys = torch.DispatchKeySet(torch.DispatchKey.CPU)
        two_cb = getattr(self.mod, "_scatter_reduce_two_autograd")
        out_cb = getattr(self.mod, "_scatter_reduce_two_out_autograd")
        inp_cb = getattr(self.mod, "_scatter_reduce_inplace_two_autograd")

        x = torch.tensor([1.0, 2.0])
        s = torch.tensor([3.0])
        idx = torch.tensor([0], dtype=torch.int64)

        for mode in ("amax", "amin"):
            ref = torch.scatter_reduce(x, 0, idx, s, reduce=mode, include_self=True)
            self.assertTrue(torch.equal(two_cb(keys, x, 0, idx, s, mode, include_self=True), ref))
            y_out = torch.empty_like(x)
            out_cb(keys, x, 0, idx, s, mode, include_self=True, out=y_out)
            self.assertTrue(torch.equal(y_out, ref))
            y_in = x.clone()
            inp_cb(keys, y_in, 0, idx, s, mode, include_self=True)
            self.assertTrue(torch.equal(y_in, ref))

        self.assertEqual(
            self.fake_ext.calls,
            [
                ("two", "amax"),
                ("two_out", "amax"),
                ("inplace_two", "amax"),
                ("two", "amin"),
                ("two_out", "amin"),
                ("inplace_two", "amin"),
            ],
        )

    def test_inplace_autograd_validation_runs_before_mutation(self):
        keys = torch.DispatchKeySet(torch.DispatchKey.CPU)
        inp_cb = getattr(self.mod, "_scatter_reduce_inplace_two_autograd")

        for mode in ("amax", "amin"):
            self.fake_ext.calls.clear()
            base = torch.tensor([1.0, 2.0], requires_grad=True)
            non_leaf = base.clone()
            idx = torch.tensor([0], dtype=torch.int64)
            src = torch.tensor([9.0, 7.0])
            with self.assertRaisesRegex(RuntimeError, "src.shape == index.shape"):
                inp_cb(keys, non_leaf, 0, idx, src, mode, include_self=True)
            self.assertEqual(self.fake_ext.calls, [])
            self.assertTrue(torch.equal(non_leaf.detach(), torch.tensor([1.0, 2.0])))

    def test_inplace_autograd_view_of_leaf_preserves_data_and_version(self):
        keys = torch.DispatchKeySet(torch.DispatchKey.CPU)
        inp_cb = getattr(self.mod, "_scatter_reduce_inplace_two_autograd")
        idx = torch.tensor([0, 1], dtype=torch.int64)
        src = torch.tensor([9.0, 8.0])

        for mode in ("amax", "amin"):
            self.fake_ext.calls.clear()
            base = torch.tensor([1.0, 2.0], requires_grad=True)
            view = base[:]
            with self.assertRaisesRegex(RuntimeError, "view of a leaf Variable"):
                inp_cb(keys, view, 0, idx, src, mode, include_self=True)
            self.assertEqual(self.fake_ext.calls, [])
            self.assertEqual(base.detach().tolist(), [1.0, 2.0])
            self.assertEqual(_tensor_version(base), 0)
            self.assertEqual(_tensor_version(view), 0)

            base_ng = torch.tensor([1.0, 2.0], requires_grad=True)
            with torch.no_grad():
                view_ng = base_ng[:]
            with self.assertRaisesRegex(RuntimeError, "no_grad mode"):
                inp_cb(keys, view_ng, 0, idx, src, mode, include_self=True)
            self.assertEqual(self.fake_ext.calls, [])
            self.assertEqual(base_ng.detach().tolist(), [1.0, 2.0])
            self.assertEqual(_tensor_version(base_ng), 0)

    def test_inplace_autograd_shared_storage_src_snapshots_before_write(self):
        keys = torch.DispatchKeySet(torch.DispatchKey.CPU)
        inp_cb = getattr(self.mod, "_scatter_reduce_inplace_two_autograd")

        for mode in ("amax", "amin"):
            self.fake_ext.calls.clear()
            self.fake_ext.bwd_saved_src.clear()
            base = torch.tensor([1.0, 5.0], requires_grad=True)
            x = base.clone()
            idx = torch.tensor([0, 0], dtype=torch.int64)
            y = inp_cb(keys, x, 0, idx, x, mode, include_self=True)
            (g_base,) = torch.autograd.grad(y.sum(), (base,))

            ref_base = torch.tensor([1.0, 5.0], requires_grad=True)
            ref_y = torch.scatter_reduce(ref_base, 0, idx, ref_base, reduce=mode, include_self=True)
            (ref_g,) = torch.autograd.grad(ref_y.sum(), (ref_base,))

            torch.testing.assert_close(y.detach(), ref_y.detach())
            torch.testing.assert_close(g_base, ref_g)
            self.assertEqual(self.fake_ext.calls.count(("clone_strided",)), 2)
            self.assertTrue(torch.equal(self.fake_ext.bwd_saved_src[0], torch.tensor([1.0, 5.0])))

        # Verify overlapping slice views sharing underlying storage.
        base2 = torch.tensor([1.0, 5.0, 2.0], requires_grad=True)
        buf = base2.clone()
        idx2 = torch.tensor([0, 1], dtype=torch.int64)
        self.fake_ext.calls.clear()
        self.fake_ext.bwd_saved_src.clear()
        y2 = inp_cb(keys, buf[:2], 0, idx2, buf[1:3], "amax", include_self=True)
        (g_base2,) = torch.autograd.grad(y2.sum(), (base2,))

        ref2 = torch.tensor([1.0, 5.0, 2.0], requires_grad=True)
        ref_y2 = torch.scatter_reduce(ref2[:2], 0, idx2, ref2[1:3], reduce="amax", include_self=True)
        (ref_g2,) = torch.autograd.grad(ref_y2.sum(), (ref2,))

        torch.testing.assert_close(y2.detach(), ref_y2.detach())
        torch.testing.assert_close(g_base2, ref_g2)
        self.assertEqual(self.fake_ext.calls.count(("clone_strided",)), 2)
        self.assertTrue(torch.equal(self.fake_ext.bwd_saved_src[0], torch.tensor([5.0, 2.0])))

    def test_inplace_autograd_disjoint_shared_storage_avoids_extra_clone(self):
        keys = torch.DispatchKeySet(torch.DispatchKey.CPU)
        inp_cb = getattr(self.mod, "_scatter_reduce_inplace_two_autograd")
        may_overlap = getattr(self.mod, "_may_overlap")

        idx = torch.tensor([0, 1], dtype=torch.int64)
        for mode in ("amax", "amin"):
            self.fake_ext.calls.clear()
            self.fake_ext.bwd_saved_src.clear()
            base = torch.tensor([1.0, 5.0, 2.0, 4.0], requires_grad=True)
            buf = base.clone()
            self.assertFalse(may_overlap(buf[:2], buf[2:]))
            y = inp_cb(keys, buf[:2], 0, idx, buf[2:], mode, include_self=True)
            (g_base,) = torch.autograd.grad(y.sum(), (base,))

            ref = torch.tensor([1.0, 5.0, 2.0, 4.0], requires_grad=True)
            ref_y = torch.scatter_reduce(ref[:2], 0, idx, ref[2:], reduce=mode, include_self=True)
            (ref_g,) = torch.autograd.grad(ref_y.sum(), (ref,))

            torch.testing.assert_close(y.detach(), ref_y.detach())
            torch.testing.assert_close(g_base, ref_g)
            self.assertEqual(self.fake_ext.calls.count(("clone_strided",)), 1)
            self.assertTrue(torch.equal(self.fake_ext.bwd_saved_src[0], torch.tensor([2.0, 4.0])))

        # Verify transposed disjoint row views and interleaved column views.
        mat = torch.arange(16, dtype=torch.float32).view(4, 4)
        self.assertFalse(may_overlap(mat[:2], mat[2:]))
        self.assertFalse(may_overlap(mat[:2].t(), mat[2:].t()))
        self.assertTrue(may_overlap(mat[:, :2], mat[:, 2:]))
        self.assertTrue(may_overlap(mat[:3], mat[2:]))

    def test_no_grad_inplace_and_out_version_counter_semantics(self):
        keys = torch.DispatchKeySet(torch.DispatchKey.CPU)
        inp_cb = getattr(self.mod, "_scatter_reduce_inplace_two_autograd")
        out_cb = getattr(self.mod, "_scatter_reduce_two_out_autograd")

        idx = torch.tensor([0], dtype=torch.int64)
        src = torch.tensor([9.0])

        # Repro: no_grad inplace write must bump version so backward detects stale saved tensor.
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        z = x.square().sum()
        with torch.no_grad():
            inp_cb(keys, x, 0, idx, src, "amax", include_self=True)
        self.assertEqual(_tensor_version(x), 1)
        self.assertEqual(x.detach().tolist(), [9.0, 2.0])
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            z.backward()

        # Grad-enabled inplace must bump version exactly once (mark_dirty only, no double bump).
        base = torch.tensor([1.0, 2.0], requires_grad=True)
        nx = base.clone()
        v0 = _tensor_version(nx)
        y = inp_cb(keys, nx, 0, idx, src, "amax", include_self=True)
        self.assertEqual(_tensor_version(nx) - v0, 1)
        (g_base,) = torch.autograd.grad(y.sum(), (base,))
        self.assertEqual(g_base.tolist(), [0.0, 1.0])

        # Same-size and resized output tensors must each bump version exactly once.
        out_same = torch.tensor([1.0, 2.0], requires_grad=True)
        z_out = out_same.square().sum()
        out_diff = torch.tensor([1.0])
        with torch.no_grad():
            out_cb(keys, torch.tensor([1.0, 2.0]), 0, idx, src, "amax", include_self=True, out=out_same)
            out_cb(keys, torch.tensor([1.0, 2.0]), 0, idx, src, "amax", include_self=True, out=out_diff)
        self.assertEqual(_tensor_version(out_same), 1)
        self.assertEqual(_tensor_version(out_diff), 1)
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            z_out.backward()

    def test_coexistence_with_sum_mean_autograd_both_load_orders(self):
        script_path = Path(__file__).resolve()
        for order in ("amax_first", "sum_first"):
            cmd = [
                sys.executable,
                "-c",
                (
                    "import importlib.util; "
                    f"spec = importlib.util.spec_from_file_location('_coex', {str(script_path)!r}); "
                    "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                    f"m._verify_coexistence_in_fresh_process({order!r})"
                ),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"order={order} failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
