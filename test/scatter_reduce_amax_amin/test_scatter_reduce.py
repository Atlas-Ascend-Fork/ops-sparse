# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Standalone PyTorch NPU smoke and contract tests for scatter_reduce (amax / amin)."""

import itertools
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import cann_ops_sparse  # noqa: F401
import torch

import torch_npu  # noqa: F401

_ACL_FORMAT_FRACTAL_NZ = 29


def _high_rank_raw(sizes, step):
    sizes = sizes.copy()
    sizes[-1] *= step
    return torch.randint(-2, 3, sizes).float()


def _high_rank_transfer(tensor, sizes, step, device):
    return tensor.flatten().to(device)[::step].view(sizes)


def _run_high_rank_case(device, raw_inputs, shapes, step, dim, reduce, include_self, inplace, grad):
    self_raw, index_raw, src_raw = raw_inputs
    shape, source_shape = shapes
    a = _high_rank_transfer(self_raw, shape, step, device)
    b = _high_rank_transfer(index_raw, source_shape, step, device)
    c = _high_rank_transfer(src_raw, source_shape, step, device)
    a.requires_grad_(not inplace)
    c.requires_grad_()
    if inplace:
        # A contiguous self with src gradients requires the high-rank snapshot.
        a = self_raw.flatten()[::step].contiguous().to(device).view(shape)
        result = a.scatter_reduce_(dim, b, c, reduce=reduce, include_self=include_self)
    else:
        result = torch.scatter_reduce(a, dim, b, c, reduce=reduce, include_self=include_self)
    g = grad.flatten().to(device).view(grad.shape)
    targets = (c,) if inplace else (a, c)
    outputs = (result, *torch.autograd.grad(result, targets, g))
    return [tensor.detach().flatten().cpu() for tensor in outputs]


def _run_high_rank_nonleaf_case(test, device, shape, reduce):
    base = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
    flat_work = base * 1.0
    work = flat_work.view(shape)
    src_base = torch.tensor([5.0, 1.0, 2.0, 6.0], device=device, requires_grad=True)
    src = src_base.view(shape)
    index = torch.zeros(4, dtype=torch.int64, device=device).view(shape)
    saved = flat_work.square().sum()
    result = work.scatter_reduce_(0, index, src, reduce=reduce, include_self=True)
    test.assertIs(result, work)
    with test.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
        torch.autograd.grad(saved, (base,))
    grads = torch.autograd.grad(result.flatten().sum(), (base, src_base))
    outputs = (result, *grads)
    return [tensor.detach().flatten().cpu() for tensor in outputs]


def _find_sum_mean_torch_adapter():
    env_path = os.environ.get("OPS_SPARSE_SCATTER_TORCH_LIB", "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build" / "torch_npu" / "libops_sparse_scatter_torch.so",
        repo_root / "output" / "lib64" / "libops_sparse_scatter_torch.so",
    ]
    for env_dir in ("OPS_SPARSE_LIB_DIR", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        root = os.environ.get(env_dir, "").strip()
        if root:
            candidates.append(Path(root) / "libops_sparse_scatter_torch.so")
            candidates.append(Path(root) / "lib64" / "libops_sparse_scatter_torch.so")
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _run_real_coexistence_worker(order, adapter_lib):
    script = """
import sys, torch, torch_npu
order, adapter_lib = sys.argv[1], sys.argv[2]
if order == "sum_first":
    torch.ops.load_library(adapter_lib)
    import cann_ops_sparse
else:
    import cann_ops_sparse
    torch.ops.load_library(adapter_lib)
dev = torch.device("npu:0")
torch.npu.set_device(dev)
torch.manual_seed(2026)
x0 = torch.randn((8, 16), dtype=torch.float32)
s0 = torch.randn((16, 16), dtype=torch.float32)
idx0 = torch.randint(0, 8, (16, 16), dtype=torch.int64)
go0 = torch.randn((8, 16), dtype=torch.float32)
for mode in ("sum", "mean", "amax", "amin"):
    for inc in (True, False):
        xc, sc = x0.clone().requires_grad_(True), s0.clone().requires_grad_(True)
        yc = torch.scatter_reduce(xc, 0, idx0, sc, reduce=mode, include_self=inc)
        gxc, gsc = torch.autograd.grad(yc, (xc, sc), go0)
        xn = x0.to(dev).requires_grad_(True)
        sn = s0.to(dev).requires_grad_(True)
        yn = torch.scatter_reduce(xn, 0, idx0.to(dev), sn, reduce=mode, include_self=inc)
        gxn, gsn = torch.autograd.grad(yn, (xn, sn), go0.to(dev))
        torch.testing.assert_close(yn.detach().cpu(), yc.detach(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(gxn.cpu(), gxc, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(gsn.cpu(), gsc, rtol=1e-4, atol=1e-4)

        bc, sic = x0.clone().requires_grad_(True), s0.clone().requires_grad_(True)
        yic = bc.clone().scatter_reduce_(0, idx0, sic, reduce=mode, include_self=inc)
        gbc, gsic = torch.autograd.grad(yic, (bc, sic), go0)
        bn = x0.to(dev).requires_grad_(True)
        sin = s0.to(dev).requires_grad_(True)
        yin = bn.clone().scatter_reduce_(0, idx0.to(dev), sin, reduce=mode, include_self=inc)
        gbn, gsin = torch.autograd.grad(yin, (bn, sin), go0.to(dev))
        torch.testing.assert_close(yin.detach().cpu(), yic.detach(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(gbn.cpu(), gbc, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(gsin.cpu(), gsic, rtol=1e-4, atol=1e-4)
"""
    return subprocess.run(
        [sys.executable, "-c", script, order, adapter_lib], capture_output=True, text=True, check=False
    )


def _nz_to_cpu(base_nz, transposed):
    cpu_base = torch_npu.npu_format_cast(base_nz, torch_npu.Format.ND).cpu()
    return cpu_base.transpose(-2, -1) if transposed else cpu_base


def _assert_fractal_nz_inplace_and_out(device, inputs, refs, cfg):
    x_cpu, s_cpu, idx_cpu, go_nz = inputs
    yc, gxc, gsc = refs
    reduce, transposed = cfg
    s_nz = torch_npu.npu_format_cast(s_cpu.to(device), _ACL_FORMAT_FRACTAL_NZ)
    s_view = s_nz.transpose(-2, -1) if transposed else s_nz

    inp_nz = torch_npu.npu_format_cast(x_cpu.to(device), _ACL_FORMAT_FRACTAL_NZ)
    inp_view = inp_nz.transpose(-2, -1) if transposed else inp_nz
    with torch.no_grad():
        inp_view.scatter_reduce_(0, idx_cpu.to(device), s_view.detach(), reduce=reduce, include_self=True)
    assert torch_npu.get_npu_format(inp_nz) == _ACL_FORMAT_FRACTAL_NZ
    torch.testing.assert_close(_nz_to_cpu(inp_nz, transposed), yc.detach(), rtol=0.0, atol=0.0)

    if not transposed:
        # Grad-enabled inplace on a FRACTAL_NZ tensor must snapshot in ND and compute matching gradients.
        base_nd = x_cpu.to(device).detach().clone().requires_grad_(True)
        inp_grad = base_nd + 0
        with torch.no_grad():
            inp_grad.data = torch_npu.npu_format_cast(inp_grad.data, _ACL_FORMAT_FRACTAL_NZ)
        s_grad = torch_npu.npu_format_cast(s_cpu.to(device), _ACL_FORMAT_FRACTAL_NZ).detach().requires_grad_(True)
        y_inp = inp_grad.scatter_reduce_(0, idx_cpu.to(device), s_grad, reduce=reduce, include_self=True)
        g_base, g_s = torch.autograd.grad(y_inp, (base_nd, s_grad), go_nz)
        torch.testing.assert_close(g_base.cpu(), gxc, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(g_s.cpu(), gsc, rtol=1e-3, atol=1e-3)

    out_nz = torch_npu.npu_format_cast(torch.zeros_like(x_cpu, device=device), _ACL_FORMAT_FRACTAL_NZ)
    out_view = out_nz.transpose(-2, -1) if transposed else out_nz
    xn_det = torch_npu.npu_format_cast(x_cpu.to(device), _ACL_FORMAT_FRACTAL_NZ)
    xn_view = xn_det.transpose(-2, -1) if transposed else xn_det
    torch.scatter_reduce(
        xn_view, 0, idx_cpu.to(device), s_view.detach(), reduce=reduce, include_self=True, out=out_view
    )
    assert torch_npu.get_npu_format(out_nz) == _ACL_FORMAT_FRACTAL_NZ
    torch.testing.assert_close(_nz_to_cpu(out_nz, transposed), yc.detach(), rtol=0.0, atol=0.0)


def _make_sample_tensors(dtype, idx_dtype):
    if dtype == torch.bool:
        x_cpu = torch.randint(0, 2, (8, 16), dtype=torch.int64).bool()
        s_cpu = torch.randint(0, 2, (32, 16), dtype=torch.int64).bool()
    elif dtype.is_floating_point:
        x_cpu = torch.randn((8, 16), dtype=dtype)
        s_cpu = torch.randn((32, 16), dtype=dtype)
    else:
        x_cpu = torch.randint(0, 50, (8, 16), dtype=dtype)
        s_cpu = torch.randint(0, 50, (32, 16), dtype=dtype)
    i_cpu = torch.randint(0, 8, (32, 16), dtype=idx_dtype)
    return x_cpu, s_cpu, i_cpu


def _assert_all_entries_match(case, device, dtype, idx_dtype, reduce, include_self):
    x_cpu, s_cpu, i_cpu = _make_sample_tensors(dtype, idx_dtype)
    ref = torch.scatter_reduce(x_cpu, 0, i_cpu.long(), s_cpu, reduce=reduce, include_self=include_self)

    x_npu = x_cpu.to(device)
    s_npu = s_cpu.to(device)
    i_npu = i_cpu.to(device)

    out_fn = torch.scatter_reduce(x_npu, 0, i_npu, s_npu, reduce=reduce, include_self=include_self)
    case.assertTrue(torch.equal(out_fn.cpu(), ref))

    out_buf = torch.empty_like(x_npu)
    ret_out = torch.scatter_reduce(
        x_npu, 0, i_npu, s_npu, reduce=reduce, include_self=include_self, out=out_buf
    )
    case.assertIs(ret_out, out_buf)
    case.assertTrue(torch.equal(out_buf.cpu(), ref))

    inp_buf = x_npu.clone()
    ret_inp = inp_buf.scatter_reduce_(0, i_npu, s_npu, reduce=reduce, include_self=include_self)
    case.assertIs(ret_inp, inp_buf)
    case.assertTrue(torch.equal(inp_buf.cpu(), ref))


def _assert_oob_rejected(case, x_npu, s_npu, i_npu, dim, reduce):
    orig = x_npu.detach().cpu().clone()
    with case.assertRaisesRegex(RuntimeError, "out of bounds"):
        torch.scatter_reduce(x_npu, dim, i_npu, s_npu, reduce=reduce, include_self=True)

    inp = x_npu.clone()
    with case.assertRaisesRegex(RuntimeError, "out of bounds"):
        inp.scatter_reduce_(dim, i_npu, s_npu, reduce=reduce, include_self=True)
    case.assertTrue(torch.equal(inp.cpu(), orig))

    out = torch.full_like(x_npu, -99.0)
    with case.assertRaisesRegex(RuntimeError, "out of bounds"):
        torch.scatter_reduce(x_npu, dim, i_npu, s_npu, reduce=reduce, include_self=True, out=out)
    case.assertTrue(torch.equal(out.cpu(), torch.full_like(orig, -99.0)))


_BEFORE_AFTER_PROBE = """
import json
import os
import torch
import torch_npu

# A standalone TorchNPU installation needs the same backend in this fresh
# process as in the parent. Load it before collecting the reference results.
adapter = os.environ.get("OPS_SPARSE_SCATTER_TORCH_LIB")
if adapter:
    torch.ops.load_library(adapter)

c_mod = getattr(torch, "_C")
has_kernel = getattr(c_mod, "_dispatch_has_kernel_for_dispatch_key")

def run_modes(dev):
    x = torch.tensor([1.0, 2.0, 3.0], device=dev)
    s = torch.tensor([4.0, 5.0], device=dev)
    idx = torch.tensor([0, 2], device=dev, dtype=torch.int64)
    res = {}
    for mode in ("sum", "prod", "mean"):
        y_fn = torch.scatter_reduce(x, 0, idx, s, reduce=mode, include_self=True)
        y_out = torch.empty_like(x)
        torch.scatter_reduce(x, 0, idx, s, reduce=mode, include_self=True, out=y_out)
        y_in = x.clone()
        y_in.scatter_reduce_(0, idx, s, reduce=mode, include_self=True)
        res[mode] = [y_fn.cpu().tolist(), y_out.cpu().tolist(), y_in.cpu().tolist()]
    return res

cpu_ref = run_modes("cpu")
before = run_modes("npu:0")
import cann_ops_sparse
ag_after = bool(has_kernel("aten::scatter_reduce.two", "AutogradPrivateUse1"))
after = run_modes("npu:0")
x = torch.tensor([1.0, 2.0, 3.0], device="npu:0")
s = torch.tensor([4.0, 5.0], device="npu:0")
idx = torch.tensor([0, 2], device="npu:0", dtype=torch.int64)
amax_out = torch.scatter_reduce(x, 0, idx, s, reduce="amax", include_self=True).cpu().tolist()
amin_out = torch.scatter_reduce(x, 0, idx, s, reduce="amin", include_self=True).cpu().tolist()
print(json.dumps({
    "ag_after": ag_after, "cpu_ref": cpu_ref,
    "before": before, "after": after, "amax": amax_out, "amin": amin_out,
}))
"""


class TestScatterReduceAmaxAminNpu(unittest.TestCase):
    """Verify PrivateUse1/AutogradPrivateUse1 registration, dtypes, tie gradients, and edge contracts."""

    def setUp(self):
        if not torch.npu.is_available():
            self.skipTest("NPU device is not available")
        self.device = "npu:0"

    def test_dispatcher_registration(self):
        c_mod = getattr(torch, "_C")
        has_kernel = getattr(c_mod, "_dispatch_has_kernel_for_dispatch_key")
        for schema in (
            "aten::scatter_reduce.two",
            "aten::scatter_reduce.two_out",
            "aten::scatter_reduce_.two",
        ):
            self.assertTrue(has_kernel(schema, "PrivateUse1"))
            self.assertTrue(has_kernel(schema, "AutogradPrivateUse1"))

    def test_other_reduce_modes_preserved_before_and_after_import(self):
        env = dict(os.environ)
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        proc = subprocess.run(
            [sys.executable, "-c", _BEFORE_AFTER_PROBE],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload["ag_after"])
        self.assertEqual(payload["before"], payload["after"])
        self.assertEqual(payload["after"]["sum"], payload["cpu_ref"]["sum"])
        self.assertEqual(payload["after"]["prod"], payload["cpu_ref"]["prod"])
        self.assertEqual(payload["after"]["mean"][0], payload["cpu_ref"]["mean"][0])
        self.assertEqual(payload["after"]["mean"][2], payload["cpu_ref"]["mean"][2])
        self.assertEqual(payload["amax"], [4.0, 2.0, 5.0])
        self.assertEqual(payload["amin"], [1.0, 2.0, 3.0])

    def test_high_rank_inplace_source_alias(self):
        for rank, reduce in itertools.product((9, 16), ("amax", "amin")):
            with self.subTest(rank=rank, reduce=reduce):
                shape = (2,) * rank
                src = torch.arange(1, 2 ** rank + 1, dtype=torch.float32).reshape(shape)
                # Both rows must read the original source when it aliases the output.
                swap = torch.ones(shape, dtype=torch.int64)
                swap[1].zero_()
                aliased = src.to(self.device)
                aliased.scatter_reduce_(0, swap.to(self.device), aliased, reduce, include_self=False)
                torch.testing.assert_close(aliased.cpu(), src.flip(0), rtol=0, atol=0)

    def test_inplace_autograd_shape_mismatch_preserves_input(self):
        for reduce in ("amax", "amin"):
            base = torch.tensor([1.0, 2.0], device=self.device, requires_grad=True)
            self_t = base.clone()
            idx = torch.tensor([0], device=self.device, dtype=torch.int64)
            src = torch.tensor([9.0, 7.0], device=self.device, requires_grad=True)
            with self.assertRaisesRegex(RuntimeError, "src.shape == index.shape"):
                self_t.scatter_reduce_(0, idx, src, reduce=reduce, include_self=True)
            self.assertTrue(torch.equal(self_t.detach().cpu(), torch.tensor([1.0, 2.0])))

    def test_out_of_bounds_index_raises_and_preserves_inputs(self):
        x = torch.tensor([1.0, 2.0], device=self.device)
        s = torch.tensor([3.0], device=self.device)
        for reduce, idx_dtype in itertools.product(("amax", "amin"), (torch.int64, torch.int32)):
            _assert_oob_rejected(self, x, s, torch.tensor([2], device=self.device, dtype=idx_dtype), 0, reduce)
            _assert_oob_rejected(self, x, s, torch.tensor([-1], device=self.device, dtype=idx_dtype), 0, reduce)

        s2 = torch.tensor([3.0, 4.0], device=self.device)
        _assert_oob_rejected(self, x, s2, torch.tensor([0, 2], device=self.device, dtype=torch.int64), 0, "amax")
        _assert_oob_rejected(self, x, s2, torch.tensor([-1, 0], device=self.device, dtype=torch.int64), 0, "amin")

        # Mutated cached index tensor must invalidate bounds cache
        idx_mut = torch.tensor([0], device=self.device, dtype=torch.int64)
        ok = torch.scatter_reduce(x, 0, idx_mut, s, reduce="amax", include_self=True)
        self.assertEqual(ok.cpu().tolist(), [3.0, 2.0])
        idx_mut.fill_(2)
        _assert_oob_rejected(self, x, s, idx_mut, 0, "amax")

        # 0-D scalar index bounds [0, 1) and strided gap protection
        xs = torch.tensor(1.0, device=self.device)
        ss = torch.tensor(3.0, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "out of bounds"):
            torch.scatter_reduce(xs, 0, torch.tensor(1, device=self.device), ss, reduce="amax")
        with self.assertRaisesRegex(RuntimeError, "out of bounds"):
            torch.scatter_reduce(xs, 0, torch.tensor(-1, device=self.device), ss, reduce="amin")

        idx_storage = torch.tensor([0, 99, 1, -5], device=self.device, dtype=torch.int64)
        idx_view = idx_storage[::2]
        out_view = torch.scatter_reduce(x, 0, idx_view, s2, reduce="amax", include_self=True)
        self.assertEqual(out_view.cpu().tolist(), [3.0, 4.0])

    def test_subword_unaligned_slice_large_gm_path(self):
        n_dim = 10001
        end_idx = n_dim + 1
        idx_cpu = torch.tensor([0, n_dim - 1, 0], dtype=torch.int64)
        idx_npu = idx_cpu.to(self.device)
        dtypes = (torch.bfloat16, torch.float16, torch.int16, torch.int8, torch.uint8, torch.bool)
        for dtype in dtypes:
            sentinel = True if dtype == torch.bool else 19
            init_val = False if dtype == torch.bool else 5
            src_vals = [True, False, True] if dtype == torch.bool else [30, 1, 25]
            buf_cpu = torch.full((n_dim + 4,), init_val, dtype=dtype)
            buf_cpu[0] = sentinel
            buf_cpu[end_idx:] = sentinel
            src_cpu = torch.tensor(src_vals, dtype=dtype)
            ref_max = torch.scatter_reduce(
                buf_cpu[1:end_idx], 0, idx_cpu, src_cpu, reduce="amax", include_self=True
            )
            ref_min = torch.scatter_reduce(ref_max, 0, idx_cpu, src_cpu, reduce="amin", include_self=False)

            buf_npu = buf_cpu.to(self.device)
            view_npu = buf_npu[1:end_idx]
            src_npu = src_cpu.to(self.device)
            self.assertEqual(view_npu.storage_offset(), 1)
            torch.scatter_reduce(view_npu.clone(), 0, idx_npu, src_npu, reduce="amax", include_self=True, out=view_npu)
            self.assertTrue(torch.equal(view_npu.cpu(), ref_max))
            view_npu.scatter_reduce_(0, idx_npu, src_npu, reduce="amin", include_self=False)
            self.assertTrue(torch.equal(view_npu.cpu(), ref_min))
            buf_after = buf_npu.cpu()
            self.assertEqual(buf_after[0].item(), sentinel)
            self.assertTrue(torch.all(buf_after[end_idx:] == sentinel))

    def test_pytorch210_tie_anchor_backward(self):
        for reduce in ("amax", "amin"):
            for dtype in (torch.float32, torch.float64):
                x_cpu = torch.tensor([2.0], dtype=dtype, requires_grad=True)
                s_cpu = torch.tensor([2.0, 2.0], dtype=dtype, requires_grad=True)
                i_cpu = torch.tensor([0, 0], dtype=torch.int64)
                y_cpu = torch.scatter_reduce(x_cpu, 0, i_cpu, s_cpu, reduce=reduce, include_self=False)
                gx_cpu, gs_cpu = torch.autograd.grad(y_cpu, (x_cpu, s_cpu), torch.ones_like(y_cpu))

                x_npu = x_cpu.detach().to(self.device).requires_grad_(True)
                s_npu = s_cpu.detach().to(self.device).requires_grad_(True)
                i_npu = i_cpu.to(self.device)
                y_npu = torch.scatter_reduce(x_npu, 0, i_npu, s_npu, reduce=reduce, include_self=False)
                gx_npu, gs_npu = torch.autograd.grad(y_npu, (x_npu, s_npu), torch.ones_like(y_npu))

                torch.testing.assert_close(y_npu.cpu(), y_cpu, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(gx_npu.cpu(), gx_cpu, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(gs_npu.cpu(), gs_cpu, rtol=1e-5, atol=1e-6)

    def test_supported_dtypes_and_entries(self):
        dtypes = (
            torch.float32,
            torch.bfloat16,
            torch.float16,
            torch.float64,
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.bool,
        )
        combo_list = list(itertools.product((torch.int64, torch.int32), ("amax", "amin"), (True, False)))
        for dtype in dtypes:
            for idx_dtype, reduce, include_self in combo_list:
                _assert_all_entries_match(self, self.device, dtype, idx_dtype, reduce, include_self)

    def test_empty_source_with_nonzero_offset(self):
        for mode in ("amax", "amin"):
            x = torch.ones((2, 1), device=self.device, requires_grad=True)
            src = torch.empty((0, 2), device=self.device)[:, 1:].requires_grad_()
            idx = torch.empty((0, 2), device=self.device, dtype=torch.long)[:, 1:]
            self.assertGreater(src.storage_offset(), 0)
            y = torch.scatter_reduce(x, 0, idx, src, reduce=mode, include_self=False)
            gx, gs = torch.autograd.grad(y, (x, src), torch.ones_like(y))
            torch.testing.assert_close(y.cpu(), torch.ones(2, 1))
            torch.testing.assert_close(gx.cpu(), torch.ones(2, 1))
            self.assertEqual(gs.shape, src.shape)

    def test_complex_rejected_and_scalar_empty(self):
        for cdt in (torch.complex64, torch.complex128):
            x = torch.zeros((4,), dtype=cdt, device=self.device)
            s = torch.zeros((4,), dtype=cdt, device=self.device)
            i = torch.zeros((4,), dtype=torch.int64, device=self.device)
            with self.assertRaises(RuntimeError):
                torch.scatter_reduce(x, 0, i, s, reduce="amax", include_self=True)

        xs = torch.tensor(3.5, dtype=torch.float32, device=self.device)
        ss = torch.tensor(5.0, dtype=torch.float32, device=self.device)
        is_ = torch.tensor(0, dtype=torch.int64, device=self.device)
        ys = torch.scatter_reduce(xs, 0, is_, ss, reduce="amax", include_self=True)
        self.assertEqual(ys.dim(), 0)
        self.assertAlmostEqual(float(ys.cpu()), 5.0, places=5)

    def test_strided_view_and_autograd_joint_and_single(self):
        for reduce in ("amax", "amin"):
            for include_self in (True, False):
                x_base = torch.randn((5, 9, 14), dtype=torch.float32)
                s_base = torch.randn((5, 17, 14), dtype=torch.float32)
                i_base = torch.randint(0, 9, (5, 17, 14), dtype=torch.int64)
                x_cpu = x_base[:, :, ::2].detach().requires_grad_(True)
                s_cpu = s_base[:, :, ::2].detach().requires_grad_(True)
                i_cpu = i_base[:, :, ::2]
                g_cpu = torch.randn_like(x_cpu)

                y_cpu = torch.scatter_reduce(x_cpu, -2, i_cpu, s_cpu, reduce=reduce, include_self=include_self)
                gx_cpu, gs_cpu = torch.autograd.grad(y_cpu, (x_cpu, s_cpu), g_cpu)

                x_npu = x_base.to(self.device)[:, :, ::2].detach().requires_grad_(True)
                s_npu = s_base.to(self.device)[:, :, ::2].detach().requires_grad_(True)
                i_npu = i_base.to(self.device)[:, :, ::2]
                g_npu = g_cpu.to(self.device)

                y_npu = torch.scatter_reduce(x_npu, -2, i_npu, s_npu, reduce=reduce, include_self=include_self)
                gx_npu, gs_npu = torch.autograd.grad(y_npu, (x_npu, s_npu), g_npu, retain_graph=True)
                (gx_only,) = torch.autograd.grad(y_npu, (x_npu,), g_npu, retain_graph=True)
                (gs_only,) = torch.autograd.grad(y_npu, (s_npu,), g_npu)

                torch.testing.assert_close(y_npu.cpu(), y_cpu, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(gx_npu.cpu(), gx_cpu, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(gs_npu.cpu(), gs_cpu, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(gx_only.cpu(), gx_cpu, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(gs_only.cpu(), gs_cpu, rtol=1e-4, atol=1e-4)

    def test_inplace_autograd_shared_storage_src_matches_functional(self):
        idx_cpu = torch.tensor([0, 0], dtype=torch.int64)
        idx_npu = idx_cpu.to(self.device)
        for reduce in ("amax", "amin"):
            for include_self in (True, False):
                ref_base = torch.tensor([1.0, 5.0], dtype=torch.float32, requires_grad=True)
                ref_y = torch.scatter_reduce(ref_base, 0, idx_cpu, ref_base, reduce=reduce, include_self=include_self)
                (ref_g,) = torch.autograd.grad(ref_y.sum(), (ref_base,))

                base_npu = torch.tensor([1.0, 5.0], dtype=torch.float32, device=self.device, requires_grad=True)
                x_npu = base_npu.clone()
                y_npu = x_npu.scatter_reduce_(0, idx_npu, x_npu, reduce=reduce, include_self=include_self)
                (g_npu,) = torch.autograd.grad(y_npu.sum(), (base_npu,))

                torch.testing.assert_close(y_npu.detach().cpu(), ref_y.detach(), rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(g_npu.cpu(), ref_g, rtol=1e-5, atol=1e-6)

        # Verify overlapping slice views sharing underlying storage.
        idx2_cpu = torch.tensor([0, 1], dtype=torch.int64)
        idx2_npu = idx2_cpu.to(self.device)
        ref2 = torch.tensor([1.0, 5.0, 2.0], dtype=torch.float32, requires_grad=True)
        ref_y2 = torch.scatter_reduce(ref2[:2], 0, idx2_cpu, ref2[1:3], reduce="amax", include_self=True)
        (ref_g2,) = torch.autograd.grad(ref_y2.sum(), (ref2,))

        base2_npu = torch.tensor([1.0, 5.0, 2.0], dtype=torch.float32, device=self.device, requires_grad=True)
        buf2_npu = base2_npu.clone()
        y2_npu = buf2_npu[:2].scatter_reduce_(0, idx2_npu, buf2_npu[1:3], reduce="amax", include_self=True)
        (g2_npu,) = torch.autograd.grad(y2_npu.sum(), (base2_npu,))
        torch.testing.assert_close(y2_npu.detach().cpu(), ref_y2.detach(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(g2_npu.cpu(), ref_g2, rtol=1e-5, atol=1e-6)

    def test_inplace_autograd_disjoint_shared_storage_matches_functional(self):
        sr_mod = sys.modules["cann_ops_sparse.ops.sparse.scatter_reduce_amax_amin.scatter_reduce"]
        may_overlap = getattr(sr_mod, "_may_overlap")
        idx_cpu = torch.tensor([0, 1], dtype=torch.int64)
        idx_npu = idx_cpu.to(self.device)

        for reduce, include_self in itertools.product(("amax", "amin"), (True, False)):
            ref = torch.tensor([1.0, 5.0, 2.0, 4.0], dtype=torch.float32, requires_grad=True)
            ref_y = torch.scatter_reduce(ref[:2], 0, idx_cpu, ref[2:], reduce=reduce, include_self=include_self)
            (ref_g,) = torch.autograd.grad(ref_y.sum(), (ref,))

            base_npu = torch.tensor([1.0, 5.0, 2.0, 4.0], dtype=torch.float32, device=self.device, requires_grad=True)
            buf_npu = base_npu.clone()
            self.assertFalse(may_overlap(buf_npu[:2], buf_npu[2:]))
            self.assertTrue(may_overlap(buf_npu[:2], buf_npu[1:3]))
            y_npu = buf_npu[:2].scatter_reduce_(0, idx_npu, buf_npu[2:], reduce=reduce, include_self=include_self)
            (g_npu,) = torch.autograd.grad(y_npu.sum(), (base_npu,))

            torch.testing.assert_close(y_npu.detach().cpu(), ref_y.detach(), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(g_npu.cpu(), ref_g, rtol=1e-5, atol=1e-6)

    def test_scalar_self_multi_src_and_oob_index(self):
        idx_cpu = torch.tensor([0, 0, 0], dtype=torch.int64)
        idx_npu = idx_cpu.to(self.device)
        for dtype, reduce, include_self in itertools.product(
            (torch.float32, torch.float64, torch.float16), ("amax", "amin"), (True, False)
        ):
            s_cpu = torch.tensor(1.0, dtype=dtype, requires_grad=True)
            src_cpu = torch.tensor([3.0, 9.0, 2.0], dtype=dtype, requires_grad=True)
            y_cpu = torch.scatter_reduce(s_cpu, 0, idx_cpu, src_cpu, reduce=reduce, include_self=include_self)
            gs_cpu, gx_cpu = torch.autograd.grad(y_cpu, (s_cpu, src_cpu))

            s_npu = s_cpu.detach().to(self.device).requires_grad_(True)
            src_npu = src_cpu.detach().to(self.device).requires_grad_(True)
            y_npu = torch.scatter_reduce(s_npu, 0, idx_npu, src_npu, reduce=reduce, include_self=include_self)
            gs_npu, gx_npu = torch.autograd.grad(y_npu, (s_npu, src_npu))

            self.assertEqual(y_npu.dim(), 0)
            torch.testing.assert_close(y_npu.detach().cpu(), y_cpu.detach(), rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(gs_npu.cpu(), gs_cpu, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(gx_npu.cpu(), gx_cpu, rtol=1e-3, atol=1e-3)

        # Verify tied backward and out-of-bounds 1-D index rejection on 0-D self.
        t_self = torch.tensor(9.0, dtype=torch.float32, device=self.device, requires_grad=True)
        t_src = torch.tensor([9.0, 9.0, 2.0], dtype=torch.float32, device=self.device, requires_grad=True)
        t_y = torch.scatter_reduce(t_self, 0, idx_npu, t_src, reduce="amax", include_self=True)
        t_gs, t_gx = torch.autograd.grad(t_y, (t_self, t_src))
        torch.testing.assert_close(t_gs.cpu(), torch.tensor(1.0 / 3.0), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(t_gx.cpu(), torch.tensor([1.0 / 3.0, 1.0 / 3.0, 0.0]), rtol=1e-5, atol=1e-6)

        for bad_idx in ([0, 1, 0], [0, -1, 0]):
            with self.assertRaisesRegex(RuntimeError, "out of bounds"):
                torch.scatter_reduce(
                    t_self.detach(), 0, torch.tensor(bad_idx, dtype=torch.int64, device=self.device),
                    t_src.detach(), reduce="amax", include_self=True,
                )

        # Verify 1-D self with 0-D index and 0-D src.
        v_npu = torch.tensor([1.0, 5.0], dtype=torch.float32, device=self.device, requires_grad=True)
        sv_npu = torch.tensor(5.0, dtype=torch.float32, device=self.device, requires_grad=True)
        vy_npu = torch.scatter_reduce(v_npu, 0, torch.tensor(1, device=self.device), sv_npu, reduce="amax")
        vg_s, vg_x = torch.autograd.grad(vy_npu.sum(), (v_npu, sv_npu))
        torch.testing.assert_close(vy_npu.detach().cpu(), torch.tensor([1.0, 5.0]))
        torch.testing.assert_close(vg_s.cpu(), torch.tensor([1.0, 0.5]))
        torch.testing.assert_close(vg_x.cpu(), torch.tensor(0.5))

    def test_nan_backward_ub_and_gm_paths(self):
        for self_dim in (1, 10000):
            for reduce, include_self in itertools.product(("amax", "amin"), (True, False)):
                s_cpu = torch.ones((self_dim,), dtype=torch.float32)
                if self_dim > 1:
                    s_cpu[1] = float("nan")
                s_cpu = s_cpu.requires_grad_(True)
                src_cpu = torch.tensor([float("nan"), 2.0], dtype=torch.float32, requires_grad=True)
                idx_cpu = torch.tensor([0, 0], dtype=torch.int64)
                go_cpu = torch.ones((self_dim,), dtype=torch.float32)
                y_cpu = torch.scatter_reduce(s_cpu, 0, idx_cpu, src_cpu, reduce=reduce, include_self=include_self)
                gs_cpu, gx_cpu = torch.autograd.grad(y_cpu, (s_cpu, src_cpu), go_cpu)

                s_npu = s_cpu.detach().to(self.device).requires_grad_(True)
                src_npu = src_cpu.detach().to(self.device).requires_grad_(True)
                y_npu = torch.scatter_reduce(
                    s_npu, 0, idx_cpu.to(self.device), src_npu, reduce=reduce, include_self=include_self
                )
                gs_npu, gx_npu = torch.autograd.grad(y_npu, (s_npu, src_npu), go_cpu.to(self.device))

                torch.testing.assert_close(gs_npu.cpu(), gs_cpu, equal_nan=True)
                torch.testing.assert_close(gx_npu.cpu(), gx_cpu, equal_nan=True)

    def test_no_grad_inplace_and_out_version_semantics(self):
        idx = torch.tensor([0], dtype=torch.int64, device=self.device)
        src = torch.tensor([9.0], dtype=torch.float32, device=self.device)

        x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=self.device, requires_grad=True)
        z = x.square().sum()
        with torch.no_grad():
            x.scatter_reduce_(0, idx, src, reduce="amax", include_self=True)
        self.assertEqual(getattr(x, "_version"), 1)
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            z.backward()

        base = torch.tensor([1.0, 2.0], dtype=torch.float32, device=self.device, requires_grad=True)
        nx = base.clone()
        v0 = getattr(nx, "_version")
        y = nx.scatter_reduce_(0, idx, src, reduce="amax", include_self=True)
        self.assertEqual(getattr(nx, "_version") - v0, 1)
        (g_base,) = torch.autograd.grad(y.sum(), (base,))
        torch.testing.assert_close(g_base.cpu(), torch.tensor([0.0, 1.0]))

        out_same = torch.tensor([1.0, 2.0], dtype=torch.float32, device=self.device, requires_grad=True)
        z_out = out_same.square().sum()
        out_diff = torch.tensor([1.0], dtype=torch.float32, device=self.device)
        x_in = torch.tensor([1.0, 2.0], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            torch.scatter_reduce(x_in, 0, idx, src, reduce="amax", include_self=True, out=out_same)
            torch.scatter_reduce(x_in, 0, idx, src, reduce="amax", include_self=True, out=out_diff)
        self.assertEqual(getattr(out_same, "_version"), 1)
        self.assertEqual(getattr(out_diff, "_version"), 1)
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            z_out.backward()

    def test_fp16_bf16_tie_precision_boundaries(self):
        cases = (
            (torch.float16, 2049, 1.0, 0x0FFF),
            (torch.bfloat16, 257, 1.0, 0x3B7F),
            (torch.float16, 65504, 32768.0, 0x3801),
            (torch.float16, 65520, 32768.0, 0x3800),
            (torch.float16, 65536, 32768.0, 0x3800),
        )
        for dtype, n, go_val, expected_bits in cases:
            for reduce in ("amax", "amin"):
                init = 0.0 if reduce == "amax" else 2.0
                s_npu = torch.tensor([init], dtype=dtype, device=self.device, requires_grad=True)
                src_npu = torch.ones((n,), dtype=dtype, device=self.device, requires_grad=True)
                idx_npu = torch.zeros((n,), dtype=torch.int64, device=self.device)
                go_npu = torch.tensor([go_val], dtype=dtype, device=self.device)
                y_npu = torch.scatter_reduce(s_npu, 0, idx_npu, src_npu, reduce=reduce, include_self=True)
                gs_npu, gx_npu = torch.autograd.grad(y_npu, (s_npu, src_npu), go_npu)
                self.assertEqual(float(gs_npu.cpu().item()), 0.0)
                gx_bits = gx_npu.cpu().view(torch.uint16)
                self.assertEqual(int(gx_bits[0].item()), expected_bits)
                self.assertEqual(int(gx_bits[-1].item()), expected_bits)

    def test_fractal_nz_forward_backward_inplace_and_out(self):
        torch.manual_seed(950)
        x_cpu = torch.arange(32 * 32, dtype=torch.float16).reshape(32, 32) / 32.0
        s_cpu = (torch.arange(32 * 32, dtype=torch.float16).reshape(32, 32) * 0.5).flip(0)
        idx_cpu = torch.randint(0, 32, (32, 32), dtype=torch.int64)
        go_cpu = torch.randn((32, 32), dtype=torch.float16)

        for reduce, transposed in itertools.product(("amax", "amin"), (False, True)):
            xc = (x_cpu.transpose(-2, -1) if transposed else x_cpu).detach().clone().requires_grad_(True)
            sc = (s_cpu.transpose(-2, -1) if transposed else s_cpu).detach().clone().requires_grad_(True)
            yc = torch.scatter_reduce(xc, 0, idx_cpu, sc, reduce=reduce, include_self=True)
            gxc, gsc = torch.autograd.grad(yc, (xc, sc), go_cpu)

            x_nz = torch_npu.npu_format_cast(x_cpu.to(self.device), _ACL_FORMAT_FRACTAL_NZ)
            s_nz = torch_npu.npu_format_cast(s_cpu.to(self.device), _ACL_FORMAT_FRACTAL_NZ)
            go_nz = torch_npu.npu_format_cast(go_cpu.to(self.device), _ACL_FORMAT_FRACTAL_NZ)
            self.assertEqual(torch_npu.get_npu_format(x_nz), _ACL_FORMAT_FRACTAL_NZ)
            xn = (x_nz.transpose(-2, -1) if transposed else x_nz).detach().requires_grad_(True)
            sn = (s_nz.transpose(-2, -1) if transposed else s_nz).detach().requires_grad_(True)
            yn = torch.scatter_reduce(xn, 0, idx_cpu.to(self.device), sn, reduce=reduce, include_self=True)
            gxn, gsn = torch.autograd.grad(yn, (xn, sn), go_nz)
            torch.testing.assert_close(yn.detach().cpu(), yc.detach(), rtol=0.0, atol=0.0)
            torch.testing.assert_close(gxn.cpu(), gxc, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(gsn.cpu(), gsc, rtol=1e-3, atol=1e-3)

            _assert_fractal_nz_inplace_and_out(
                self.device, (x_cpu, s_cpu, idx_cpu, go_nz), (yc, gxc, gsc), (reduce, transposed)
            )

    def test_inplace_autograd_view_of_leaf_preserves_data_and_version(self):
        idx = torch.tensor([0, 1], dtype=torch.int64, device=self.device)
        src = torch.tensor([9.0, 8.0], dtype=torch.float32, device=self.device)

        for reduce in ("amax", "amin"):
            base = torch.tensor([1.0, 2.0], dtype=torch.float32, device=self.device, requires_grad=True)
            view = base[:]
            with self.assertRaisesRegex(RuntimeError, "view of a leaf Variable"):
                view.scatter_reduce_(0, idx, src, reduce=reduce, include_self=True)
            self.assertEqual(base.detach().cpu().tolist(), [1.0, 2.0])
            self.assertEqual(getattr(base, "_version"), 0)
            self.assertEqual(getattr(view, "_version"), 0)

            base_ng = torch.tensor([1.0, 2.0], dtype=torch.float32, device=self.device, requires_grad=True)
            with torch.no_grad():
                view_ng = base_ng[:]
            with self.assertRaisesRegex(RuntimeError, "no_grad mode"):
                view_ng.scatter_reduce_(0, idx, src, reduce=reduce, include_self=True)
            self.assertEqual(base_ng.detach().cpu().tolist(), [1.0, 2.0])
            self.assertEqual(getattr(base_ng, "_version"), 0)

        # Legal non-leaf view inplace write must still succeed and match CPU gradients.
        base_ok = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=self.device, requires_grad=True)
        cloned = base_ok.clone()
        cloned[:2].scatter_reduce_(0, idx, src, reduce="amax", include_self=True)
        (g_ok,) = torch.autograd.grad(cloned.sum(), (base_ok,))
        self.assertEqual(cloned.detach().cpu().tolist(), [9.0, 8.0, 3.0])
        self.assertEqual(g_ok.cpu().tolist(), [0.0, 0.0, 1.0])

    def test_high_rank_forward_backward_and_inplace(self):
        torch.manual_seed(979)
        for rank, reduce, dim_kind, include_self, strided, inplace in itertools.product(
            (9, 16), ("amax", "amin"), ("first", "middle", "last"), (False, True), (False, True), (False, True)
        ):
            with self.subTest(rank=rank, reduce=reduce, dim=dim_kind, include_self=include_self,
                              strided=strided, inplace=inplace):
                shape = [1] * rank
                shape[0], shape[rank // 2], shape[-1] = 2, 3, 4
                dim = {"first": 0, "middle": rank // 2, "last": rank - 1}[dim_kind]
                source_shape = shape.copy()
                source_shape[dim] = 5
                step = 2 if strided else 1
                self_raw = _high_rank_raw(shape, step)
                src_raw = _high_rank_raw(source_shape, step)
                index_raw = torch.randint(0, shape[dim], src_raw.shape)
                grad = torch.randn(shape)
                args = ((self_raw, index_raw, src_raw), (shape, source_shape), step,
                        dim, reduce, include_self, inplace, grad)
                actual_outputs = _run_high_rank_case(self.device, *args)
                expected_outputs = _run_high_rank_case("cpu", *args)
                for actual, expected in zip(actual_outputs, expected_outputs):
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_high_rank_nonleaf_inplace_self_and_src_gradients(self):
        for rank, reduce in itertools.product((9, 16), ("amax", "amin")):
            shape = [2] + [1] * (rank - 2) + [2]
            with self.subTest(rank=rank, reduce=reduce):
                actual_outputs = _run_high_rank_nonleaf_case(self, self.device, shape, reduce)
                expected_outputs = _run_high_rank_nonleaf_case(self, "cpu", shape, reduce)
                for actual, expected in zip(actual_outputs, expected_outputs):
                    torch.testing.assert_close(actual, expected)

    def test_high_rank_index_bounds(self):
        for rank, reduce, bad in itertools.product((9, 16), ("amax", "amin"), (-1, 2)):
            shape = [1] * rank
            shape[0], shape[-1] = 2, 2
            a = torch.ones(4, device=self.device).view(shape)
            src = torch.ones(4, device=self.device).view(shape)
            index = torch.full((4,), bad, dtype=torch.int64, device=self.device).view(shape)
            with self.subTest(rank=rank, reduce=reduce, bad=bad):
                with self.assertRaisesRegex(RuntimeError, "out of bounds"):
                    torch.scatter_reduce(a, 0, index, src, reduce=reduce)

    def test_coexistence_with_sum_mean_real_both_load_orders(self):
        adapter_lib = _find_sum_mean_torch_adapter()
        if adapter_lib is None:
            self.skipTest(
                "libops_sparse_scatter_torch.so not found; set OPS_SPARSE_SCATTER_TORCH_LIB or build with "
                "-DBUILD_TORCH_SCATTER_REDUCE=ON to run dual-process coexistence verification"
            )
        for order in ("sum_first", "amax_first"):
            proc = _run_real_coexistence_worker(order, adapter_lib)
            self.assertEqual(
                proc.returncode, 0, f"real coexistence order={order} failed:\n{proc.stdout}\n{proc.stderr}"
            )


if __name__ == "__main__":
    unittest.main()
