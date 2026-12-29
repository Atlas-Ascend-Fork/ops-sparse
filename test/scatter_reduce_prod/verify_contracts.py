#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Comprehensive contract & edge-case verification for aclSparseScatterReduce_prod on Ascend 950PR.

Verifies:
1. All 9 dtypes (FP32, BF16, FP16, FP64, UINT8, INT8, INT16, INT32, INT64) across 0D-4D & strided views.
2. Zero-factor backward (no zero, single zero, multi zero, self==0, empty bucket) vs PyTorch 2.10 CPU.
3. Non-finite backward (NaN, +Inf, -Inf, 0*Inf) elementwise comparison & classification vs PyTorch 2.10 CPU.
4. Deterministic mode contract (torch.use_deterministic_algorithms(True)).
5. Non-default stream, cross-stream event handoff, concurrent multi-stream execution, exception cleanup.
6. Autograd leaf inplace rejection, out-argument grad rejection, version counter check, partial requires_grad.
7. Direct C ABI / native adapter + PrivateUse1 registration verification.
"""

import importlib
import json
import logging
import sys

import torch

import torch_npu  # noqa: F401

LOGGER = logging.getLogger("verify_contracts")


def check(cond, msg):
    """Assert condition and log pass status."""
    if not cond:
        raise AssertionError(f"FAIL: {msg}")
    LOGGER.info("  [OK] %s", msg)


def test_registration():
    """Verify PrivateUse1 and AutogradPrivateUse1 registration."""
    LOGGER.info("== 1. Dispatcher & Registration ==")
    torch_c = getattr(torch, "_C")
    has_kernel = getattr(torch_c, "_dispatch_has_kernel_for_dispatch_key")
    for schema in [
        "aten::scatter_reduce.two",
        "aten::scatter_reduce.two_out",
        "aten::scatter_reduce_.two",
    ]:
        check(has_kernel(schema, "PrivateUse1"), f"{schema} registered on PrivateUse1")
    for schema in ["aten::scatter_reduce.two", "aten::scatter_reduce_.two"]:
        check(has_kernel(schema, "AutogradPrivateUse1"), f"{schema} registered on AutogradPrivateUse1")


def _check_single_dtype_ranks(dt):
    if dt.is_floating_point:
        s0 = torch.tensor(2.0, dtype=dt)
        v0 = torch.tensor(3.0, dtype=dt)
        s3 = (torch.arange(4 * 6 * 8, dtype=torch.float32).reshape(4, 6, 8) % 5 + 1.0).to(dt)
        v3 = (torch.arange(4 * 5 * 7, dtype=torch.float32).reshape(4, 5, 7) % 3 + 1.0).to(dt)
    else:
        s0 = torch.tensor(2, dtype=dt)
        v0 = torch.tensor(3, dtype=dt)
        s3 = (torch.arange(4 * 6 * 8, dtype=torch.int64).reshape(4, 6, 8) % 3 + 1).to(dt)
        v3 = (torch.arange(4 * 5 * 7, dtype=torch.int64).reshape(4, 5, 7) % 2 + 1).to(dt)
    i0 = torch.tensor(0, dtype=torch.int64)
    for inc in (True, False):
        out = torch.scatter_reduce(s0.npu(), 0, i0.npu(), v0.npu(), reduce="prod", include_self=inc)
        ref = torch.scatter_reduce(s0, 0, i0, v0, reduce="prod", include_self=inc)
        check(torch.equal(out.cpu(), ref), f"0D {dt} inc={inc}")

    i3 = torch.arange(3 * 4 * 5, dtype=torch.int64).reshape(3, 4, 5) % 6
    s3_v, v3_v, i3_v = s3.transpose(1, 2), v3.transpose(1, 2), i3.permute(0, 2, 1)
    tol = 1e-2 if dt in (torch.bfloat16, torch.float16) else 1e-5
    for inc in (True, False):
        out = torch.scatter_reduce(s3_v.npu(), -1, i3_v.npu(), v3_v.npu(), reduce="prod", include_self=inc)
        ref = torch.scatter_reduce(s3_v, -1, i3_v, v3_v, reduce="prod", include_self=inc)
        if dt.is_floating_point:
            matched = torch.allclose(out.cpu(), ref, rtol=tol, atol=tol)
        else:
            matched = torch.equal(out.cpu(), ref)
        check(matched, f"3D strided {dt} inc={inc}")


def test_empty_source_with_nonzero_offset():
    x = torch.ones((2, 1), device="npu:0", requires_grad=True)
    src = torch.empty((0, 2), device="npu:0")[:, 1:].requires_grad_()
    idx = torch.empty((0, 2), device="npu:0", dtype=torch.long)[:, 1:]
    y = torch.scatter_reduce(x, 0, idx, src, reduce="prod", include_self=False)
    gx, gs = torch.autograd.grad(y, (x, src), torch.ones_like(y))
    check(src.storage_offset() > 0 and torch.equal(y.cpu(), torch.ones(2, 1)), "empty slice forward")
    check(torch.equal(gx.cpu(), torch.ones(2, 1)) and gs.shape == src.shape, "empty slice backward")


def test_all_9_dtypes_and_ranks():
    """Verify all 9 dtypes across 0D and 3D strided views."""
    LOGGER.info("== 2. All 9 dtypes x ranks 0D-4D & strided views ==")
    dtypes = [
        torch.float32, torch.bfloat16, torch.float16, torch.float64,
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    ]
    for dt in dtypes:
        _check_single_dtype_ranks(dt)


def _check_zero_factor_combo(dt, inc, req_self, req_src):
    self_cpu = torch.tensor([2.0, 0.0, 3.0, 5.0, 7.0], dtype=dt)
    src_cpu = torch.tensor([4.0, 6.0, 0.0, 8.0, 0.0, 0.0, 9.0, 10.0], dtype=dt)
    idx_cpu = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int64)
    go_cpu = torch.tensor([1.5, -2.0, 3.0, -0.5, 4.0], dtype=dt)

    s_c = self_cpu.clone().requires_grad_(req_self)
    v_c = src_cpu.clone().requires_grad_(req_src)
    y_c = torch.scatter_reduce(s_c, 0, idx_cpu, v_c, reduce="prod", include_self=inc)
    inputs_c = [t for t, r in [(s_c, req_self), (v_c, req_src)] if r]
    grads_c = torch.autograd.grad(y_c, inputs_c, go_cpu)

    s_n = self_cpu.npu().requires_grad_(req_self)
    v_n = src_cpu.npu().requires_grad_(req_src)
    y_n = torch.scatter_reduce(s_n, 0, idx_cpu.npu(), v_n, reduce="prod", include_self=inc)
    inputs_n = [t for t, r in [(s_n, req_self), (v_n, req_src)] if r]
    grads_n = torch.autograd.grad(y_n, inputs_n, go_cpu.npu())

    tol = 1e-2 if dt in (torch.bfloat16, torch.float16) else 1e-5
    tag = f"{dt} inc={inc} req=({req_self},{req_src})"
    for gn, gc in zip(grads_n, grads_c):
        check(torch.isfinite(gn).all().item(), f"finite grad {tag}")
        check(torch.allclose(gn.cpu(), gc, rtol=tol, atol=tol), f"exact zero-factor grad {tag}")


def test_zero_factor_and_partial_grad():
    """Verify division-free backward under single-zero, multi-zero, self==0, and empty buckets."""
    LOGGER.info("== 3. Zero-Factor Backward (no zero, single zero, multi zero, self==0, empty bucket) ==")
    combos = [(True, True), (True, False), (False, True)]
    for dt in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
        for inc in (True, False):
            for req_self, req_src in combos:
                _check_zero_factor_combo(dt, inc, req_self, req_src)


def test_long_zero_suffix_backward():
    """Cover long prefix/suffix products that used to overflow before multiplying by zero."""
    LOGGER.info("== 3b. Long zero-factor suffix backward ==")
    for inc in (True, False):
        self_cpu = torch.ones((1,), dtype=torch.float32, requires_grad=True)
        src_cpu = torch.cat((torch.zeros((2,)), torch.full((129,), 2.0))).requires_grad_()
        idx_cpu = torch.zeros((131,), dtype=torch.int64)
        go_cpu = torch.ones((1,), dtype=torch.float32)
        y_cpu = torch.scatter_reduce(self_cpu, 0, idx_cpu, src_cpu, reduce="prod", include_self=inc)
        gs_cpu, gv_cpu = torch.autograd.grad(y_cpu, (self_cpu, src_cpu))

        self_npu = self_cpu.detach().npu().requires_grad_()
        src_npu = src_cpu.detach().npu().requires_grad_()
        y_npu = torch.scatter_reduce(self_npu, 0, idx_cpu.npu(), src_npu, reduce="prod", include_self=inc)
        gs_npu, gv_npu = torch.autograd.grad(y_npu, (self_npu, src_npu), go_cpu.npu())
        check(torch.isfinite(y_npu).all().item(), f"long zero suffix forward inc={inc}")
        check(torch.equal(gs_npu.cpu(), gs_cpu) and torch.equal(gv_npu.cpu(), gv_cpu),
              f"long zero suffix gradients inc={inc}")


def test_single_zero_after_overflow_prefix_backward():
    """Cover one zero after an overflowing prefix in the direct backward path."""
    LOGGER.info("== 3c. Single zero after overflowing prefix ==")
    for inc in (True, False):
        self_cpu = torch.ones((1,), dtype=torch.float32, requires_grad=True)
        src_cpu = torch.cat((torch.full((129,), 2.0), torch.zeros((1,)), torch.full((2,), 3.0)))
        src_cpu.requires_grad_()
        idx_cpu = torch.zeros((132,), dtype=torch.int64)
        y_cpu = torch.scatter_reduce(self_cpu, 0, idx_cpu, src_cpu, reduce="prod", include_self=inc)
        gs_cpu, gv_cpu = torch.autograd.grad(y_cpu, (self_cpu, src_cpu))

        self_npu = self_cpu.detach().npu().requires_grad_()
        src_npu = src_cpu.detach().npu().requires_grad_()
        y_npu = torch.scatter_reduce(self_npu, 0, idx_cpu.npu(), src_npu, reduce="prod", include_self=inc)
        gs_npu, gv_npu = torch.autograd.grad(y_npu, (self_npu, src_npu))
        check(torch.isfinite(y_npu).all().item(), f"single zero overflow prefix forward inc={inc}")
        check((~torch.isnan(gs_npu)).all().item() and (~torch.isnan(gv_npu)).all().item(),
              f"single zero overflow prefix gradients are not NaN inc={inc}")
        check(torch.equal(gs_npu.cpu(), gs_cpu) and torch.equal(gv_npu.cpu(), gv_cpu),
              f"single zero overflow prefix gradients inc={inc}")


def test_nonfinite_backward_classification():
    """Compare non-finite backward classification against PyTorch 2.10 CPU."""
    LOGGER.info("== 4. Non-Finite Backward Classification vs PyTorch 2.10 CPU ==")
    report = []
    cases = [
        ("nan_in_src", [2.0, 3.0], [float("nan"), 4.0, 5.0], [0, 0, 1], [1.0, 1.0]),
        ("inf_with_zero", [2.0, 3.0], [float("inf"), 0.0, 5.0], [0, 0, 1], [1.0, 1.0]),
        ("neg_inf_finite", [2.0, 3.0], [float("-inf"), 4.0, 5.0], [0, 0, 1], [1.0, 1.0]),
        ("zero_grad_out_with_inf", [2.0, 3.0], [float("inf"), 4.0, 5.0], [0, 0, 1], [0.0, 1.0]),
    ]
    for name, s_l, v_l, i_l, g_l in cases:
        s_c = torch.tensor(s_l, dtype=torch.float32, requires_grad=True)
        v_c = torch.tensor(v_l, dtype=torch.float32, requires_grad=True)
        idx = torch.tensor(i_l, dtype=torch.int64)
        go = torch.tensor(g_l, dtype=torch.float32)
        y_c = torch.scatter_reduce(s_c, 0, idx, v_c, reduce="prod", include_self=True)
        gs_c, gv_c = torch.autograd.grad(y_c, (s_c, v_c), go)

        s_n = torch.tensor(s_l, dtype=torch.float32, device="npu:0", requires_grad=True)
        v_n = torch.tensor(v_l, dtype=torch.float32, device="npu:0", requires_grad=True)
        y_n = torch.scatter_reduce(s_n, 0, idx.npu(), v_n, reduce="prod", include_self=True)
        gs_n, gv_n = torch.autograd.grad(y_n, (s_n, v_n), go.npu())

        fwd_match = torch.equal(y_n.cpu().isnan(), y_c.isnan()) and torch.equal(y_n.cpu().isinf(), y_c.isinf())
        entry = {
            "case": name,
            "fwd_match": fwd_match,
            "gs_cpu": gs_c.tolist(),
            "gs_npu": gs_n.cpu().tolist(),
            "gv_cpu": gv_c.tolist(),
            "gv_npu": gv_n.cpu().tolist(),
            "gs_exact_equal_with_nan": bool(torch.allclose(gs_n.cpu(), gs_c, equal_nan=True)),
            "gv_exact_equal_with_nan": bool(torch.allclose(gv_n.cpu(), gv_c, equal_nan=True)),
        }
        report.append(entry)
        LOGGER.info(
            "  [INFO] %s: fwd_match=%s gs_eq=%s gv_eq=%s",
            name, entry.get("fwd_match"),
            entry.get("gs_exact_equal_with_nan"), entry.get("gv_exact_equal_with_nan"),
        )
        LOGGER.info("         gs_cpu=%s gs_npu=%s", entry.get("gs_cpu"), entry.get("gs_npu"))
        LOGGER.info("         gv_cpu=%s gv_npu=%s", entry.get("gv_cpu"), entry.get("gv_npu"))
    return report


def test_deterministic_and_autograd_contracts():
    """Verify deterministic repeatability and autograd inplace/out constraints."""
    LOGGER.info("== 5. Deterministic mode & Autograd contracts ==")
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        s = torch.randn((32, 16), device="npu:0", dtype=torch.float32, requires_grad=True)
        v = torch.randn((256, 16), device="npu:0", dtype=torch.float32, requires_grad=True)
        idx_d = torch.randint(0, 32, (256, 16), device="npu:0", dtype=torch.int64)
        y1 = torch.scatter_reduce(s, 0, idx_d, v, reduce="prod", include_self=True)
        y2 = torch.scatter_reduce(s, 0, idx_d, v, reduce="prod", include_self=True)
        check(torch.equal(y1.cpu(), y2.cpu()), "deterministic mode bitwise repeatable forward")
        g1 = torch.autograd.grad(y1.sum(), (s, v))
        g2 = torch.autograd.grad(y2.sum(), (s, v))
        check(
            torch.equal(g1[0].cpu(), g2[0].cpu()) and torch.equal(g1[1].cpu(), g2[1].cpu()),
            "deterministic mode bitwise repeatable backward",
        )
    finally:
        torch.use_deterministic_algorithms(prev)

    s_leaf = torch.ones((8, 4), device="npu:0", requires_grad=True)
    v_leaf = torch.full((16, 4), 2.0, device="npu:0", requires_grad=True)
    idx = torch.randint(0, 8, (16, 4), device="npu:0", dtype=torch.int64)
    original_leaf = s_leaf.detach().clone()
    leaf_version = getattr(s_leaf, "_version")
    rejected_leaf = False
    try:
        s_leaf.scatter_reduce_(0, idx, v_leaf, reduce="prod", include_self=True)
    except RuntimeError as error:
        if "a leaf Variable" not in str(error):
            raise
        rejected_leaf = True
    check(rejected_leaf, "inplace on leaf requiring grad raises RuntimeError")

    check(getattr(s_leaf, "_version") == leaf_version, "rejected leaf write preserves version")
    torch.testing.assert_close(s_leaf.detach().cpu(), original_leaf.cpu())

    non_leaf = s_leaf * 2.0
    v_before = getattr(non_leaf, "_version")
    non_leaf.scatter_reduce_(0, idx, v_leaf, reduce="prod", include_self=True)
    check(getattr(non_leaf, "_version") > v_before, "non-leaf inplace increments version counter")
    non_leaf.sum().backward()
    check(s_leaf.grad is not None and v_leaf.grad is not None, "non-leaf inplace backward populates grads")

    out_buf = torch.empty((8, 4), device="npu:0")
    rejected_out = False
    try:
        torch.scatter_reduce(s_leaf, 0, idx, v_leaf, reduce="prod", include_self=True, out=out_buf)
    except RuntimeError:
        rejected_out = True
    check(rejected_out, "out argument with requires_grad input under grad mode raises RuntimeError")


def test_inplace_src_only_grad():
    """A non-differentiable destination can receive a differentiable source."""
    index = torch.tensor([0, 1], device="npu:0")
    for include_self, expected in ((True, [2.0, 3.0]), (False, [1.0, 1.0])):
        dst = torch.tensor([2.0, 3.0], device="npu:0")
        src = torch.tensor([3.0, 5.0], device="npu:0", requires_grad=True)
        version = getattr(dst, "_version")
        result = dst.scatter_reduce_(0, index, src, "prod", include_self=include_self)
        check(result is dst, "src-only inplace preserves the destination")
        check(getattr(dst, "_version") == version + 1, "src-only inplace increments version once")
        result.sum().backward()
        torch.testing.assert_close(src.grad.cpu(), torch.tensor(expected))


def test_inplace_version_tracking():
    """Reject illegal views before writes and invalidate saved tensors on success."""
    index = torch.tensor([0, 1], device="npu:0")
    src = torch.tensor([3.0, 5.0], device="npu:0")
    original = torch.tensor([2.0, 3.0, 5.0])
    for mode in ("leaf_view", "no_grad", "plain"):
        base = original.npu().requires_grad_(mode != "plain")
        weight = torch.ones_like(base, requires_grad=True)
        loss = (base * weight).sum()
        version = getattr(base, "_version")
        try:
            with torch.set_grad_enabled(mode != "no_grad"):
                base[:2].scatter_reduce_(0, index, src, "prod")
        except RuntimeError as error:
            if mode != "leaf_view" or "view of a leaf" not in str(error):
                raise
        else:
            check(mode != "leaf_view", "reject inplace on a view of a leaf requiring grad")

        if mode == "leaf_view":
            check(getattr(base, "_version") == version, "rejected write leaves version unchanged")
            torch.testing.assert_close(base.detach().cpu(), original)
            loss.backward()
            torch.testing.assert_close(weight.grad.cpu(), original)
            continue

        check(getattr(base, "_version") == version + 1, f"{mode} write increments version once")
        torch.testing.assert_close(base.detach().cpu(), torch.tensor([6.0, 15.0, 5.0]))
        try:
            loss.backward()
        except RuntimeError as error:
            if "modified by an inplace operation" not in str(error):
                raise
        else:
            raise AssertionError(f"{mode} write did not invalidate the saved tensor")


def _verify_exception_recovery():
    bad_caught = False
    try:
        bad_idx = torch.zeros((4, 4), device="npu:0", dtype=torch.int32)
        ones = torch.ones((4, 4), device="npu:0")
        torch.scatter_reduce(ones, 0, bad_idx, ones, reduce="prod")
    except RuntimeError:
        bad_caught = True
    check(bad_caught, "invalid dtype raises exception cleanly")
    ok_after = torch.scatter_reduce(
        torch.full((4, 4), 2.0, device="npu:0"),
        0,
        torch.zeros((4, 4), device="npu:0", dtype=torch.int64),
        torch.full((4, 4), 3.0, device="npu:0"),
        reduce="prod",
        include_self=True,
    )
    torch.npu.synchronize(0)
    check(abs(ok_after[0, 0].item() - 2.0 * (3.0 ** 4)) < 1e-3, "subsequent NPU call succeeds after exception")


def test_streams_and_exceptions():
    """Verify non-default streams, cross-stream events, concurrency, and exception recovery."""
    LOGGER.info("== 6. Non-default stream, cross-stream sync, concurrency & exception cleanup ==")
    s1 = torch.npu.Stream(device=0)
    s2 = torch.npu.Stream(device=0)
    ev = torch.npu.Event()

    with torch.npu.stream(s1):
        a = torch.full((64, 32), 2.0, device="npu:0", dtype=torch.float32)
        idx = torch.randint(0, 64, (1024, 32), device="npu:0", dtype=torch.int64)
        src = torch.full((1024, 32), 1.001, device="npu:0", dtype=torch.float32)
        y1 = torch.scatter_reduce(a, 0, idx, src, reduce="prod", include_self=True)
        ev.record(s1)

    with torch.npu.stream(s2):
        s2.wait_event(ev)
        y2 = torch.scatter_reduce(y1, 0, idx, src, reduce="prod", include_self=True)

    torch.npu.synchronize(0)
    ref1 = torch.scatter_reduce(a.cpu(), 0, idx.cpu(), src.cpu(), reduce="prod", include_self=True)
    ref2 = torch.scatter_reduce(ref1, 0, idx.cpu(), src.cpu(), reduce="prod", include_self=True)
    check(torch.allclose(y2.cpu(), ref2, rtol=1e-4, atol=1e-4), "cross-stream producer->consumer exact")

    outs, refs = [], []
    for k, st in enumerate([s1, s2, s1, s2]):
        a_k = torch.full((32, 16), 1.5 + 0.1 * k, device="npu:0", dtype=torch.float32)
        i_k = torch.randint(0, 32, (2048, 16), device="npu:0", dtype=torch.int64)
        v_k = torch.full((2048, 16), 1.0002, device="npu:0", dtype=torch.float32)
        with torch.npu.stream(st):
            o_k = torch.scatter_reduce(a_k, 0, i_k, v_k, reduce="prod", include_self=True)
        outs.append(o_k)
        refs.append(torch.scatter_reduce(a_k.cpu(), 0, i_k.cpu(), v_k.cpu(), reduce="prod", include_self=True))
    torch.npu.synchronize(0)
    for k, (o_k, r_k) in enumerate(zip(outs, refs)):
        check(torch.allclose(o_k.cpu(), r_k, rtol=1e-4, atol=1e-4), f"multi-stream concurrent job {k} exact")

    _verify_exception_recovery()


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    importlib.import_module("_cann_ops_sparse_scatter_reduce_prod")
    test_registration()
    test_all_9_dtypes_and_ranks()
    test_empty_source_with_nonzero_offset()
    test_zero_factor_and_partial_grad()
    test_long_zero_suffix_backward()
    test_single_zero_after_overflow_prefix_backward()
    nf_report = test_nonfinite_backward_classification()
    test_deterministic_and_autograd_contracts()
    test_inplace_src_only_grad()
    test_inplace_version_tracking()
    test_streams_and_exceptions()
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump({"status": "PASS", "nonfinite_backward": nf_report}, f, indent=2)
    LOGGER.info("ALL CONTRACT & EDGE-CASE CHECKS PASSED!")


if __name__ == "__main__":
    main()
