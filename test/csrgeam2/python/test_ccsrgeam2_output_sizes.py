# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise output allocation and binding around native nnz, independently of timed calls."""

import ctypes as ct
import os
import unittest
from unittest.mock import Mock, patch

import torch
from ccsrgeam2_adapter import INPUTS, Native, Operation, P, Z, prepare_ccsrgeam2


CASES = {
    "empty": ([], []),
    "singleton": ([0], [0]),
    "identical": ([0, 2, 4], [0, 2, 4]),
    "overlap": ([0, 2, 4], [1, 2, 3]),
    "disjoint": ([0, 2, 4], [1, 3, 5]),
}


def example(a, b, mode):
    value = dict(
        m=1,
        n=6,
        base_a=0,
        base_b=1,
        base_c=1,
        pointer_mode=mode,
        alpha=torch.tensor(1 + 1j, dtype=torch.complex64),
        beta=torch.tensor(1 - 1j, dtype=torch.complex64),
    )
    for suffix, cols, base in (("a", a, 0), ("b", b, 1)):
        value["row_" + suffix] = torch.tensor([base, base + len(cols)], dtype=torch.int32)
        value["col_" + suffix] = torch.tensor([base + i for i in cols], dtype=torch.int32)
        value["val_" + suffix] = torch.full((len(cols),), 1 + 2j, dtype=torch.complex64)
    return value


class TestOutputSetup(unittest.TestCase):
    def build(self, a, b, native_count, mode):
        # Exercise actual setup, tensor addresses and public argument packing on CPU.
        # Only the native calls and stream synchronization are substituted.
        op = Operation.__new__(Operation)
        op.device, op.backend, op.closed = torch.device("cpu"), "cpu", False
        op.counts, op.m, op.n, op.mode = (len(a), len(b)), 1, 6, mode
        op.descriptors, op.handle = [P(i) for i in (1, 2, 3)], P(4)
        data = example(a, b, mode)
        op.tensors = {name: data[name] for name in INPUTS}
        seen = []

        def call(name, *args):
            sizes = tuple(op.tensors[k].numel() for k in ("col_c", "val_c"))
            seen.append((name, sizes))
            if name == "Ccsrgeam2_bufferSizeExt":
                self.assertEqual(sizes, (1, 1))
                self.assertTrue(args[16].value and args[18].value)
                ct.cast(args[-1], ct.POINTER(Z))[0] = 8
            elif name == "Xcsrgeam2Nnz":
                self.assertEqual(sizes, (1, 1))
                ct.cast(args[-2], ct.POINTER(ct.c_int))[0] = native_count
            elif name == "Ccsrgeam2":
                self.assertEqual(args[16].value, op.tensors["val_c"].data_ptr())
                self.assertEqual(args[18].value, op.tensors["col_c"].data_ptr())
                self.assertEqual(args[-1].value, op.workspace.data_ptr())
            else:
                self.fail(name)

        op.api = Mock()
        op.api.call.side_effect = call
        op.synchronize = Mock(side_effect=lambda: seen.append(("synchronize", None)))
        return op, seen

    def test_query_then_native_nnz_then_exact_tensors(self):
        for a, b in CASES.values():
            count = len(set(a) | set(b))
            for mode in ("host", "device"):
                with self.subTest(a=a, b=b, mode=mode):
                    self._check_output_setup_case(a, b, count, mode)

    def test_invalid_native_counts_fail_before_allocating_result(self):
        for count in (-1, 30):
            op, _ = self.build([1], [1], count, "host")
            with self.assertRaisesRegex(RuntimeError, "upper bound"):
                getattr(op, "_prepare_outputs")(2)
            self.assertEqual(op.tensors["val_c"].numel(), 1)

    def _check_output_setup_case(self, a, b, count, mode):
        op, seen = self.build(a, b, count, mode)
        empty = torch.empty
        allocations = []

        def allocate(length, **kwargs):
            allocations.append((length, kwargs["dtype"]))
            return empty(length, **kwargs)

        with patch.object(torch, "empty", side_effect=allocate):
            getattr(op, "_prepare_outputs")(len(a) + len(b))
        self.assertEqual(
            [n for n, d in allocations if d == torch.complex64],
            [1] + ([count] if count > 1 else []),
        )
        self.assertEqual([tensor.numel() for tensor in op.output], [1, 2, count, count])
        self.assertEqual(op.tensors["val_c"].untyped_storage().nbytes(), 8 * max(1, count))
        self.assertEqual(op.tensors["col_c"].untyped_storage().nbytes(), 4 * max(1, count))
        op.run_compute()
        self.assertEqual(
            [name for name, _ in seen],
            ["Ccsrgeam2_bufferSizeExt", "Xcsrgeam2Nnz", "synchronize", "Ccsrgeam2"],
        )


class TestNativeOutputs(unittest.TestCase):
    def exercise(self, backend):
        for name, (a, b) in CASES.items():
            for mode in ("host", "device"):
                with self.subTest(backend=backend, structure=name, pointer_mode=mode):
                    self._exercise_case(backend, a, b, mode)

    @unittest.skipUnless(os.environ.get("CCSRGEAM2_TEST_NPU") == "1", "requires Ascend NPU")
    def test_npu(self):
        self.exercise("npu")

    @unittest.skipUnless(os.environ.get("CCSRGEAM2_TEST_NPU") == "1", "requires Ascend NPU")
    def test_cleanup_after_exact_value_allocation_fails(self):
        original_empty, original_call = torch.empty, Native.call
        calls = []

        def record_call(api, name, *args):
            original_call(api, name, *args)
            calls.append(name)

        def fail_result(length, **kwargs):
            if "Xcsrgeam2Nnz" in calls and kwargs.get("dtype") == torch.complex64 and length > 1:
                raise torch.OutOfMemoryError("injected at exact output allocation")
            return original_empty(length, **kwargs)

        value = example(*CASES["overlap"], "device")
        with patch.object(Native, "call", record_call), patch.object(torch, "empty", side_effect=fail_result):
            with self.assertRaisesRegex(torch.OutOfMemoryError, "exact output allocation"):
                prepare_ccsrgeam2("npu", value, 0)
        self.assertEqual(calls.count("DestroyMatDescr"), 3)
        self.assertEqual(calls.count("Destroy"), 1)
        self.assertNotIn("Ccsrgeam2", calls)

    @unittest.skipUnless(os.environ.get("CCSRGEAM2_TEST_GPU") == "1", "requires supported cuSPARSE GPU")
    def test_gpu(self):
        self.exercise("gpu")

    def _exercise_case(self, backend, a, b, mode):
        from common.core import golden

        value = example(a, b, mode)
        count = len(set(a) | set(b))
        op = prepare_ccsrgeam2(backend, value, 0)
        try:
            self.assertEqual(op.count, count)
            for key, element_size in (("col_c", 4), ("val_c", 8)):
                self.assertEqual(
                    op.tensors[key].untyped_storage().nbytes(), element_size * max(count, 1)
                )
            op.reset()
            result = op.run_combined()
            op.synchronize()
            for got, ref in zip(result, golden(value)):
                torch.testing.assert_close(got.cpu().to(ref.dtype), ref, rtol=0, atol=0)
        finally:
            op.close()


if __name__ == "__main__":
    unittest.main()
