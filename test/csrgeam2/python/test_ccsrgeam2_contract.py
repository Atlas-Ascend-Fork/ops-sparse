# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Section 3.5 boundary and ownership regressions. Device tests use positive native work only."""
import csv
import ctypes as ct
import hashlib
import gc
import json
import logging
import os
from pathlib import Path
import unittest
import weakref
from unittest import mock

import torch
from ccsrgeam2_adapter import Native, P, Z, prepare_ccsrgeam2, validate, validate_buffers
from test_ccsrgeam2_adapter import sample


class TestContractInputs(unittest.TestCase):
    def test_missing_tensors_dimensions_offsets_and_column_bounds(self):
        mutations = [{"m": -1}, {"n": 1 << 31}, {"row_a": None}, {"alpha": None},
                     {"row_a": torch.tensor([0, 2, 1, 3], dtype=torch.int32)},
                     {"row_a": torch.tensor([0, 2, 2, 4], dtype=torch.int32)},
                     {"col_a": torch.tensor([-1, 3, 0], dtype=torch.int32)}]
        for patch in mutations:
            with self.subTest(keys=list(patch)), self.assertRaises(ValueError):
                validate({**sample(), **patch})

    def test_partial_alias_subview_capacity_and_scalar_device(self):
        v = sample()
        buffers = {k: v[k] for k in ("row_a", "row_b", "col_a", "col_b", "val_a", "val_b", "alpha", "beta")}
        buffers.update(row_c=torch.empty(4, dtype=torch.int32), col_c=torch.empty(6, dtype=torch.int32),
                       val_c=torch.empty(6, dtype=torch.complex64), nnz_c=torch.empty(1, dtype=torch.int32))
        workspace = torch.empty(64, dtype=torch.uint8)
        device = torch.device("cpu")

        def check(candidate, work):
            validate_buffers(candidate, work, 16, 3, (3, 3), 6, "host", device)

        check(buffers, workspace[:16])
        cases = (
            (buffers, workspace[48:63], "capacity"),
            (buffers, workspace[1:17], "misaligned"),
            ({**buffers, "col_c": buffers["col_c"][:5]}, workspace, "capacity"),
            ({**buffers, "nnz_c": buffers["row_a"][1:2]}, workspace, "alias"),
            ({**buffers, "row_a": torch.empty(4, dtype=torch.int32, device="meta")}, workspace, "wrong device"),
            ({**buffers, "alpha": torch.empty(1, dtype=torch.complex64, device="meta")}, workspace, "wrong device"),
        )
        for candidate, work, failure in cases:
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, failure):
                check(candidate, work)
        backing = torch.empty(16, dtype=torch.int32)
        partial = {**buffers, "row_a": backing[:4], "col_c": backing[3:9]}
        with self.assertRaisesRegex(ValueError, "alias"):
            check(partial, workspace)
        check({**buffers, "row_a": backing[:4], "col_c": backing[4:10]}, workspace)
        with self.assertRaisesRegex(ValueError, "workspace overlaps row_c"):
            check(buffers, buffers["row_c"].view(torch.uint8))


def _verify_raw_workspace_trace(test_case, raw_dir, before_files, device_index, native_workspace, evidence):
    new_files = {f for f in raw_dir.glob("npu-*.csv") if not f.name.endswith(".device.csv")} - before_files
    test_case.assertEqual(len(new_files), 1)
    raw = new_files.pop()
    with raw.open() as capture:
        records = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(capture)]
    own = [r for r in records if r["pid"] == os.getpid() and r["device"] == device_index and r["kind"] == 1]
    addr, size = native_workspace
    allocated = []
    for rec in own:
        if rec["op"] == 0 and rec["address"] <= addr and addr + size <= rec["address"] + rec["bytes"]:
            allocated.append(rec)
    test_case.assertEqual(len(allocated), 1, "expected the real handle workspace allocation")
    freed = []
    for rec in own:
        if rec["op"] == 1 and rec["address"] == allocated[0]["address"] and rec["start"] >= allocated[0]["start"]:
            freed.append(rec)
    test_case.assertEqual(len(freed), 1, "expected a matching native free")
    evidence.update(raw=str(raw), raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                    allocation=allocated[0], free=freed[0])


def _make_oom_hooks(test_case, device, lifetime, allocated_views, native_workspace):
    original_call, original_empty = Native.call, torch.empty

    def observed(api, name, *args):
        original_call(api, name, *args)
        if name in ("Create", "CreateMatDescr"):
            ptr = ct.cast(args[0], ct.POINTER(P)).contents.value
            lifetime.append((name, ptr))
            if name == "Create":
                get = api.lib.aclsparseGetWorkspace
                get.argtypes, get.restype = [P, ct.POINTER(P), ct.POINTER(Z)], ct.c_int
                address, size = P(), Z()
                test_case.assertEqual(get(P(ptr), ct.byref(address), ct.byref(size)), 0)
                native_workspace.extend((address.value, size.value))
        if name in ("Destroy", "DestroyMatDescr"):
            lifetime.append((name, args[0].value))

    def fail_workspace(*args, **kwargs):
        if kwargs.get("dtype") == torch.uint8 and kwargs.get("device") == device:
            raise torch.OutOfMemoryError("injected before workspace tensor allocation")
        tensor = original_empty(*args, **kwargs)
        if tensor.device == device:
            allocated_views.append(weakref.ref(tensor))
        return tensor

    return observed, fail_workspace


@unittest.skipUnless(os.getenv("CCSRGEAM2_TEST_NPU") == "1", "requires an isolated NPU process")
class TestContractNpu(unittest.TestCase):
    def test_roll_back_owned_resources_after_injected_workspace_tensor_failure(self):
        import torch_npu
        device = torch.device("npu", int(os.getenv("CCSRGEAM2_TEST_DEVICE", "0")))
        lifetime, allocated_views, native_workspace = [], [], []
        observed, fail_workspace = _make_oom_hooks(self, device, lifetime, allocated_views, native_workspace)
        values = sample()
        library = os.getenv("CCSRGEAM2_CONTRACT_TRACE_LIBRARY", "")
        raw_dir = Path(os.environ["CCSRGEAM2_MEMORY_RAW_DIR"]) if library else None
        if raw_dir:
            raw_dir.mkdir(parents=True, exist_ok=True)
        before_files = set(raw_dir.glob("npu-*.csv")) if raw_dir else set()
        with torch.npu.device(device), mock.patch.dict(os.environ, {"CCSRGEAM2_MEMORY_TRACE_LIBRARY": library}):
            torch.npu.synchronize(device)
            before = torch.npu.memory_allocated(device)
            with mock.patch.object(Native, "call", observed), mock.patch.object(torch, "empty", fail_workspace):
                with self.assertRaisesRegex(torch.OutOfMemoryError, "injected"):
                    prepare_ccsrgeam2("npu", values, device.index)
            gc.collect()
            torch.npu.synchronize(device)
            after = torch.npu.memory_allocated(device)
        created = [ptr for kind, ptr in lifetime if kind == "CreateMatDescr"]
        self.assertEqual(len(created), 3)
        self.assertEqual([ptr for kind, ptr in lifetime if kind == "DestroyMatDescr"], list(reversed(created)))
        self.assertEqual(lifetime[0], ("Create", lifetime[-1][1]))
        self.assertEqual(lifetime[-1][0], "Destroy")
        self.assertTrue(all(native_workspace))
        self.assertTrue(allocated_views and all(ref() is None for ref in allocated_views))
        self.assertEqual(before, after)
        evidence = {
            "test": "injected_tensor_oom_real_NPU_cleanup",
            "native_calls_returned_success": lifetime,
            "native_handle_workspace_address_bytes": native_workspace,
            "torch_live_bytes_before_after": [before, after],
        }
        if raw_dir:
            _verify_raw_workspace_trace(self, raw_dir, before_files, device.index, native_workspace, evidence)
        logging.info("%s", json.dumps(evidence, sort_keys=True))

    def test_stream_isolation_reuse_bitwise_repeat_and_immutable_inputs(self):
        import torch_npu
        from common.core import golden
        device = int(os.getenv("CCSRGEAM2_TEST_DEVICE", "0"))
        streams = [torch.npu.Stream(device=device), torch.npu.Stream(device=device)]
        ops, inputs = [], []
        try:
            for index, mode in enumerate(("host", "device")):
                v = sample()
                v["pointer_mode"] = mode
                v["val_a"] += 3j * index
                inputs.append(v)
                with torch.npu.stream(streams[index]):
                    ops.append(prepare_ccsrgeam2("npu", v, device))
            self.assertNotEqual(ops[0].stream_id, ops[1].stream_id)
            for i, op in enumerate(ops):
                with torch.npu.stream(streams[1 - i]):
                    op.reset()
                    op.run_combined()

            def snapshot(op):
                op.synchronize()
                return [x.detach().cpu().clone() for x in op.output]

            for i, op in enumerate(ops):
                original = snapshot(op)
                v = inputs[i]
                v["val_a"] = v["val_a"] + (1 - 2j)
                op.update_values(v["val_a"], v["val_b"])
                with torch.npu.stream(streams[1 - i]):
                    op.run_compute()
                updated = snapshot(op)
                for actual, expected in zip(updated, golden(v)):
                    torch.testing.assert_close(actual.to(expected.dtype), expected, rtol=0, atol=0)
                for left, right in zip(original[:3], updated[:3]):
                    self.assertTrue(torch.equal(left, right))
                self.assertFalse(torch.equal(original[3], updated[3]))
                op.run_compute()
                for left, right in zip(snapshot(op), updated):
                    left_bytes = left.reshape(-1).view(torch.uint8)
                    right_bytes = right.reshape(-1).view(torch.uint8)
                    self.assertTrue(torch.equal(left_bytes, right_bytes))
                op.assert_inputs_unchanged()
            payload = {
                "test": "stream_isolation_reuse_repeat_immutable",
                "pointer_modes": ["host", "device"],
                "native_stream_ids": [op.stream_id for op in ops],
            }
            logging.info("%s", json.dumps(payload))
        finally:
            for op in reversed(ops):
                op.close()


if __name__ == "__main__":
    unittest.main()
