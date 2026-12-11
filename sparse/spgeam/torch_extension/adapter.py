# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Standalone C-API test bridge for the native three-stage SpGEAM API."""

import json
import os
from pathlib import Path

import torch

from ....op_builder.builder import OpBuilder


class _Builder(OpBuilder):
    def sources(self):
        return ["csrc/sparse/spgeam/spgeam.cpp"]


_builder = _Builder("spgeam", category="sparse")
_arrays = ("row_a", "col_a", "val_a", "row_b", "col_b", "val_b")


def _validate_csr_side(v, side, m, index, dtype):
    row, col, val = (v[f"{key}_{side}"] for key in ("row", "col", "val"))
    if row.shape != (m + 1,) or col.ndim != 1 or val.shape != col.shape:
        raise ValueError("invalid SpGEAM CSR array lengths")
    if row.dtype != index or col.dtype != index or val.dtype != dtype:
        raise ValueError("mixed SpGEAM index or value types")
    if any(x.layout != torch.strided or not x.is_contiguous() for x in (row, col, val)):
        raise ValueError("SpGEAM requires contiguous CSR arrays")


def _validate_scalar(x, device, dtype):
    err = "SpGEAM requires one contiguous scalar of the value type on the host or selected device"
    if x.device.type != "cpu" and x.device != device:
        raise ValueError(err)
    if x.shape != (1,) or x.dtype != dtype or not x.is_contiguous():
        raise ValueError(err)


def _validate(v, device):
    m, n, base = (int(v[key]) for key in ("m", "n", "base"))
    if m < 0 or n < 0:
        raise ValueError("invalid SpGEAM attributes")
    if base not in (0, 1) or v["alg"] not in ("DEFAULT", "ALG1"):
        raise ValueError("invalid SpGEAM attributes")
    index, dtype = v["row_a"].dtype, v["val_a"].dtype
    if index not in (torch.int32, torch.int64) or dtype not in (torch.float32, torch.complex64):
        raise ValueError("unsupported SpGEAM index or value type")
    for side in ("a", "b"):
        _validate_csr_side(v, side, m, index, dtype)
    for name in ("alpha", "beta"):
        _validate_scalar(v[name], device, dtype)
    return m, n, base


def _active_allocated_blocks(device_index):
    blocks = {}
    snapshot = getattr(torch.npu, "memory_snapshot", None)
    if snapshot is None:
        return blocks
    for segment in snapshot():
        if segment.get("device") != device_index:
            continue
        addr = segment["address"]
        for block in segment["blocks"]:
            if block["state"] == "active_allocated":
                blocks[addr] = block["size"]
            addr += block["size"]
    return blocks


def _ptrs(tensors):
    return tuple(t.data_ptr() for t in tensors)


class _Operation:
    def __init__(self, v, device_id):
        self.device = torch.device("npu", device_id)
        m, n, base = _validate(v, self.device)
        self.stream = torch.npu.current_stream(self.device)
        self.plan = _builder.load().Plan()
        self.closed = False
        self.baseline = (0, 0)
        try:
            with torch.npu.device(self.device), torch.npu.stream(self.stream):
                self.inputs = tuple(v[k].detach().to(self.device, copy=True) for k in _arrays)
                # Keep independent Host copies alive for the native API's Host pointer mode.
                self.scalars = tuple(v[k].detach().to("cpu", copy=True) for k in ("alpha", "beta"))
                self.snapshots = tuple(t.detach().cpu().clone() for t in self.inputs + self.scalars)
                self.row = self.inputs[0].new_empty(m + 1)
                self.query_bytes = self.plan.prepare(
                    device_id, m, n, base, self.row.dtype == torch.int64,
                    self.inputs[2].dtype == torch.complex64, v["alg"] == "ALG1",
                    *_ptrs(self.scalars), self.inputs[1].numel(), _ptrs(self.inputs[:3]),
                    self.inputs[4].numel(), _ptrs(self.inputs[3:]), self.row.data_ptr(),
                )
                self.workspace = torch.empty(self.query_bytes + 127, dtype=torch.uint8, device=self.device)
                self.workspace_ptr = (self.workspace.data_ptr() + 127) & ~127
                nnz = self.plan.nnz(self.workspace_ptr)
                self.col = self.inputs[1].new_empty(nnz)
                self.val = self.inputs[2].new_empty(nnz)
                # Host descriptor output. This scalar is refreshed by every run_nnz.
                self.count = torch.tensor([nnz], dtype=torch.int64, device="cpu")
                self.output = (self.count, self.row, self.col, self.val)
                # The collector reads the preparation peak before resetting it for sampling.
                self._record_memory_baseline()
        except BaseException:
            self.close()
            raise

    def reset(self, scope="combined"):
        if scope not in ("nnz", "compute", "combined"):
            raise ValueError("invalid SpGEAM measurement scope")
        self.synchronize()
        if self.plan.query() != self.query_bytes:
            raise RuntimeError("workspace requirement changed for fixed SpGEAM inputs")
        if scope == "compute":
            self.run_nnz()
            self.plan.bind(_ptrs(self.output[1:]))

    def run_nnz(self):
        with torch.npu.device(self.device), torch.npu.stream(self.stream):
            actual = self.plan.nnz(self.workspace_ptr)
        if actual != self.col.numel():
            raise RuntimeError("SpGEAM changed nnz on fixed inputs")
        self.count[0] = actual
        return self.count, self.row

    def run_compute(self):
        with torch.npu.device(self.device), torch.npu.stream(self.stream):
            self.plan.compute(self.workspace_ptr)
        return self.output

    def run_combined(self):
        self.run_nnz()
        self.plan.bind(_ptrs(self.output[1:]))
        return self.run_compute()

    def synchronize(self):
        self.stream.synchronize()

    def assert_inputs_unchanged(self):
        self.synchronize()
        for actual, snapshot in zip(self.inputs + self.scalars, self.snapshots):
            if not torch.equal(actual.detach().cpu().view(torch.uint8), snapshot.view(torch.uint8)):
                raise AssertionError("SpGEAM modified an input")

    def reset_memory_peak(self):
        self._record_memory_baseline()
        torch.npu.reset_peak_memory_stats(self.device)

    def environment_info(self):
        # Deployment captures the driver, firmware, profiler, source commits and L2 evidence.
        path = os.environ.get("SPGEAM_ENVIRONMENT_FILE")
        data = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        data.setdefault("hardware_model", torch.npu.get_device_name(self.device))
        return data

    def memory_info(self):
        self.synchronize()
        allocated = torch.npu.max_memory_allocated(self.device)
        reserved = torch.npu.max_memory_reserved(self.device)
        free, total = torch.npu.mem_get_info(self.device)
        # The native plan owns only Host metadata. Query the separate library handle's workspace.
        harness_bytes = (
            sum(t.untyped_storage().nbytes() for t in self.snapshots)
            + self.count.untyped_storage().nbytes()
        )
        result = dict(
            workspace_query_bytes=self.query_bytes,
            descriptor_device_bytes=0,
            other_native_device_bytes=self.plan.native_workspace(),
            device_free_bytes=free,
            device_total_bytes=total,
            harness_bytes=harness_bytes,
            allocator_baseline_allocated_bytes=self.baseline[0],
            allocator_baseline_reserved_bytes=self.baseline[1],
            allocator_peak_allocated_bytes=allocated,
            allocator_peak_reserved_bytes=reserved,
            allocator_increment_allocated_bytes=allocated - self.baseline[0],
            allocator_increment_reserved_bytes=reserved - self.baseline[1],
            l2_bytes=self.environment_info().get("l2_bytes"),
        )
        # Resolve individual allocations including allocator rounding.
        blocks = _active_allocated_blocks(self.device.index)
        sizes = [blocks.get(t.data_ptr()) if t.numel() else 0 for t in self.inputs + self.output[1:]]
        result["io_buffer_capacity_bytes"] = sizes
        result["device_io_allocation_bytes"] = sum(sizes) if None not in sizes else None
        result["workspace_allocation_bytes"] = blocks.get(self.workspace.data_ptr())
        return result

    def close(self):
        if self.closed:
            return
        try:
            with torch.npu.device(self.device):
                try:
                    self.synchronize()
                finally:
                    self.plan.close()
        finally:
            self.closed = True
            self.inputs = self.scalars = self.snapshots = self.output = ()
            self.workspace = self.row = self.col = self.val = self.count = None

    def _record_memory_baseline(self):
        self.synchronize()
        self.baseline = (torch.npu.memory_allocated(self.device), torch.npu.memory_reserved(self.device))


def prepare_spgeam(*, backend, values, device_id=0):
    if backend == "gpu":
        # This module is supplied by external benchmark suites on their import path.
        from performance.gpu_adapter import prepare_spgeam as gpu_prepare
        return gpu_prepare(backend=backend, values=values, device_id=device_id)
    if backend != "npu":
        raise ValueError("SpGEAM backend must be npu or gpu")
    return _Operation(values, device_id)
