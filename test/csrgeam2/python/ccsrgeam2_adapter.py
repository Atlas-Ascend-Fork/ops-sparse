# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Typed GPU/NPU adapter for the published Ccsrgeam2 ATK samples."""
import ctypes as ct
import hashlib
import os
from pathlib import Path

import torch

P, I, Z = ct.c_void_p, ct.c_int, ct.c_size_t
GEAM = [P, I, I, P, P, I, P, P, P, P, P, I, P, P, P, P, P, P, P]
NNZ = [P, I, I, P, I, P, P, P, I, P, P, P, P, P, P]
INPUTS = ("row_a", "col_a", "val_a", "row_b", "col_b", "val_b", "alpha", "beta")
CONTRACT = "ccsrgeam2-" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def validate(values):
    # Reuse the official validator for dimensions, pointer mode, bases, dtypes and row bounds.
    from performance.gpu_adapter import _validate
    for name in INPUTS:
        if not isinstance(values.get(name), torch.Tensor):
            raise ValueError(f"missing or invalid required tensor {name}")
    capacity = _validate(values)
    for name in INPUTS:
        if values[name].is_conj() or values[name].is_neg():
            raise ValueError(f"{name}: materialized physical values required")
    for suffix in ("a", "b"):
        col, row = values["col_" + suffix], values["row_" + suffix]
        if col.numel() < 2:
            continue
        invalid = col[1:] <= col[:-1]
        splits = (row[1:-1].long() - values["base_" + suffix])
        splits = splits[(splits > 0) & (splits < col.numel())]
        invalid[splits - 1] = False
        if torch.any(invalid):
            raise ValueError(f"CSR {suffix} requires strictly increasing columns in each row")
    return capacity


def _check_buffer_range_alias(name, expected_device, begin, end, ranges):
    if name in INPUTS:
        return
    for other, loc, left, right in ranges:
        if loc == expected_device and begin < right and left < end:
            raise ValueError(f"illegal storage alias: {name} overlaps {other}")


def _validate_single_buffer(name, tensor, dtype, required, expected_device, mode, ranges):
    if not isinstance(tensor, torch.Tensor) or tensor.device != expected_device or tensor.dtype != dtype:
        raise ValueError(f"{name}: wrong device, dtype or layout for {mode} pointer mode")
    if not tensor.is_contiguous() or tensor.is_conj() or tensor.is_neg():
        raise ValueError(f"{name}: wrong device, dtype or layout for {mode} pointer mode")
    if tensor.numel() < required:
        raise ValueError(f"{name}: capacity {tensor.numel()} < required {required}")
    if not required:
        return
    begin = tensor.data_ptr()
    align = 4 if name == "workspace" else min(tensor.element_size(), 4)
    if not begin or begin % align:
        raise ValueError(f"{name}: missing or misaligned pointer")
    end = begin + required * tensor.element_size()
    _check_buffer_range_alias(name, expected_device, begin, end, ranges)
    ranges.append((name, expected_device, begin, end))


def validate_buffers(buffers, workspace, workspace_bytes, rows, counts, capacity, mode, device):
    """Check logical tensor extents and storage ranges before exposing raw addresses."""
    scalar_device = torch.device("cpu") if mode == "host" else device
    layout = {
        "row_a": (torch.int32, rows + 1, device), "row_b": (torch.int32, rows + 1, device),
        "col_a": (torch.int32, counts[0], device), "col_b": (torch.int32, counts[1], device),
        "val_a": (torch.complex64, counts[0], device), "val_b": (torch.complex64, counts[1], device),
        "alpha": (torch.complex64, 1, scalar_device), "beta": (torch.complex64, 1, scalar_device),
        "row_c": (torch.int32, rows + 1, device), "col_c": (torch.int32, capacity, device),
        "val_c": (torch.complex64, capacity, device), "nnz_c": (torch.int32, 1, scalar_device),
        "workspace": (torch.uint8, workspace_bytes, device),
    }
    ranges = []
    for name, (dtype, required, expected_device) in layout.items():
        tensor = workspace if name == "workspace" else buffers.get(name)
        _validate_single_buffer(name, tensor, dtype, required, expected_device, mode, ranges)


def _resolve_runtime(backend, device_id):
    if backend == "npu":
        import torch_npu  # Registers the device and stream runtime.
        runtime, kind = torch.npu, "npu"
    elif backend == "gpu":
        runtime, kind = torch.cuda, "cuda"
    else:
        raise ValueError(f"unsupported backend {backend}")
    if type(device_id) is not int or not 0 <= device_id < runtime.device_count():
        raise ValueError(f"invalid {kind} device index {device_id}")
    return runtime, kind


class Native:
    def __init__(self, backend):
        functions = {
            "Create": [ct.POINTER(P)], "Destroy": [P],
            "CreateMatDescr": [ct.POINTER(P)], "DestroyMatDescr": [P],
            "SetMatType": [P, I], "SetMatIndexBase": [P, I], "SetPointerMode": [P, I],
            "SetStream": [P, P], "GetStream": [P, ct.POINTER(P)], "GetVersion": [P, ct.POINTER(I)],
            "Ccsrgeam2_bufferSizeExt": GEAM + [ct.POINTER(Z)],
            "Xcsrgeam2Nnz": NNZ, "Ccsrgeam2": GEAM + [P],
        }
        if backend == "gpu":
            from performance.cuda_runtime import CuSparse
            prefix = "cusparse"
            self.lib = CuSparse({prefix + name: args for name, args in functions.items()}).library
        elif backend == "npu":
            prefix = "aclsparse"
            self.lib = ct.CDLL(os.environ.get("OPS_SPARSE_LIBRARY", "libops_sparse.so"))
        else:
            raise ValueError(f"unknown device {backend}")
        self.functions = {}
        for name, args in functions.items():
            fn = getattr(self.lib, prefix + name)
            fn.argtypes = args
            fn.restype = None if backend == "npu" and name in ("SetMatType", "SetMatIndexBase") else I
            self.functions[name] = fn

    def call(self, name, *args):
        status = self.functions[name](*args)
        if status:
            raise RuntimeError(f"{self.functions[name].__name__} returned {status}")


class Operation:
    def __init__(self, backend, values, device_id):
        capacity = validate(values)
        self.backend = backend
        self.runtime, kind = _resolve_runtime(backend, device_id)
        self.device = torch.device(kind, device_id)
        self.api = Native(backend)
        self.stream = self.runtime.current_stream(self.device)
        self.handle = P()
        self.handle_workspace = P()
        self.handle_workspace_size = Z()
        self.stream_id = 0
        self.version = I()
        self.baseline = 0
        self.peak_at_start = 0
        self.descriptors = []
        self.tensors = {}
        self.workspace_bytes = 0
        self.workspace = None
        self.nnz_args = None
        self.struct_out = None
        self.compute_args = None
        self.count = 0
        self.output = None
        self.closed = False
        self.memory_trace = None
        self.initial = {name: values[name].detach().clone() for name in INPUTS}
        self.m, self.n = values["m"], values["n"]
        self.mode = values["pointer_mode"]
        self.bases = tuple(values["base_" + s] for s in "abc")
        self.counts = tuple(values["col_" + s].numel() for s in "ab")
        try:
            with self.runtime.device(self.device), self.runtime.stream(self.stream):
                self._init_native_state(backend, kind, device_id, values, capacity)
        except BaseException as original:
            try:
                self.close()
            except Exception as cleanup:
                raise original from cleanup
            raise

    def reset(self, phase="combined"):
        self._check_open()
        if phase not in ("nnz", "compute", "combined"):
            raise ValueError("invalid phase")
        with self.runtime.device(self.device), self.runtime.stream(self.stream):
            if phase == "compute":
                self.run_nnz()
            else:
                self.tensors["nnz_c"].fill_(-1)
                self.tensors["row_c"].fill_(-1)
            self.tensors["col_c"].fill_(-1)
            self.tensors["val_c"].zero_()

    def run_nnz(self):
        self._prepare_native_launch()
        self.api.call("Xcsrgeam2Nnz", *self.nnz_args)
        return self.struct_out

    def run_compute(self):
        self._prepare_native_launch()
        self.api.call("Ccsrgeam2", *self.compute_args)
        return self.output

    def run_combined(self):
        self.run_nnz()
        return self.run_compute()

    def event(self):
        return self.runtime.Event(enable_timing=True)

    def synchronize(self):
        self.stream.synchronize()

    def update_values(self, val_a, val_b):
        self._check_open()
        updates = {"val_a": val_a, "val_b": val_b}
        for name, value in updates.items():
            if value.dtype != torch.complex64 or value.shape != self.initial[name].shape or value.device.type != "cpu":
                raise ValueError(f"invalid replacement {name}")
            if not value.is_contiguous() or value.is_conj() or value.is_neg():
                raise ValueError(f"invalid replacement {name}")
        with self.runtime.device(self.device), self.runtime.stream(self.stream):
            for name, value in updates.items():
                self.tensors[name][:value.numel()].copy_(value.reshape(-1))
                self.initial[name] = value.clone()

    def assert_inputs_unchanged(self):
        self._check_open()
        self.synchronize()
        for name, expected in self.initial.items():
            got = self.tensors[name][:expected.numel()].detach().cpu()
            if not torch.equal(got.view(torch.uint8), expected.reshape(-1).view(torch.uint8)):
                raise AssertionError(name + " changed")

    def execution_metadata(self):
        return dict(library_version=self.version.value, device_model=self.runtime.get_device_name(self.device),
                    allocation_configuration="Torch CSR outputs sized by synchronized native nnz before sampling",
                    async_conditions="caller stream; host nnz may synchronize", pointer_mode=self.mode,
                    stream_binding_evidence={"native_get_stream": self.stream_id}, measurement_range="public_api_event",
                    wrapper_contract=CONTRACT, queried_workspace_bytes=self.workspace_bytes)

    def memory_info(self):
        self._check_open()
        self.synchronize()
        sizes = 12 * (self.m + 1) + 12 * (sum(self.counts) + self.count) + 20
        if self.memory_trace:
            logical = {name: tensor.numel() * tensor.element_size() for name, tensor in self.tensors.items()
                       if tensor.device.type == "npu"}
            for suffix, count in zip("abc", (*self.counts, self.count)):
                for field in ("col_", "val_"):
                    name = field + suffix
                    logical[name] = count * self.tensors[name].element_size()
            usage = self.memory_trace.measure(self.tensors, self.workspace, self.handle_workspace.value,
                                              self.handle_workspace_size.value, logical)
            return dict(self.execution_metadata(), io_bytes=sizes, **usage)
        peak = int(self.runtime.max_memory_allocated(self.device))
        return dict(self.execution_metadata(), io_bytes=sizes, baseline_bytes=self.baseline, peak_bytes=peak,
                    extra_peak_bytes=max(peak - self.baseline, 0), allocator_peak_before_setup=self.peak_at_start,
                    actual_native_allocations_included=False,
                    allocation_evidence="Torch process allocator high-water mark; external native tracing required")

    def close(self):
        if self.closed:
            return
        self.closed = True
        first_error = None
        try:
            self.synchronize()
        except Exception as exc:
            first_error = exc
        for name, obj in [("DestroyMatDescr", d) for d in reversed(self.descriptors)] + [("Destroy", self.handle)]:
            if obj:
                try:
                    self.api.call(name, obj)
                except Exception as exc:
                    first_error = first_error or exc
        if self.memory_trace:
            try:
                self.memory_trace.stop()
            except Exception as exc:
                first_error = first_error or exc
        self.descriptors.clear()
        self.tensors.clear()
        self.handle = self.workspace = self.struct_out = self.output = None
        self.initial.clear()
        if first_error is not None:
            raise first_error

    def _init_native_state(self, backend, kind, device_id, values, capacity):
        self.baseline = int(self.runtime.memory_allocated(self.device))
        self.peak_at_start = int(self.runtime.max_memory_allocated(self.device))
        if backend == "npu" and (library := os.environ.get("CCSRGEAM2_MEMORY_TRACE_LIBRARY")):
            from ccsrgeam2_memory import NativeMemoryTrace
            self.synchronize()
            self.memory_trace = NativeMemoryTrace(library, device_id)
        self.api.call("Create", ct.byref(self.handle))
        if self.memory_trace:
            self._query_handle_workspace()
        self._bind_stream_and_descriptors(kind)
        self._stage_inputs(values)
        self._prepare_outputs(capacity)
        self.version = I()
        self.api.call("GetVersion", self.handle, ct.byref(self.version))

    def _query_handle_workspace(self):
        get_workspace = self.api.lib.aclsparseGetWorkspace
        get_workspace.argtypes = [P, ct.POINTER(P), ct.POINTER(Z)]
        get_workspace.restype = I
        self.handle_workspace, self.handle_workspace_size = P(), Z()
        ws_rc = get_workspace(
            self.handle, ct.byref(self.handle_workspace), ct.byref(self.handle_workspace_size)
        )
        if ws_rc:
            raise RuntimeError("native handle workspace query failed")

    def _bind_stream_and_descriptors(self, kind):
        self.stream_id = int(getattr(self.stream, kind + "_stream"))
        self.api.call("SetStream", self.handle, P(self.stream_id))
        bound = P()
        self.api.call("GetStream", self.handle, ct.byref(bound))
        if (bound.value or 0) != self.stream_id:
            raise RuntimeError("native handle did not bind the requested stream")
        self.api.call("SetPointerMode", self.handle, int(self.mode == "device"))
        for base in self.bases:
            desc = P()
            self.api.call("CreateMatDescr", ct.byref(desc))
            self.descriptors.append(desc)
            self.api.call("SetMatType", desc, 0)
            self.api.call("SetMatIndexBase", desc, base)

    def _stage_inputs(self, values):
        buffers = self.tensors
        for name in INPUTS:
            src = values[name].reshape(-1)
            dev = "cpu" if self.mode == "host" and name in ("alpha", "beta") else self.device
            if src.numel():
                buffers[name] = src.to(dev, copy=True)
            else:
                buffers[name] = torch.empty(1, dtype=src.dtype, device=dev)
        if self.memory_trace:
            self.synchronize()
            self.memory_trace.mark_inputs()

    def _prepare_outputs(self, count_limit):
        buffers = self.tensors
        buffers["row_c"] = torch.empty(self.m + 1, dtype=torch.int32, device=self.device)
        buffers["nnz_c"] = torch.empty(1, dtype=torch.int32, device=buffers["alpha"].device)
        # Both libraries receive valid output pointers during the workspace query.
        # Only the nnz stage writes row_c and nnz_c. Values and columns are bound after it.
        buffers["col_c"] = torch.empty(1, dtype=torch.int32, device=self.device)
        buffers["val_c"] = torch.empty(1, dtype=torch.complex64, device=self.device)
        query_args, nnz_args = self._native_arguments()
        size = Z()
        self.api.call("Ccsrgeam2_bufferSizeExt", *query_args, ct.byref(size))
        self.workspace_bytes = size.value
        self.workspace = torch.empty(max(size.value, 1), dtype=torch.uint8, device=self.device)
        validate_buffers(buffers, self.workspace, size.value, self.m, self.counts, 1, self.mode, self.device)
        workspace_ptr = P(self.workspace.data_ptr())
        self.nnz_args = (*nnz_args, workspace_ptr)
        self.struct_out = buffers["nnz_c"], buffers["row_c"]
        self.run_nnz()
        self.synchronize()
        count = int(buffers["nnz_c"].item())
        if not 0 <= count <= count_limit:
            raise RuntimeError("native nnz exceeds the structural upper bound")
        if count > 1:
            del buffers["col_c"], buffers["val_c"]
            buffers["col_c"] = torch.empty(count, dtype=torch.int32, device=self.device)
            buffers["val_c"] = torch.empty(count, dtype=torch.complex64, device=self.device)
        validate_buffers(
            buffers, self.workspace, size.value, self.m, self.counts, max(count, 1), self.mode, self.device
        )
        compute_args, _ = self._native_arguments()
        self.compute_args = (*compute_args, workspace_ptr)
        self.count = count
        self.output = (*self.struct_out, buffers["col_c"][:count], buffers["val_c"][:count])

    def _native_arguments(self):
        p = {k: P(t.data_ptr()) for k, t in self.tensors.items()}
        a, b, c = self.descriptors
        na, nb = self.counts
        prefix = self.handle, self.m, self.n
        geam = (*prefix, p["alpha"], a, na, p["val_a"], p["row_a"], p["col_a"],
                p["beta"], b, nb, p["val_b"], p["row_b"], p["col_b"], c, p["val_c"], p["row_c"], p["col_c"])
        nnz = (*prefix, a, na, p["row_a"], p["col_a"], b, nb, p["row_b"], p["col_b"],
               c, p["row_c"], p["nnz_c"])
        return geam, nnz

    def _check_open(self):
        if self.closed:
            raise RuntimeError("operation is closed")

    def _prepare_native_launch(self):
        self._check_open()
        # Reading the raw NPU stream submits pending torch_npu host-queued work
        # before the ctypes call enqueues kernels on that same ACL stream.
        if self.backend == "npu" and self.stream.npu_stream != self.stream_id:
            raise RuntimeError("the bound NPU stream is no longer available")


def prepare_ccsrgeam2(device, values, device_id=0):
    return Operation("gpu" if device == "cuda" else device, values, device_id)
