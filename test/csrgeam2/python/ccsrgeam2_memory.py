# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reconstruct this operation's live device allocations from raw CANN msPTI events."""
from bisect import bisect_left, bisect_right
import csv
from itertools import accumulate
import ctypes as ct
import hashlib
import os
import threading
import time
import uuid
from pathlib import Path


def _build_allocation_blocks(rows, pid, device):
    live = {}
    blocks = []
    events = sorted((r for r in rows if r["pid"] == pid and r["device"] == device and r["kind"] != 2),
                    key=lambda r: (r["end"], r["start"], r["correlation"]))
    for row in events:
        op, address, size = (row[key] for key in ("op", "address", "bytes"))
        if row["kind"] != 1 or not address:
            raise ValueError(f"unsupported device allocation record {row}")
        if row["end"] < row["start"] or not row["end"]:
            raise ValueError(f"unsupported device allocation record {row}")
        if op == 0 and address not in live and size > 0:
            live[address] = len(blocks)
            blocks.append(dict(address=address, size=size, begin=row["end"], end=None, io=0))
        elif op == 1 and address in live:
            block = blocks[live.pop(address)]
            block["end"] = row["end"]
            if size not in (0, block["size"]):
                raise ValueError(f"release size disagrees with allocation: {row}")
        else:
            raise ValueError(f"unpaired release, unrecognized operation, or duplicate address: {row}")
    return live, blocks


def _find_containing_blocks(blocks, live, address, size):
    containing = []
    for block_idx in live.values():
        block = blocks[block_idx]
        if block["address"] <= address and address + size <= block["address"] + block["size"]:
            containing.append(block_idx)
    return containing


def _account_buffer_io(blocks, live, buffers, logical_io_bytes):
    workspaces = {"handle_workspace", "operator_workspace"}
    if logical_io_bytes is None:
        logical_io_bytes = {name: size for name, (_, size) in buffers.items() if name not in workspaces}
    if set(logical_io_bytes) != set(buffers) - workspaces:
        raise ValueError("logical device I/O inventory must match the non-workspace buffers")
    spans = []
    for name, (address, size) in buffers.items():
        logical_size = logical_io_bytes.get(name, 0)
        if type(size) is not int or type(logical_size) is not int or not 0 <= logical_size <= size:
            raise ValueError(f"{name} has an invalid logical/physical range")
        if size == 0 and name not in workspaces:
            # An empty tensor has no native range. A nonempty sentinel stays in the timeline.
            continue
        containing = _find_containing_blocks(blocks, live, address, size)
        if size <= 0 or len(containing) != 1:
            raise ValueError(f"{name} has no unique live native backing allocation; use uncached allocations")
        if any(lo < address + size and address < hi for lo, hi in spans):
            raise ValueError(f"device buffer ranges overlap: {name}")
        spans.append((address, address + size))
        blocks[containing[0]]["io"] += logical_size


def _summarize_timeline(blocks, live, input_boundary):
    # The unclassified remainder includes all native temporaries, internal caches and allocation padding.
    changes = []
    baseline = peak = workspace_peak = total = workspace = 0
    for b in blocks:
        residual = b["size"] - b["io"]
        changes.append((b["begin"], b["size"], residual))
        if b["end"] is not None:
            changes.append((b["end"], -b["size"], -residual))
        if b["begin"] <= input_boundary and (b["end"] is None or b["end"] > input_boundary):
            baseline += b["size"]
    # For simultaneous end timestamps count allocations before releases (conservative at clock resolution).
    for _, delta, residual in sorted(changes, key=lambda c: (c[0], -c[1])):
        total += delta
        workspace += residual
        peak = max(peak, total)
        workspace_peak = max(workspace_peak, workspace)
    if not live or not baseline or peak < baseline:
        raise ValueError("incomplete allocation timeline")
    return dict(baseline_bytes=baseline, peak_bytes=peak, extra_peak_bytes=peak - baseline,
                workspace_peak_bytes=workspace_peak)


def reconstruct(rows, pid, device, input_boundary, buffers, logical_io_bytes=None):
    live, blocks = _build_allocation_blocks(rows, pid, device)
    _account_buffer_io(blocks, live, buffers, logical_io_bytes)
    return _summarize_timeline(blocks, live, input_boundary)


class NativeMemoryTrace:
    def __init__(self, library, device):
        if os.environ.get("PYTORCH_NO_NPU_MEMORY_CACHING") != "1":
            raise ValueError("set PYTORCH_NO_NPU_MEMORY_CACHING=1 before starting the memory job")
        self.pid, self.device = os.getpid(), int(device)
        self.lib = ct.CDLL(str(Path(library).resolve(strict=True)))
        self.lib.ccsr_mem_start.argtypes = [ct.c_char_p]
        self.lib.ccsr_mem_stop.argtypes = [ct.POINTER(ct.c_size_t)]
        self.lib.ccsr_mem_time.argtypes = [ct.POINTER(ct.c_uint64)]
        directory = os.environ.get("CCSRGEAM2_MEMORY_RAW_DIR")
        if directory is None:
            directory = Path(os.environ["CCSRGEAM2_RECORD_DIR"]) / "native_allocations"
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"npu-{self.pid}-{uuid.uuid4().hex}.csv"
        self.stopped = False
        self.boundary = None
        self.poll_thread = None
        self.device_samples = []
        self.poll_error = None
        self.poll_stop = threading.Event()
        self.tool = "CANN msPTI MSPTI_ACTIVITY_KIND_MEMORY"
        if hasattr(self.lib, "ccsr_mem_info"):
            self.tool = "AscendCL allocation calls and aclrtGetMemInfo(ACL_HBM_MEM)"
            self.lib.ccsr_mem_context.argtypes = [ct.POINTER(ct.c_void_p)]
            self.lib.ccsr_mem_bind.argtypes = [ct.c_void_p]
            self.lib.ccsr_mem_info.argtypes = [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
            self.context = ct.c_void_p()
            self.check(self.lib.ccsr_mem_context(ct.byref(self.context)), "context")
            self.sample_device("start")
        self.summary = None
        self.check(self.lib.ccsr_mem_start(os.fsencode(self.path)), "enable")
        if self.device_samples:
            self.poll_thread = threading.Thread(target=self.poll_device, daemon=True)
            self.poll_thread.start()

    @staticmethod
    def check(status, step):
        if status:
            raise RuntimeError(f"native memory trace {step} failed with status {status}")

    def sample_device(self, label):
        free, total = ct.c_size_t(), ct.c_size_t()
        start = time.monotonic_ns()
        self.check(self.lib.ccsr_mem_info(ct.byref(free), ct.byref(total)), "device memory query")
        end = time.monotonic_ns()
        if not 0 < free.value <= total.value:
            raise ValueError("invalid device memory capacity")
        self.device_samples.append((end, start, free.value, total.value, label))

    def poll_device(self):
        try:
            self.check(self.lib.ccsr_mem_bind(self.context), "sampler thread context")
            while not self.poll_stop.is_set():
                self.sample_device("poll")
                self.poll_stop.wait(.001)
        except Exception as exc:
            self.poll_error = exc

    def mark_inputs(self):
        timestamp = ct.c_uint64()
        self.check(self.lib.ccsr_mem_time(ct.byref(timestamp)), "input boundary")
        self.boundary = timestamp.value
        if self.poll_thread:
            self.sample_device("inputs")

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        dropped = ct.c_size_t()
        try:
            self._stop_poller()
        finally:
            self.check(self.lib.ccsr_mem_stop(ct.byref(dropped)), "flush")
        if self.poll_error:
            raise self.poll_error
        if dropped.value:
            raise RuntimeError(f"msPTI dropped {dropped.value} allocation records")

    def measure(self, tensors, scratch, handle_address, handle_size, logical_io_bytes=None):
        if self.summary is not None:
            return self.summary
        self.stop()
        if not self.boundary or not handle_address or not handle_size:
            raise ValueError("missing input boundary or native handle workspace")
        buffers = {name: (tensor.data_ptr(), tensor.numel() * tensor.element_size())
                   for name, tensor in tensors.items() if tensor.device.type == "npu"}
        buffers.update(handle_workspace=(handle_address, handle_size),
                       operator_workspace=(scratch.data_ptr(), scratch.numel() * scratch.element_size()))
        with self.path.open() as raw:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(raw)]
        if logical_io_bytes is None:
            logical_io_bytes = {name: size for name, (_, size) in buffers.items()
                                if name not in ("handle_workspace", "operator_workspace")}
        summary = reconstruct(rows, self.pid, self.device, self.boundary, buffers, logical_io_bytes)
        storage_summary = reconstruct(rows, self.pid, self.device, self.boundary, buffers)
        # Embed original rows as well as their file digest so exported ATK records remain portable.
        proof = dict(tool=self.tool, raw_file=self.path.name,
                     sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(), process_id=self.pid,
                     device_id=self.device, input_boundary_ns=self.boundary, dropped_records=0,
                     pointer_bytes=buffers, records=rows, logical_device_io_bytes=logical_io_bytes,
                     physical_zero_length=[name for name, (_, size) in buffers.items() if size == 0],
                     logical_zero_length=[name for name, size in logical_io_bytes.items() if size == 0],
                     buffer_reserve_bytes={name: buffers[name][1] - size for name, size in logical_io_bytes.items()},
                     traced_workspace_with_buffer_capacity_io_bytes=storage_summary["workspace_peak_bytes"],
                     traced_workspace_with_logical_io_bytes=summary["workspace_peak_bytes"],
                     scope=(
                         "allocation events observed by the configured native tracer from before handle creation "
                         "through synchronized memory_info"
                     ),
                     workspace=(
                         "native requests outside logical device I/O, plus maximum unmatched device growth "
                         "where a gauge is available"
                     ),
                     allocator="PYTORCH_NO_NPU_MEMORY_CACHING=1")
        if self.device_samples:
            extra, observations = self.device_crosscheck(rows, summary)
            proof["device_memory"] = observations
            summary.update(extra)
        summary.update(actual_native_allocations_included=True, allocation_evidence=proof,
                       handle_workspace_bytes=handle_size)
        self.summary = summary
        return summary

    def device_crosscheck(self, rows, summary):
        samples = self.device_samples
        capacities = {s[3] for s in samples}
        if len(samples) < 3 or len(capacities) != 1 or samples[0][4] != "start":
            raise ValueError("incomplete device-total memory series")
        device_deltas = [samples[0][2] - s[2] for s in samples]
        inputs = next(
            (d for d, s in zip(device_deltas, samples) if s[4] == "inputs"),
            None,
        )
        if inputs is None:
            raise ValueError("missing inputs sample in device-total memory series")
        # A device gauge can change while aclrtMalloc/Free is still in flight. Count all
        # known allocations that could overlap the gauge query before labeling a rise unexplained.
        by_address, starts, releases = {}, [], []
        events = sorted((r for r in rows if r["pid"] == self.pid and r["device"] == self.device and r["kind"] == 1),
                        key=lambda r: (r["end"], r["start"], r["correlation"]))
        for row in events:
            if row["op"] == 0:
                by_address[row["address"]] = row["bytes"]
                starts.append((row["start"], row["bytes"]))
            else:
                releases.append((row["end"], by_address.pop(row["address"])))
        starts.sort()
        releases.sort()
        start_times = [t for t, _ in starts]
        release_times = [t for t, _ in releases]
        allocated = list(accumulate((size for _, size in starts), initial=0))
        released = list(accumulate((size for _, size in releases), initial=0))
        unaccounted = 0
        for delta, (end, start, _, _, _) in zip(device_deltas, samples):
            upper = allocated[bisect_right(start_times, end)] - released[bisect_left(release_times, start)]
            unaccounted = max(unaccounted, delta - upper)
        # The device gauge includes runtime allocations, page rounding, and other users of this device.
        # Attribute every observed excess conservatively; preserve the interval for missed sub-sample transients.
        native_peak = summary["peak_bytes"]
        peak = max(native_peak, max(device_deltas), inputs)
        baseline = max(summary["baseline_bytes"], inputs)
        file = self.path.with_suffix(".device.csv")
        observed = dict(raw_file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest(), samples=samples,
                        max_interval_ns=max(b[0] - a[0] for a, b in zip(samples, samples[1:])),
                        max_query_time_ns=max(end - start for end, start, *_ in samples),
                        target_interval_ns=1000000, native_requested_peak_bytes=native_peak,
                        max_device_growth_bytes=max(device_deltas), maximum_unmatched_growth_bytes=unaccounted,
                        limitation=(
                            "device-wide gauge; changes shorter than the measured interval may be missed, "
                            "and page rounding/concurrent clients can increase unattributed bytes"
                        ))
        return dict(baseline_bytes=baseline, peak_bytes=peak, extra_peak_bytes=peak - baseline,
                    workspace_peak_bytes=summary["workspace_peak_bytes"] + unaccounted), observed

    def _stop_poller(self):
        if not self.poll_thread:
            return
        self.poll_stop.set()
        self.poll_thread.join()
        self.sample_device("end")
        self.device_samples.sort()
        with self.path.with_suffix(".device.csv").open("x") as out:
            writer = csv.writer(out)
            writer.writerow(
                ("end_monotonic_ns", "begin_monotonic_ns", "free_bytes", "total_bytes", "label")
            )
            writer.writerows(self.device_samples)
