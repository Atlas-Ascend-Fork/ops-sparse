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
"""True native-inclusive HBM peak + L2 workspace verifier for MEM-001 and P-001/P-002/P-003.

Uses official acceptance_common/{harness.py,scatter.py} data construction without modifying test_cases/.
Run with:
  LD_PRELOAD=/path/to/libnative_alloc_trace.so python3 verify_memory_l2.py --test-dir ... --output ...
"""

import argparse
import csv
import ctypes
import importlib
import json
import logging
import sys
from pathlib import Path

import torch

import torch_npu

LOGGER = logging.getLogger("verify_memory_l2")


def load_tracer():
    """Load optional LD_PRELOAD native ACL allocation tracer symbols."""
    lib = ctypes.CDLL(None)
    for fn_name in [
        "native_trace_reset_peak",
        "native_trace_current_bytes",
        "native_trace_peak_bytes",
        "native_trace_malloc_calls",
        "native_trace_free_calls",
    ]:
        if not hasattr(lib, fn_name):
            return None
    lib.native_trace_current_bytes.restype = ctypes.c_uint64
    lib.native_trace_peak_bytes.restype = ctypes.c_uint64
    lib.native_trace_malloc_calls.restype = ctypes.c_uint64
    lib.native_trace_free_calls.restype = ctypes.c_uint64
    return lib


def query_l2_cache_bytes(device_id: int = 0) -> int:
    """Query ACL_DEV_ATTR_L2_CACHE_SIZE (attribute 302) for device_id."""
    acl = ctypes.CDLL("libascendcl.so")
    acl.aclrtGetDeviceInfo.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    acl.aclrtGetDeviceInfo.restype = ctypes.c_int
    val = ctypes.c_int64(0)
    ret = acl.aclrtGetDeviceInfo(ctypes.c_uint32(device_id), ctypes.c_int(302), ctypes.byref(val))
    if ret != 0:
        raise RuntimeError(f"aclrtGetDeviceInfo(ACL_DEV_ATTR_L2_CACHE_SIZE=302) returned {ret}")
    return int(val.value)


def _compute_io_bytes(data, self_t, src_t, entry, do_bwd):
    io_bytes = sum(
        v.untyped_storage().nbytes()
        for k, v in data.items()
        if isinstance(v, torch.Tensor) and (k != "grad_output" or do_bwd)
    )
    if entry != "inplace":
        io_bytes += self_t.numel() * self_t.element_size()
    if do_bwd:
        io_bytes += (self_t.numel() + src_t.numel()) * src_t.element_size()
    return io_bytes


def _run_forward_entry(self_t, dim, idx_t, src_t, inc, entry, out_buf):
    if entry == "functional":
        return torch.scatter_reduce(self_t, dim, idx_t, src_t, reduce="prod", include_self=inc)
    if entry == "out":
        return torch.scatter_reduce(self_t, dim, idx_t, src_t, reduce="prod", include_self=inc, out=out_buf)
    work_s = self_t.clone()
    work_s.scatter_reduce_(dim, idx_t, src_t, reduce="prod", include_self=inc)
    return work_s


def _run_measured_pass(tensors, spec, device_id):
    self_t, idx_t, src_t, grad_t, out_buf = tensors
    entry = spec.get("entry")
    dim = int(spec.get("dim", 0))
    inc = bool(spec.get("include_self"))
    if bool(spec.get("backward", False)):
        s_in = self_t.detach().requires_grad_(True)
        v_in = src_t.detach().requires_grad_(True)
        work_s = s_in.clone() if entry == "inplace" else s_in
        if entry == "functional":
            out_y = torch.scatter_reduce(work_s, dim, idx_t, v_in, reduce="prod", include_self=inc)
        else:
            out_y = work_s.scatter_reduce_(dim, idx_t, v_in, reduce="prod", include_self=inc)
        gs, gv = torch.autograd.grad(out_y, (s_in, v_in), grad_t)
        torch.npu.synchronize(device_id)
        del gs, gv, out_y, work_s, s_in, v_in
        return
    with torch.no_grad():
        res = _run_forward_entry(self_t, dim, idx_t, src_t, inc, entry, out_buf)
        del res
    torch.npu.synchronize(device_id)


def _query_workspaces(ext, tensors, spec):
    self_t, idx_t, src_t, grad_t, out_buf = tensors
    dim = int(spec.get("dim", 0))
    inc = bool(spec.get("include_self"))
    out_ref = out_buf if out_buf is not None else self_t
    fwd_ws = int(ext.query_forward_workspace_bytes(self_t, dim, idx_t, src_t, inc, out_ref))
    bwd_ws = 0
    if bool(spec.get("backward", False)):
        bwd_ws = int(ext.query_backward_workspace_bytes(grad_t, self_t, dim, idx_t, src_t, inc, True, True))
    return fwd_ws, bwd_ws


def _build_mem_record(label, spec, io_bytes, stats, ws_pair, gpu_extra_bytes):
    pre_alloc, base_alloc, peak_alloc, post_alloc, base_res, peak_res = stats[:6]
    tracer_on, pre_nat, base_nat, peak_nat, post_nat = stats[6:]
    fwd_ws_bytes, bwd_ws_bytes = ws_pair
    extra_alloc = max(0, peak_alloc - base_alloc)
    extra_native = max(0, peak_nat - base_nat) if tracer_on else None
    min_limit = 16 * 1024 * 1024
    limit_bytes = max(min_limit, int(1.5 * gpu_extra_bytes)) if gpu_extra_bytes is not None else min_limit
    return {
        "label": label, "spec": spec, "io_bytes": io_bytes, "io_mib": round(io_bytes / (1024 ** 2), 3),
        "pre_prepare_alloc_bytes": pre_alloc, "input_ready_baseline_alloc_bytes": base_alloc,
        "peak_alloc_bytes": peak_alloc, "extra_alloc_bytes": extra_alloc,
        "extra_alloc_mib": round(extra_alloc / (1024 ** 2), 3),
        "input_ready_baseline_reserved_bytes": base_res, "peak_reserved_bytes": peak_res,
        "native_tracer_active": tracer_on, "native_pre_prepare_bytes": pre_nat,
        "native_baseline_bytes": base_nat, "native_peak_bytes": peak_nat,
        "native_extra_bytes": extra_native, "native_post_bytes": post_nat, "post_alloc_bytes": post_alloc,
        "forward_workspace_bytes": fwd_ws_bytes, "backward_workspace_bytes": bwd_ws_bytes,
        "max_workspace_bytes": max(fwd_ws_bytes, bwd_ws_bytes), "gpu_extra_alloc_bytes": gpu_extra_bytes,
        "extra_limit_bytes": limit_bytes, "extra_peak_pass": extra_alloc <= limit_bytes,
        "native_extra_pass": (extra_native <= limit_bytes) if extra_native is not None else None,
        "leaked_alloc_bytes": post_alloc - base_alloc,
    }


def measure_spec(ctx, label, spec, seed, gpu_extra_bytes=None):
    """Measure allocator + native HBM peak and exact C API workspace bytes for one spec."""
    harness_mod, scatter_mod = ctx.get("harness"), ctx.get("scatter")
    device_id, tracer, ext = ctx.get("device_id"), ctx.get("tracer"), ctx.get("ext")
    torch.npu.set_device(device_id)
    torch.npu.synchronize(device_id)
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats(device_id)
    pre_alloc = int(torch.npu.memory_allocated(device_id))
    pre_native = int(tracer.native_trace_current_bytes()) if tracer else None

    sample = harness_mod.performance_sample(scatter_mod.sample_shape("scatter_prod", spec), seed)
    cpu_data = scatter_mod.materialize(spec, sample)
    data = getattr(scatter_mod, "_move")(cpu_data, f"npu:{device_id}")
    self_t, idx_t, src_t = data.get("self"), data.get("index"), data.get("src")
    grad_t = data.get("grad_output")
    entry, dim, inc = spec.get("entry"), int(spec.get("dim", 0)), bool(spec.get("include_self"))
    out_buf = torch.zeros_like(self_t) if entry == "out" else None
    tensors = (self_t, idx_t, src_t, grad_t, out_buf)
    io_bytes = _compute_io_bytes(data, self_t, src_t, entry, bool(spec.get("backward", False)))

    with torch.no_grad():
        res = _run_forward_entry(self_t, dim, idx_t, src_t, inc, entry, out_buf)
        del res
    torch.npu.synchronize(device_id)
    ws_pair = _query_workspaces(ext, tensors, spec)

    torch.npu.reset_peak_memory_stats(device_id)
    if tracer:
        tracer.native_trace_reset_peak()
    base_alloc = int(torch.npu.memory_allocated(device_id))
    base_res = int(torch.npu.memory_reserved(device_id))
    base_native = int(tracer.native_trace_current_bytes()) if tracer else None
    _run_measured_pass(tensors, spec, device_id)

    stats = (
        pre_alloc, base_alloc, int(torch.npu.max_memory_allocated(device_id)),
        int(torch.npu.memory_allocated(device_id)), base_res, int(torch.npu.max_memory_reserved(device_id)),
        tracer is not None, pre_native, base_native,
        int(tracer.native_trace_peak_bytes()) if tracer else None,
        int(tracer.native_trace_current_bytes()) if tracer else None,
    )
    del data, self_t, idx_t, src_t, grad_t, out_buf
    torch.npu.empty_cache()
    return _build_mem_record(label, spec, io_bytes, stats, ws_pair, gpu_extra_bytes)


def _build_mem001_spec():
    return {
        "symbol": "aclSparseScatterReduce_prod",
        "reduce": "prod",
        "dtype": "float32",
        "self_shape": [262144, 16],
        "index_shape": [4194304, 16],
        "src_shape": [4194304, 16],
        "dim": 0,
        "include_self": True,
        "entry": "functional",
        "layout": "contiguous",
        "pattern": "uniform",
        "backward": True,
        "sample_projection": "unit_magnitude",
        "category": "ordinary",
        "index_seed": 20261201,
    }


def _verify_multistream_lifecycle(device_id, tracer):
    torch.npu.synchronize(device_id)
    torch.npu.empty_cache()
    base_alloc = int(torch.npu.memory_allocated(device_id))
    base_native = int(tracer.native_trace_current_bytes()) if tracer else None
    s1 = torch.npu.Stream(device=device_id)
    s2 = torch.npu.Stream(device=device_id)
    dev = f"npu:{device_id}"
    for _ in range(5):
        with torch.npu.stream(s1):
            a1 = (torch.randn(128, 32, device=dev) * 0.2 + 1.0).requires_grad_(True)
            i1 = torch.randint(0, 128, (2048, 32), device=dev, dtype=torch.int64)
            v1 = (torch.randn(2048, 32, device=dev) * 0.2 + 1.0).requires_grad_(True)
            y1 = torch.scatter_reduce(a1, 0, i1, v1, reduce="prod", include_self=True)
            g1 = torch.autograd.grad(y1.sum(), (a1, v1))
        with torch.npu.stream(s2):
            a2 = (torch.randn(64, 32, device=dev) * 0.2 + 1.0).requires_grad_(True)
            i2 = torch.randint(0, 64, (1024, 32), device=dev, dtype=torch.int64)
            v2 = (torch.randn(1024, 32, device=dev) * 0.2 + 1.0).requires_grad_(True)
            y2 = torch.scatter_reduce(a2, 0, i2, v2, reduce="prod", include_self=False)
            g2 = torch.autograd.grad(y2.sum(), (a2, v2))
        s1.synchronize()
        s2.synchronize()
        del a1, i1, v1, y1, g1, a2, i2, v2, y2, g2
    torch.npu.synchronize(device_id)
    torch.npu.empty_cache()
    post_alloc = int(torch.npu.memory_allocated(device_id))
    post_native = int(tracer.native_trace_current_bytes()) if tracer else None
    leaked_native = (post_native - base_native) if (tracer and base_native is not None) else None
    return {
        "iterations": 5,
        "streams": 2,
        "base_alloc_bytes": base_alloc,
        "post_alloc_bytes": post_alloc,
        "leaked_alloc_bytes": post_alloc - base_alloc,
        "base_native_bytes": base_native,
        "post_native_bytes": post_native,
        "leaked_native_bytes": leaked_native,
        "pass": (post_alloc - base_alloc == 0),
    }


def _load_gpu_extra(csv_path: Path):
    gpu_extra = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ci = int(row.get("case_index", 0))
            gpu_extra[ci] = int(row.get("allocator_sample_increment_from_prepared_allocated_bytes") or 0)
    return gpu_extra


def _run_mem001_pair(ctx, l2_cap):
    mem_spec = _build_mem001_spec()
    mem_rec = measure_spec(ctx, "MEM-001", mem_spec, 20261201)
    mem_rec["workspace_l2_pass"] = mem_rec.get("max_workspace_bytes", 0) <= l2_cap
    mem_spec_f = dict(mem_spec, include_self=False)
    mem_rec_f = measure_spec(ctx, "MEM-001_include_self_false", mem_spec_f, 20261201)
    mem_rec_f["workspace_l2_pass"] = mem_rec_f.get("max_workspace_bytes", 0) <= l2_cap
    for rec in (mem_rec, mem_rec_f):
        LOGGER.info(
            "  %s: io=%.2f MiB, extra_alloc=%.3f MiB, ws_fwd=%.3f MiB, ws_bwd=%.3f MiB (L2 cap=%.2f MiB -> PASS=%s)",
            rec.get("label"),
            rec.get("io_mib", 0.0),
            rec.get("extra_alloc_mib", 0.0),
            rec.get("forward_workspace_bytes", 0) / (1024 ** 2),
            rec.get("backward_workspace_bytes", 0) / (1024 ** 2),
            l2_cap / (1024 ** 2),
            rec.get("workspace_l2_pass"),
        )
    return [mem_rec, mem_rec_f]


def _run_rep_cases(ctx, by_idx, gpu_extra, l2_cap):
    records = []
    for label, ci in [("P-001", 200), ("P-002", 201), ("P-003", 202)]:
        row = by_idx.get(ci, {})
        rec = measure_spec(ctx, label, row.get("spec"), int(row.get("seed", 0)), gpu_extra.get(ci))
        rec["workspace_l2_pass"] = rec.get("max_workspace_bytes", 0) <= l2_cap
        records.append(rec)
        LOGGER.info(
            "  %s: io=%.2f MiB, extra=%.3f MiB (lim=%.2f MiB), ws_fwd=%d B, ws_bwd=%d B, pass=%s",
            label, rec.get("io_mib", 0.0), rec.get("extra_alloc_mib", 0.0),
            rec.get("extra_limit_bytes", 0) / (1024 ** 2), rec.get("forward_workspace_bytes", 0),
            rec.get("backward_workspace_bytes", 0),
            rec.get("extra_peak_pass") and rec.get("workspace_l2_pass"),
        )
    return records


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ext = importlib.import_module("_cann_ops_sparse_scatter_reduce_prod")
    sys.path.insert(0, str(args.test_dir / "acceptance_common"))
    import harness as harness_mod
    import perf as perf_mod
    import scatter as scatter_mod

    tracer = load_tracer()
    l2_bytes = query_l2_cache_bytes(args.device)
    l2_cap = min(112 * 1024 * 1024, l2_bytes)
    LOGGER.info(
        "Device %d: ACL_DEV_ATTR_L2_CACHE_SIZE=%d B (%.2f MiB), cap=%.2f MiB, tracer=%s",
        args.device, l2_bytes, l2_bytes / (1024 ** 2), l2_cap / (1024 ** 2), tracer is not None,
    )
    frozen = perf_mod.read_cases(args.test_dir / "official_performance.json")
    by_idx = {int(r.get("case_index", -1)): r for r in frozen}
    gpu_extra = _load_gpu_extra(args.test_dir / "performance" / "gpu_performance_Reduce_prod.csv")

    ctx = {
        "harness": harness_mod, "scatter": scatter_mod,
        "device_id": args.device, "tracer": tracer, "ext": ext,
    }
    records = _run_rep_cases(ctx, by_idx, gpu_extra, l2_cap)
    records.extend(_run_mem001_pair(ctx, l2_cap))
    lifecycle = _verify_multistream_lifecycle(args.device, tracer)
    LOGGER.info(
        "  Multi-stream lifecycle: leaked_alloc=%d B, leaked_native=%s B -> PASS=%s",
        lifecycle.get("leaked_alloc_bytes", 0), lifecycle.get("leaked_native_bytes"), lifecycle.get("pass"),
    )

    out = {
        "device": args.device, "device_name": torch.npu.get_device_name(args.device),
        "acl_dev_attr_l2_cache_size_bytes": l2_bytes, "workspace_l2_cap_bytes": l2_cap,
        "records": records, "multi_stream_lifecycle": lifecycle,
        "all_workspace_l2_pass": all(r.get("workspace_l2_pass") for r in records),
        "all_rep_extra_peak_pass": all(r.get("extra_peak_pass") for r in records[:3]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    failed = [name for name in ("all_workspace_l2_pass", "all_rep_extra_peak_pass") if not out.get(name)]
    if not lifecycle.get("pass"):
        failed.append("multi_stream_lifecycle.pass")
    if failed:
        LOGGER.error("MEMORY & L2 VERIFICATION FAILED: %s -> %s", ", ".join(failed), args.output)
        raise SystemExit(1)
    LOGGER.info("MEMORY & L2 VERIFICATION COMPLETE -> %s", args.output)


if __name__ == "__main__":
    main()
