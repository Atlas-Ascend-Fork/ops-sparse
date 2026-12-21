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
"""Batched Ascend 950PR kernel & event benchmark for all 203 frozen cases (341 phases).

Uses official acceptance_common/{harness.py,perf.py,scatter.py} data construction & phases
without modifying test_cases/. Profiles batches with ProfilerLevel.Level1 + AiCoreNone so CANN
maps Ascend 950PR KERNEL_AIVEC -> AI_VECTOR_CORE cleanly while running ~10x faster than per-case
profiler export.
"""

import argparse
import bisect
import csv
import json
import logging
import math
import statistics
import sys
import tempfile
from pathlib import Path

import torch

import torch_npu

LOGGER = logging.getLogger("bench_203_cases")

VALID_TASK_TYPES = {
    "AI_CORE", "AI_CPU", "AI_VECTOR", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV",
    "MIX_AIC_AIV", "AICORE", "AIVECTORCORE", "AICPU",
    "KERNEL_AIVEC", "KERNEL_AICORE", "KERNEL_MIX_AIV", "KERNEL_MIX_AIC", "KERNEL_AICPU",
}


def load_gpu_baseline(csv_path: Path):
    """Load official GPU performance CSV keyed by (case_index, phase)."""
    baseline = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ci = int(row.get("case_index", 0))
            phase = row.get("phase", "")
            baseline[(ci, phase)] = {
                "case_id": row.get("case_id", ""),
                "gpu_kernel_us": float(row.get("kernel_median_us", 0.0)),
                "gpu_event_us": float(row.get("event_median_us", 0.0)),
                "io_bytes": int(row.get("io_bytes", 0)),
            }
    return baseline


def _prepare_batch_ops(harness_mod, perf_mod, scatter_mod, batch_rows, device_id, warmup):
    ops = []
    for row in batch_rows:
        ci, seed, spec = perf_mod.row_values(row)
        sample = harness_mod.performance_sample(scatter_mod.sample_shape("scatter_prod", spec), seed)
        sha = harness_mod.tensor_sha256(sample)
        op = scatter_mod.prepare("scatter_prod", spec, sample, "npu", device_id)
        for phase, fn in op.phases.items():
            for _ in range(warmup):
                op.reset(phase)
                fn()
        ops.append((ci, row.get("case_id", ""), seed, sha, spec, op))
    torch.npu.synchronize(device_id)
    return ops


def _measure_event_samples(ops, stream, repeat):
    event_samples = {}
    for ci, _, _, _, _, op in ops:
        for phase, fn in op.phases.items():
            evs = []
            for _ in range(repeat):
                op.reset(phase)
                stream.synchronize()
                e0 = torch.npu.Event(enable_timing=True)
                e1 = torch.npu.Event(enable_timing=True)
                e0.record(stream)
                fn()
                e1.record(stream)
                e1.synchronize()
                evs.append(float(e0.elapsed_time(e1)) * 1000.0)
            event_samples[(ci, phase)] = evs
    return event_samples


def _profile_single_op(op_tuple, stream, repeat, meta):
    ci, cid, seed, sha, spec, op = op_tuple
    for phase, fn in op.phases.items():
        for it in range(repeat):
            op.reset(phase)
            stream.synchronize()
            lbl = f"sp_c{ci}_{phase}_{it}"
            meta.append((lbl, ci, cid, seed, sha, phase, spec))
            with torch.profiler.record_function(lbl):
                fn()
                stream.synchronize()


def _profile_batch_ops(ops, stream, repeat, trace_path: Path):
    api = torch_npu.profiler
    exp_cfg_cls = getattr(api, "_ExperimentalConfig")
    exp_cfg = exp_cfg_cls(
        profiler_level=api.ProfilerLevel.Level1,
        aic_metrics=api.AiCMetrics.AiCoreNone,
    )
    meta = []
    stream.synchronize()
    with api.profile(
        activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
        experimental_config=exp_cfg,
    ) as prof:
        for op_tuple in ops:
            _profile_single_op(op_tuple, stream, repeat, meta)
    prof.export_chrome_trace(str(trace_path))
    return meta


def _classify_flow_event(ev, wins, s_by_id, f_events):
    ph = ev.get("ph")
    cat = str(ev.get("cat", "")).lower()
    if ph == "s" and cat == "hosttodevice":
        cid_val = ev.get("id")
        if cid_val is not None:
            s_by_id[str(cid_val)] = float(ev.get("ts", 0.0))
        return
    if ph == "f" and cat == "hosttodevice":
        f_events.append(ev)
        return
    if ph == "X":
        nm = str(ev.get("name", ""))
        if nm.startswith("sp_c") and ev.get("cat") in {"user_annotation", "cpu_op"}:
            st = float(ev.get("ts", 0.0))
            wins.append((st, st + float(ev.get("dur", 0.0)), nm))


def _index_flow_and_windows(events):
    wins = []
    s_by_id = {}
    f_events = []
    for ev in events:
        _classify_flow_event(ev, wins, s_by_id, f_events)
    f_to_s_pid = {}
    f_to_s_tid = {}
    for ev in f_events:
        cid_val = ev.get("id")
        if cid_val is not None and str(cid_val) in s_by_id:
            host_ts = s_by_id.get(str(cid_val), 0.0)
            rts = round(float(ev.get("ts", 0.0)), 3)
            f_to_s_pid[(ev.get("pid"), ev.get("tid"), rts)] = host_ts
            f_to_s_tid[(ev.get("tid"), rts)] = host_ts
    wins.sort()
    return wins, s_by_id, f_to_s_pid, f_to_s_tid


def _resolve_match_ts(ev, args_d, s_by_id, f_to_s_pid, f_to_s_tid):
    rts = round(float(ev.get("ts", 0.0)), 3)
    key_pid = (ev.get("pid"), ev.get("tid"), rts)
    if key_pid in f_to_s_pid:
        return f_to_s_pid.get(key_pid, 0.0)
    key_tid = (ev.get("tid"), rts)
    if key_tid in f_to_s_tid:
        return f_to_s_tid.get(key_tid, 0.0)
    cid_val = args_d.get("connection_id")
    if cid_val is not None and str(cid_val) in s_by_id:
        return s_by_id.get(str(cid_val), 0.0)
    return float(ev.get("ts", 0.0))


def _collect_kernel_durations(events, wins, s_by_id, f_to_s_pid, f_to_s_tid):
    starts = [w[0] for w in wins]
    per_lbl = {w[2]: [] for w in wins}
    per_lbl_names = {w[2]: [] for w in wins}
    skip_cats = {"cpu_op", "user_annotation", "runtime", "cuda_runtime", "cuda_driver"}
    keep_cats = {"kernel", "npu_kernel", "ai_core", "ai_vector_core", "ai_cpu"}

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if cat in skip_cats:
            continue
        args_d = ev.get("args") or {}
        tt = str(args_d.get("Task Type", "")).upper().replace(" ", "_")
        if cat not in keep_cats and tt not in VALID_TASK_TYPES:
            continue
        dur = float(ev.get("dur", 0.0))
        if dur <= 0:
            continue
        match_ts = _resolve_match_ts(ev, args_d, s_by_id, f_to_s_pid, f_to_s_tid)
        idx = bisect.bisect_right(starts, match_ts) - 1
        if idx >= 0 and match_ts <= wins[idx][1] + 5.0:
            per_lbl[wins[idx][2]].append(dur)
            per_lbl_names[wins[idx][2]].append(ev.get("name", ""))
    return per_lbl, per_lbl_names


def _aggregate_batch_results(meta, per_lbl, per_lbl_names, event_samples):
    grouped = {}
    for lbl, ci, cid, seed, sha, phase, spec in meta:
        g = grouped.setdefault(
            (ci, phase), {"cid": cid, "seed": seed, "sha": sha, "spec": spec, "k_totals": [], "k_names": []}
        )
        durs = per_lbl.get(lbl, [])
        if durs:
            g["k_totals"].append(sum(durs))
            g["k_names"].append(per_lbl_names.get(lbl, []))

    results = []
    for (ci, phase), g in sorted(grouped.items()):
        k_totals = g.get("k_totals", [])
        k_names = g.get("k_names", [])
        evs = event_samples.get((ci, phase), [])
        mid_names = k_names[len(k_names) // 2] if k_names else []
        results.append({
            "case_index": ci,
            "case_id": g.get("cid", ""),
            "seed": g.get("seed", 0),
            "input_sha256": g.get("sha", ""),
            "phase": phase,
            "spec": g.get("spec", {}),
            "npu_kernel_us": statistics.median(k_totals) if k_totals else math.nan,
            "npu_event_us": statistics.median(evs) if evs else math.nan,
            "kernel_samples_us": [round(x, 4) for x in k_totals],
            "event_samples_us": [round(x, 4) for x in evs],
            "kernel_count": len(mid_names),
            "kernels": sorted(set(mid_names)),
            "valid_samples": len(k_totals),
        })
    return results


def run_batch(mods, batch_rows, cfg, trace_path: Path):
    """Profile one batch of frozen cases with Level1 profiler and optional Event timing."""
    harness_mod, perf_mod, scatter_mod = mods
    device_id, warmup, repeat, skip_event = cfg
    torch.npu.set_device(device_id)
    torch.npu.synchronize(device_id)
    ops = _prepare_batch_ops(harness_mod, perf_mod, scatter_mod, batch_rows, device_id, warmup)

    stream = torch.npu.Stream(device=device_id)
    with torch.npu.stream(stream):
        event_samples = {} if skip_event else _measure_event_samples(ops, stream, repeat)
        meta = _profile_batch_ops(ops, stream, repeat, trace_path)
    for _, _, _, _, _, op in ops:
        op.close()
    torch.npu.empty_cache()

    raw = json.loads(trace_path.read_text(encoding="utf-8"))
    events = raw.get("traceEvents") if isinstance(raw, dict) else raw
    wins, s_by_id, f_to_s_pid, f_to_s_tid = _index_flow_and_windows(events)
    per_lbl, per_lbl_names = _collect_kernel_durations(events, wins, s_by_id, f_to_s_pid, f_to_s_tid)
    return _aggregate_batch_results(meta, per_lbl, per_lbl_names, event_samples)


def _format_case_item(rec, gpu_base):
    ci = rec.get("case_index", 0)
    phase = rec.get("phase", "")
    spec = rec.get("spec", {})
    g = gpu_base.get((ci, phase), {})
    npu_k = rec.get("npu_kernel_us", math.nan)
    gpu_k = g.get("gpu_kernel_us", 0.0)
    npu_e = rec.get("npu_event_us", math.nan)
    gpu_e = g.get("gpu_event_us", 0.0)
    ratio = gpu_k / npu_k if (math.isfinite(npu_k) and npu_k > 0) else 0.0
    event_ratio = gpu_e / npu_e if (math.isfinite(npu_e) and npu_e > 0) else math.nan
    passed = ratio >= 0.3
    return {
        "case_index": ci,
        "case_id": rec.get("case_id", ""),
        "seed": rec.get("seed", 0),
        "input_sha256": rec.get("input_sha256", ""),
        "io_bytes": g.get("io_bytes", 0),
        "phase": phase,
        "dtype": spec.get("dtype", ""),
        "entry": spec.get("entry", ""),
        "dim": spec.get("dim", 0),
        "include_self": spec.get("include_self", True),
        "layout": spec.get("layout", ""),
        "pattern": spec.get("pattern", ""),
        "self_shape": spec.get("self_shape", []),
        "index_shape": spec.get("index_shape", []),
        "gpu_kernel_us": gpu_k,
        "npu_kernel_us": npu_k,
        "kernel_ratio": ratio,
        "gpu_event_us": gpu_e,
        "npu_event_us": npu_e,
        "event_ratio": event_ratio,
        "kernel_samples_us": rec.get("kernel_samples_us", []),
        "event_samples_us": rec.get("event_samples_us", []),
        "kernel_count": rec.get("kernel_count", 0),
        "kernels": rec.get("kernels", []),
        "valid_samples": rec.get("valid_samples", 0),
        "pass": passed,
    }


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--skip-event", action="store_true")
    parser.add_argument("--case-index", type=int, action="append")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=203)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeat < 1 or args.warmup < 0:
        parser.error("batch-size and repeat must be positive, warmup must be non-negative")
    return args


def _log_summary_and_failures(summary, fails):
    LOGGER.info(
        "SUMMARY: %d/%d PASS, min_ratio=%.3fx, median_ratio=%.3fx",
        summary.get("passed_phases", 0),
        summary.get("total_phases", 0),
        summary.get("min_ratio", 0.0),
        summary.get("median_ratio", 0.0),
    )
    if not fails:
        return
    LOGGER.info("FAILING PHASES (sorted worst first):")
    for row in sorted(fails, key=lambda x: x.get("kernel_ratio", 0.0))[:25]:
        LOGGER.info(
            "  c%03d %-8s %-8s dim=%s %-9s %s<-%s gpu=%.2f npu=%.2f ratio=%.3fx kernels=%s",
            row.get("case_index", 0), row.get("phase", ""), row.get("dtype", ""),
            row.get("dim", 0), row.get("pattern", ""), row.get("self_shape"),
            row.get("index_shape"), row.get("gpu_kernel_us", 0.0),
            row.get("npu_kernel_us", 0.0), row.get("kernel_ratio", 0.0), row.get("kernels"),
        )


def _record_batch_results(recs, gpu_base, out_rows, fails):
    for rec in recs:
        item = _format_case_item(rec, gpu_base)
        out_rows.append(item)
        if not item.get("pass"):
            fails.append(item)
        mark = "PASS" if item.get("pass") else "FAIL"
        LOGGER.info(
            "c%03d %-8s %-8s dim=%s %-10s gpu=%10.2f npu=%10.2f ratio=%7.3fx [%s] k=%d",
            item.get("case_index", 0), item.get("phase", ""), item.get("dtype", ""),
            item.get("dim", 0), item.get("entry", ""), item.get("gpu_kernel_us", 0.0),
            item.get("npu_kernel_us", 0.0), item.get("kernel_ratio", 0.0), mark, item.get("kernel_count", 0),
        )


def _run_all_batches(mods, frozen, cfg, batch_size, gpu_base):
    out_rows = []
    fails = []
    with tempfile.TemporaryDirectory(prefix="bench_l1_") as tmp:
        tmp_dir = Path(tmp)
        for b_start in range(0, len(frozen), batch_size):
            batch = frozen[b_start:b_start + batch_size]
            tpath = tmp_dir / f"batch_{b_start:03d}.json"
            recs = run_batch(mods, batch, cfg, tpath)
            tpath.unlink(missing_ok=True)
            _record_batch_results(recs, gpu_base, out_rows, fails)
    return out_rows, fails


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    sys.path.insert(0, str(args.test_dir / "acceptance_common"))
    import harness as harness_mod
    import perf as perf_mod
    import scatter as scatter_mod

    frozen = perf_mod.read_cases(args.test_dir / "official_performance.json", args.case_index)
    if not args.case_index:
        frozen = [r for r in frozen if args.start <= int(r.get("case_index", -1)) < args.end]
    if not frozen:
        raise SystemExit("No benchmark cases selected")
    gpu_base = load_gpu_baseline(args.test_dir / "performance" / "gpu_performance_Reduce_prod.csv")

    mods = (harness_mod, perf_mod, scatter_mod)
    cfg = (args.device, args.warmup, args.repeat, args.skip_event)
    out_rows, fails = _run_all_batches(mods, frozen, cfg, args.batch_size, gpu_base)

    if not out_rows:
        raise SystemExit("No benchmark phases measured")
    ratios = [r.get("kernel_ratio", 0.0) for r in out_rows]
    summary = {
        "total_phases": len(out_rows),
        "passed_phases": len(out_rows) - len(fails),
        "failed_phases": len(fails),
        "min_ratio": min(ratios, default=0.0),
        "median_ratio": statistics.median(ratios) if ratios else 0.0,
        "rows": out_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log_summary_and_failures(summary, fails)
    raise SystemExit(0 if not fails else 1)


if __name__ == "__main__":
    main()
