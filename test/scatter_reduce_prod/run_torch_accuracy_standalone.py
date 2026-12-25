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
"""Standalone runner for official ATK Torch suites (fixed 200 & random 800) with Level1 route check.

Does NOT modify test_cases/. Uses exact official case JSON files, official scatter.reference,
official scatter.execute, and official atk/accuracy_compare.compare, while verifying each unique
route with torch_npu.profiler(ProfilerLevel.Level1 + AiCoreNone) so CANN maps KERNEL_AIVEC -> AI_VECTOR_CORE.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import torch

import torch_npu

LOGGER = logging.getLogger("run_torch_accuracy_standalone")


def make_sample(row, spec, seed):
    """Match official ATK 50% uniform [-5,5] / 50% normal (mean, std) factor distribution."""
    import scatter as scatter_mod

    shape = tuple(scatter_mod.sample_shape("scatter_prod", spec))
    dist = row.get("strategy", {}).get("distribution", {})
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dist.get("kind") == "normal":
        mean = float(dist.get("mean", 0.0))
        std = float(dist.get("std", 1.0))
        return torch.empty(shape, dtype=torch.float32).normal_(mean=mean, std=std, generator=gen)
    lo, hi = dist.get("range", [-5.0, 5.0])
    return torch.rand(shape, generator=gen, dtype=torch.float32).mul_(float(hi) - float(lo)).add_(float(lo))


def _scan_trace_events(events):
    kernels = []
    host_copies = []
    valid_cats = ("kernel", "npu_kernel", "ai_core", "ai_vector_core")
    valid_tts = ("ai_core", "ai_vector_core", "ai_cpu", "aicore", "aivectorcore", "aicpu")
    copy_dirs = ("dtoh", "htod", "d2h", "h2d", "devicetohost", "hosttodevice")
    for ev in events:
        cat = str(ev.get("cat", "")).lower()
        meta = ev.get("args", {}) or {}
        name = str(ev.get("name", "")).lower().replace(" ", "")
        tt = str(meta.get("Task Type", "")).lower()
        if "memcpy" in name + cat + tt:
            direction = name + cat.replace(" ", "") + json.dumps(meta).lower().replace(" ", "")
            if any(x in direction for x in copy_dirs):
                host_copies.append(ev.get("name"))
            else:
                LOGGER.info("Excluded copy event from compute kernels: %s", ev.get("name"))
        elif cat in valid_cats or tt in valid_tts:
            kernels.append(ev.get("name"))
    return kernels, host_copies


def verify_route_level1(device_id, label, operation, verified_routes, trace_dir: Path):
    """Capture Level1 profiler trace once per unique route to confirm AI_VECTOR_CORE execution."""
    if label in verified_routes:
        return operation()
    api = torch_npu.profiler
    exp_cfg_cls = getattr(api, "_ExperimentalConfig")
    exp_cfg = exp_cfg_cls(
        profiler_level=api.ProfilerLevel.Level1,
        aic_metrics=api.AiCMetrics.AiCoreNone,
    )
    key = hashlib.sha256(label.encode()).hexdigest()[:12]
    trace_file = trace_dir / f"{key}.json"
    torch_npu.npu.synchronize(device_id)
    with api.profile(
        activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
        experimental_config=exp_cfg,
    ) as prof:
        res = operation()
        torch_npu.npu.synchronize(device_id)
    prof.export_chrome_trace(str(trace_file))
    raw = json.loads(trace_file.read_text(encoding="utf-8"))
    events = raw if isinstance(raw, list) else raw.get("traceEvents", [])
    kernels, host_copies = _scan_trace_events(events)
    if not kernels or host_copies:
        raise RuntimeError(f"Route {label} failed L1 verification: kernels={kernels}, host_copies={host_copies}")
    verified_routes[label] = {
        "device_kernels": len(kernels),
        "kernel_names": sorted(set(kernels)),
        "host_copies": host_copies,
    }
    trace_file.unlink(missing_ok=True)
    return res


def _compare_outputs(cmp_mod, npu_out, ref_out, is_special):
    if len(npu_out) != len(ref_out):
        return False, f"output tuple length mismatch {len(npu_out)} vs {len(ref_out)}"
    slot_msgs = []
    for slot, (actual, expected) in enumerate(zip(npu_out, ref_out)):
        slot_ok, slot_msg = cmp_mod.compare(actual, expected, special=is_special)
        slot_msgs.append(f"slot{slot}:{slot_msg}")
        if not slot_ok:
            return False, f"slot {slot}: {slot_msg}"
    return True, "; ".join(slot_msgs)


def _build_case_record(idx, strat, spec, seed, sha, ok, detail):
    return {
        "index": idx, "case_index": strat.get("case_index", idx),
        "case_id": strat.get("case_id", f"case_{idx}"), "category": strat.get("category", "ordinary"),
        "seed": seed, "input_sha256": sha, "dtype": spec.get("dtype"), "entry": spec.get("entry"),
        "dim": spec.get("dim"), "include_self": spec.get("include_self"), "layout": spec.get("layout"),
        "pattern": spec.get("pattern", ""), "backward": bool(spec.get("backward", False)),
        "self_shape": spec.get("self_shape"), "index_shape": spec.get("index_shape"),
        "distribution": strat.get("distribution", {}), "passed": ok, "detail": detail,
    }


def _run_single_case(idx, row, mods, device_id, verified_routes, trace_dir):
    harness_mod, scatter_mod, cmp_mod = mods
    strat = row.get("strategy", {})
    spec = strat.get("spec", {})
    seed = int(row.get("default_seed", 0))
    cat = strat.get("category", "ordinary")
    sample = make_sample(row, spec, seed)
    sha = harness_mod.tensor_sha256(sample)
    ref_out = scatter_mod.reference("scatter_prod", spec, sample, "torch")
    has_work = (
        cat != "invalid"
        and all(d > 0 for d in spec.get("index_shape", ()))
        and all(d > 0 for d in spec.get("self_shape", ()))
    )
    rkey = str((
        spec.get("entry"), spec.get("dtype"), spec.get("include_self"),
        spec.get("layout"), bool(spec.get("backward")),
    ))
    with torch.enable_grad():
        if has_work and rkey not in verified_routes:
            npu_out = verify_route_level1(
                device_id, rkey,
                lambda: scatter_mod.execute("scatter_prod", spec, sample, "npu", device_id, "torch"),
                verified_routes, trace_dir,
            )
        else:
            npu_out = scatter_mod.execute("scatter_prod", spec, sample, "npu", device_id, "torch")
    ok, detail = _compare_outputs(cmp_mod, npu_out, ref_out, cat == "special")
    return cat, _build_case_record(idx, strat, spec, seed, sha, ok, detail)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--case-file", type=Path, default=None)
    parser.add_argument("--verified-routes-from", type=Path, default=None)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _execute_suite(rows, mods, device_id, verified_routes):
    counts = {k: {"passed": 0, "failed": 0} for k in ("ordinary", "special", "invalid")}
    failures = []
    case_records = []
    with tempfile.TemporaryDirectory(prefix="torch_l1_routes_") as tmp:
        trace_dir = Path(tmp)
        for idx, row in enumerate(rows):
            cat, rec = _run_single_case(idx, row, mods, device_id, verified_routes, trace_dir)
            case_records.append(rec)
            bucket = counts.get(cat, counts["ordinary"])
            if rec.get("passed"):
                bucket["passed"] += 1
            else:
                bucket["failed"] += 1
                failures.append(rec)
                LOGGER.info("[FAIL] %d %s (%s): %s", idx, rec.get("case_id"), cat, rec.get("detail"))
            if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
                LOGGER.info(
                    "[%d/%d] counts=%s verified_routes=%d",
                    idx + 1, len(rows), counts, len(verified_routes),
                )
    return counts, case_records, failures


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()

    sys.path.insert(0, str(args.test_dir / "acceptance_common"))
    sys.path.insert(0, str(args.test_dir / "acceptance_common" / "atk"))
    import accuracy_compare as cmp_mod
    import harness as harness_mod
    import scatter as scatter_mod

    default_name = "torch_accuracy_fixed_200.json" if args.suite == "fixed" else "torch_accuracy_random_800.json"
    case_file = args.case_file or (args.test_dir / default_name)
    rows = json.loads(case_file.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{case_file}: expected a non-empty list of accuracy cases")
    os.environ.pop("DECEMBER_NPU_TRACE_DIR", None)

    verified_routes = {}
    if args.verified_routes_from and args.verified_routes_from.exists():
        prev = json.loads(args.verified_routes_from.read_text(encoding="utf-8"))
        verified_routes.update(prev.get("verified_routes", {}))

    mods = (harness_mod, scatter_mod, cmp_mod)
    counts, case_records, failures = _execute_suite(rows, mods, args.device, verified_routes)
    summary = {
        "suite": args.suite,
        "case_file": str(case_file),
        "total": len(rows),
        "counts": counts,
        "failed_total": len(failures),
        "verified_routes_count": len(verified_routes),
        "verified_routes": verified_routes,
        "cases": case_records,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k not in ("verified_routes", "failures", "cases")}
    LOGGER.info("FINAL SUMMARY: %s", json.dumps(compact))
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
