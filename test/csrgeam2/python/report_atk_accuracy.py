# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare ATK CPU and NPU exports for the Ccsrgeam2 precision report."""
import argparse
import hashlib
import json
import pickle
import re
import zipfile
from importlib.metadata import version
from pathlib import Path

import torch
from openpyxl import Workbook
from openpyxl.styles import Font

from common.accuracy import compare


def load_export(directory, backend, profile, index):
    path = directory / backend / f"{profile}_{index:06d}.pt"
    try:
        result = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError, zipfile.BadZipFile, RuntimeError) as exc:
        raise ValueError(f"{backend}/{path.name}: cannot read export ({type(exc).__name__})") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{backend}/{path.name}: expected an export dictionary")
    if result.get("profile") != profile or result.get("case_index") != index:
        raise ValueError(f"{backend}/{path.name}: unexpected export metadata")
    outputs = result.get("output")
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 4 or not all(torch.is_tensor(x) for x in outputs):
        raise ValueError(f"{backend}/{path.name}: expected four output tensors")
    digest = result.get("input_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{backend}/{path.name}: invalid input SHA256")
    return result


def component_stats(actual, reference):
    actual, reference = actual.double(), reference.double()
    finite = torch.isfinite(actual) & torch.isfinite(reference)
    total = int(finite.sum())
    errors = (actual[finite] - reference[finite]).abs()
    matched = int((errors <= 2**-13 * (1 + reference[finite].abs())).sum())
    return [total, matched, errors.max().item() if total else None]


def check_case(case, exports):
    config = case["strategy"]
    index = config["case_index"]
    profile = config["profile"]
    golden = load_export(exports, "cpu", profile, index)
    dut = load_export(exports, "npu", profile, index)
    if golden["input_sha256"] != dut["input_sha256"]:
        raise ValueError("CPU/NPU input SHA256 mismatch")
    flags, failures = [], []
    for label, actual, reference in zip(("nnzC", "rowC", "colC", "valC"), dut["output"], golden["output"]):
        ok, reason = compare(actual, reference, config["category"] == "special")
        flags.append(bool(ok))
        if not ok:
            failures.append(f"{label}: {reason}")
    actual, reference = dut["output"][-1], golden["output"][-1]
    stats = [None] * 6
    if actual.shape == reference.shape and actual.is_complex() and reference.is_complex():
        stats = component_stats(actual.real, reference.real) + component_stats(actual.imag, reference.imag)
    return [golden["input_sha256"], *flags, *stats, " | ".join(failures)]


def report_suite(book, cases_path, exports, profile, expected_count):
    raw = cases_path.read_bytes()
    cases = json.loads(raw)
    indexed = {case["strategy"]["case_index"]: case for case in cases}
    if len(cases) != expected_count or set(indexed) != set(range(expected_count)):
        raise ValueError(f"{profile}: incomplete or duplicate case indices")
    sheet = book.create_sheet(profile)
    sheet.append(["case_index", "category", "default_seed", "m", "n", "pointer_mode", "result", "input_sha256",
                  "nnzC_ok", "rowC_ok", "colC_ok", "valC_ok", "real_finite_pairs", "real_matched_finite",
                  "real_max_abs_error", "imag_finite_pairs", "imag_matched_finite", "imag_max_abs_error", "error"])
    groups = {}
    for index in range(expected_count):
        case = indexed[index]
        s = case["strategy"]
        if s["profile"] != profile:
            raise ValueError(f"{profile}: unexpected profile in case {index}")
        factor = s["factor"]
        try:
            fields = check_case(case, exports)
            ok = all(fields[1:5])
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            fields, ok = [None] * 11 + [str(exc)], False
        sheet.append([index, s["category"], case["default_seed"], factor["m"], factor["n"],
                      factor["pointer_mode"], "PASS" if ok else "FAIL", *fields])
        group = groups.setdefault(s["category"], [0, 0])
        group[0] += 1
        group[1] += ok
    return hashlib.sha256(raw).hexdigest(), groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixed-cases", "fixed-exports", "random-cases", "random-exports", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--random-seed", type=int, required=True)
    parser.add_argument("--device-model", required=True)
    parser.add_argument("--npu-run", default="ATK task with NPU and CPU nodes")
    args = parser.parse_args()
    book = Workbook()
    summary = book.active
    summary.title = "Summary"
    summary.append(["Ccsrgeam2", "ATK CPU complex128 / Ascend NPU complex64"])
    summary.append(["Device", args.device_model])
    summary.append(["ATK", version("ATK")])
    summary.append(["NPU execution", args.npu_run])
    summary.append(["PyTorch", version("torch")])
    summary.append(["TorchNPU", version("torch-npu")])
    summary.append(["Random suite seed", args.random_seed])
    summary.append(["Other comparisons", "GPU accuracy, performance and memory are outside this report"])
    summary.append([])
    summary.append(["Suite", "Category", "Cases", "Passed", "Failed", "Case file SHA256"])
    success = True
    for profile, count, cases, exports in (("published", 200, args.fixed_cases, args.fixed_exports),
                                            ("acceptance", 800, args.random_cases, args.random_exports)):
        digest, groups = report_suite(book, cases, exports, profile, count)
        for category, (total, passed) in groups.items():
            summary.append([profile, category, total, passed, total - passed, digest])
            success = success and passed == total
    for sheet in book:
        sheet.freeze_panes = "B2"
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        if sheet != summary:
            sheet.auto_filter.ref = sheet.dimensions
    summary.column_dimensions["B"].width = 62
    summary.column_dimensions["F"].width = 70
    book.save(args.output)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
