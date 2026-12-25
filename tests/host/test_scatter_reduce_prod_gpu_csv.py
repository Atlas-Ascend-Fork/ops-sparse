# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Host regressions for GPU reference CSV loading."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


SCRIPT_DIR = Path(__file__).resolve().parents[2] / "test" / "scatter_reduce_prod"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # The CSV loaders do not call Torch. Stub only the imports required by the scripts.
    with patch.dict(
        sys.modules,
        {"torch": ModuleType("torch"), "torch_npu": ModuleType("torch_npu")},
    ):
        spec.loader.exec_module(module)
    return module


class RouteTraceTest(unittest.TestCase):
    def test_copy_events_are_not_compute_kernels(self):
        scan = vars(load_script("run_torch_accuracy_standalone"))["_scan_trace_events"]
        copy = {"cat": "kernel", "name": "Memcpy D2D"}
        with self.assertLogs("run_torch_accuracy_standalone", level="INFO") as logs:
            self.assertEqual(scan([copy]), ([], []))
        self.assertIn("Memcpy D2D", logs.output[0])
        kernel = {"cat": "ai_vector_core", "name": "scatter"}
        host = {"cat": "Memcpy DtoH", "name": "copy"}
        self.assertEqual(scan([copy, kernel, host]), (["scatter"], ["copy"]))


class GpuCsvBomTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = load_script("bench_203_cases")
        cls.memory = load_script("verify_memory_l2")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.csv_path = Path(directory.name) / "gpu_performance_Reduce_prod.csv"

    def write_gpu_csv(self, encoding):
        self.csv_path.write_text(
            "case_index,phase,case_id,kernel_median_us,event_median_us,io_bytes,"
            "allocator_sample_increment_from_prepared_allocated_bytes\n"
            "200,forward,P-001,1.25,2.5,1024,2048\n"
            "201,forward,P-002,3.5,4.75,4096,8192\n",
            encoding=encoding,
        )

    def check_gpu_baseline(self, encoding):
        self.write_gpu_csv(encoding)
        self.assertEqual(
            self.bench.load_gpu_baseline(self.csv_path),
            {
                (200, "forward"): {
                    "case_id": "P-001",
                    "gpu_kernel_us": 1.25,
                    "gpu_event_us": 2.5,
                    "io_bytes": 1024,
                },
                (201, "forward"): {
                    "case_id": "P-002",
                    "gpu_kernel_us": 3.5,
                    "gpu_event_us": 4.75,
                    "io_bytes": 4096,
                },
            },
        )

    def check_gpu_extra(self, encoding):
        self.write_gpu_csv(encoding)
        load_gpu_extra = vars(self.memory)["_load_gpu_extra"]
        self.assertEqual(load_gpu_extra(self.csv_path), {200: 2048, 201: 8192})

    def test_gpu_baseline_with_bom(self):
        self.check_gpu_baseline("utf-8-sig")

    def test_gpu_baseline_without_bom(self):
        self.check_gpu_baseline("utf-8")

    def test_gpu_extra_with_bom(self):
        self.check_gpu_extra("utf-8-sig")

    def test_gpu_extra_without_bom(self):
        self.check_gpu_extra("utf-8")


if __name__ == "__main__":
    unittest.main()
