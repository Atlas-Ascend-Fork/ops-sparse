# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from collect_ccsrgeam2_atk import load_collector, main


class TestCollectorCallback(unittest.TestCase):
    @staticmethod
    def _materials():
        env_path = os.getenv("CCSRGEAM2_TEST_CASES")
        if env_path:
            return Path(env_path)
        return Path(__file__).resolve().parents[3] / "task_materials" / "aclsparseCcsrgeam2" / "test_cases"

    def test_official_commands_for_each_supported_run(self):
        materials = self._materials()
        if not materials.is_dir():
            self.skipTest("task_materials test_cases directory is required")
        for suite in ("performance", "memory"):
            for backend, node in (("npu", "npu"), ("gpu", "cuda")):
                case = materials / "official_performance.json"
                plugin = materials / "atk"
                actual = load_collector(materials).build_commands(case, suite, backend)
                self.assertEqual(actual, [
                    [sys.executable, str(plugin / "audit_atk_cases.py"), suite, str(case)],
                    [sys.executable, "-m", "atk", "task", "-c", str(case), "-n", str(plugin / f"nodes_{node}.yaml"),
                     "-p", str(plugin), "-tk", "accuracy", "-sp", "--disable_id_seed", "--enable_custom_data"],
                ])

    def test_independent_rerun_options_reach_the_original_collector(self):
        materials = self._materials()
        if not materials.is_dir():
            self.skipTest("task_materials test_cases directory is required")
        official = Mock()
        with patch("collect_ccsrgeam2_atk.load_collector", return_value=official), patch("logging.info"):
            main(["--test-cases", str(materials), "--suite", "performance", "--backend", "npu",
                  "--case-file", "frozen.json", "--output-dir", "final", "--kernel-csv", "normalized.csv",
                  "--raw-profile", "PROF", "--trace-metadata", "trace.json", "--repeat", "60"])
        official.collect.assert_called_once_with(suite="performance", backend="npu", case_file="frozen.json",
            output_dir="final", kernel_csv="normalized.csv", raw_profile="PROF", trace_metadata="trace.json",
            trace_run=False, repeat=60, warmup=10)
