# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression checks for the Host CI loader."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(__file__).resolve().parents[2] / "scripts/ci/run_host_suite.py"
ENTRY = RUNNER.with_name("run_py_ut.sh")


class HostRunnerTest(unittest.TestCase):
    def check_source(self, source, expected):
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory) / "suite.py"
            suite.write_text(source, encoding="utf-8")
            result = subprocess.run([sys.executable, str(RUNNER), str(suite)],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(result.returncode, expected, result.stderr.decode())

    def test_no_cases(self):
        self.check_source("pass\n", 2)

    def test_all_skipped(self):
        self.check_source(
            "import unittest\n@unittest.skip('fixture')\nclass T(unittest.TestCase):\n def test_one(self): pass\n", 2)

    def test_assertion_failure(self):
        self.check_source(
            "import unittest\nclass T(unittest.TestCase):\n def test_one(self): self.fail('fixture')\n", 1)

    def test_without_main(self):
        self.check_source("import unittest\nclass T(unittest.TestCase):\n def test_one(self): pass\n", 0)

    def check_manifest(self, entries, expected, custom=False, automatic=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts/ci"
            scripts.mkdir(parents=True)
            (root / "test/host").mkdir(parents=True)
            for source in (RUNNER, ENTRY):
                shutil.copyfile(source, scripts / source.name)
            entry = scripts / ENTRY.name
            entry.chmod(0o700)
            (root / "test/host_ut_manifest.txt").write_text(entries, encoding="utf-8")
            (root / "pass.sh").write_text("exit 0\n", encoding="utf-8")
            (root / "fail.sh").write_text("exit 7\n", encoding="utf-8")
            (root / "later.sh").write_text("touch unexpected\n", encoding="utf-8")
            if automatic:
                (root / "test/host/test_cmake_failure.sh").write_text("exit 9\n", encoding="utf-8")
            env = os.environ.copy()
            env.pop("HOST_UT_MANIFEST", None)
            if custom:
                env["HOST_UT_MANIFEST"] = "test/host_ut_manifest.txt"
            result = subprocess.run([str(entry)], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(result.returncode, expected, result.stderr.decode())
            self.assertFalse((root / "unexpected").exists())

    def test_shell_failure_stops_next_suite(self):
        self.check_manifest("fail.sh\nlater.sh\n", 7)

    def test_default_discovers_cmake_suites(self):
        self.check_manifest("pass.sh\n", 9, automatic=True)

    def test_custom_manifest_excludes_automatic_suites(self):
        self.check_manifest("pass.sh\n", 0, custom=True, automatic=True)

    def test_default_without_cmake_suites(self):
        self.check_manifest("pass.sh\n", 0)

    def test_empty_manifest(self):
        self.check_manifest("# empty\n", 2)

    def test_missing_manifest_entry(self):
        self.check_manifest("missing.sh\n", 2)


if __name__ == "__main__":
    unittest.main()
