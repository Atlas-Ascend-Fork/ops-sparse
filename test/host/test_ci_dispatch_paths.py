# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host checks for CI task dispatch and relative workspace resolution."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BASH = os.environ.get("BASH_FOR_TEST", "bash")


def run_bash(code, cwd):
    return subprocess.run([BASH, "-c", code], cwd=cwd, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class CiDispatchPaths(unittest.TestCase):
    def test_a5_package_required(self):
        source = (ROOT / ".gitcode/scripts/pre_smoke.sh").read_text(encoding="utf-8")
        install = source[source.index("arm_package=$(basename"):source.index('if [ -f "/usr/local/Ascend')]
        fixture = """
set -euo pipefail
LOG_ERROR() { echo "$*" >&2; }
SPARSE_REQUIRE_A5_SMOKE=1
smoke_run_file_url=https://example.invalid/cann-ops-sparse-A5_ubuntu24_linux-x86_64.run
wget() {
    if [[ "$mode" == missing ]]; then return 8; fi
    if [[ "$mode" == empty ]]; then return 0; fi
    printf 'exit %s\\n' "$mode" > "$3"
    truncate -s 16000 "$3"
}
"""
        with tempfile.TemporaryDirectory() as temp:
            for mode, expected in (("missing", 8), ("empty", 1), ("37", 37), ("0", 0)):
                result = run_bash(f"mode={mode}\n" + fixture + install, temp)
                self.assertEqual(result.returncode, expected, result.stderr)
            result = run_bash("mode=0\n" + fixture
                              + "smoke_run_file_url=https://example.invalid/wrong.run\n"
                              + install, temp)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("expected package cann-ops-sparse-A5_ubuntu24_linux-x86_64.run", result.stderr)
            self.assertIn("got wrong.run", result.stderr)

    def test_compile_task_family(self):
        source = (ROOT / ".gitcode/scripts/compile.sh").read_text(encoding="utf-8")
        dispatch = source[source.index('if  [[ "${task_name}" == *A2*'):]
        dispatch = dispatch[:dispatch.index("BUILD_EXIT_CODE=$?")]
        prefix = 'LOG_DO(){ printf "%s\\n" "$*"; }; LOG_ERROR(){ printf "%s\\n" "$*" >&2; }; '
        for name, soc in (("Compile_Ascend_X86_A2_ubuntu24", "ascend910b"),
                          ("Compile_Ascend_ARM_A5", "ascend950"),
                          ("Compile_Unknown", None)):
            with self.subTest(name=name):
                result = run_bash(prefix + "task_name=" + name + "; " + dispatch, ROOT)
                if soc:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("--soc=" + soc, result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")

    def test_relative_workspace_resolved_once(self):
        source = (ROOT / ".gitcode/scripts/pre_smoke.sh").read_text(encoding="utf-8")
        start = source.index('CDPATH= cd -- "${WORKSPACE}"')
        change_dir = source[start:source.index("export ASCEND_GLOBAL_LOG_LEVEL", start)]
        start = source.index('root_hint="${1:-')
        resolve = source[start:source.index('\nif [[ ! -f "${REPO_ROOT}/build.sh"', start)]
        with tempfile.TemporaryDirectory() as temp:
            checkout = Path(temp) / "checkout"
            checkout.mkdir()
            (checkout / "build.sh").touch()
            result = run_bash('set -eu; WORKSPACE=checkout; ' + change_dir
                              + resolve + '\ntest -f "$REPO_ROOT/build.sh"', temp)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_snnz_variant_discovery(self):
        source = (ROOT / ".gitcode/scripts/pre_smoke.sh").read_text(encoding="utf-8")
        start = source.index('    if [[ ! -f "${test_src}" ]]')
        snippet = source[start:source.index('\n    if [[ ! -d "${src_arch_dir}"', start)]
        with tempfile.TemporaryDirectory() as temp:
            test = Path(temp) / "test/nnz/snnz/arch35/snnz_test.cpp"
            test.parent.mkdir(parents=True)
            test.touch()
            result = run_bash('op=nnz; ARCH_DIR=arch35; test_src=missing; '
                              + snippet + '\ntest "$test_src" = test/nnz/snnz/arch35/snnz_test.cpp', temp)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
