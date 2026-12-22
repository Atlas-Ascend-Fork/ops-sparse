# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-only regression for run_perf.sh library configuration selection."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class PerfLibraryPaths(unittest.TestCase):
    def run_layout(self, binary_dir, libraries, expected, cache="", external="", runpath=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts/ci"
            scripts.mkdir(parents=True)
            runner = scripts / "run_perf.sh"
            runner.write_text(Path(__file__).with_name("run_perf.sh").read_text())
            runner.chmod(0o700)
            build = root / "build"
            binary = build / "test" / binary_dir / "demo_test"
            binary.parent.mkdir(parents=True)
            binary.write_text('#!/bin/bash\nprintf "LIBS=%s\\n" "$LD_LIBRARY_PATH"\n'
                              'echo "[PERF] case=demo min_us=1"\n')
            binary.chmod(0o700)
            for library_dir in libraries:
                path = build / library_dir / "libops_sparse.so"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            if runpath:
                library_source = root / "library.cpp"
                library_source.write_text('extern "C" int answer() { return 42; }\n')
                subprocess.run(["/usr/bin/c++", "-shared", "-fPIC", str(library_source),
                                "-o", str(build / "lib/libops_sparse.so")], check=True)
                program_source = root / "program.cpp"
                program_source.write_text(
                    '#include <cstdio>\n#include <cstdlib>\nextern "C" int answer();\n'
                    'int main() { if (answer() != 42) return 1; '
                    'std::printf("LIBS=%s\\n[PERF] case=demo min_us=1\\n", '
                    'std::getenv("LD_LIBRARY_PATH")); }\n')
                subprocess.run(["/usr/bin/c++", str(program_source), "-L" + str(build / "lib"),
                                "-lops_sparse", "-Wl,-rpath,$ORIGIN/../../../lib",
                                "-o", str(binary)], check=True)
                binary.chmod(0o700)
            (build / "CMakeCache.txt").write_text(cache)
            env = dict(os.environ, LD_LIBRARY_PATH=external, PERF_REPEAT="1")
            result = subprocess.run([str(runner), "demo"],
                                    env=env, capture_output=True, text=True)
            if expected is None:
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertNotIn("LIBS=", result.stdout)
            else:
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                paths = [str(build / entry) for entry in expected]
                if external:
                    paths.append(external)
                self.assertIn("LIBS=" + ":".join(paths) + "\n", result.stdout)

    def test_single_configuration(self):
        self.run_layout("demo", [""], [""])

    def test_nested_configuration(self):
        self.run_layout("demo/Release", ["Release", "Debug"], ["Release", ""])

    def test_flat_configuration(self):
        self.run_layout("demo", ["Release"], ["Release", ""])

    def test_ambiguous_flat_configuration(self):
        self.run_layout("demo", ["Release", "Debug"], None)

    def test_flat_cached_configuration(self):
        self.run_layout("demo", ["Release", "Debug"], ["Release", ""],
                        "CMAKE_BUILD_TYPE:STRING=Release\n")

    def test_missing_selected_configuration_uses_loader_paths(self):
        self.run_layout("demo/Release", ["Debug", "lib"], [""], runpath=True)

    def test_external_libraries_with_nested_configuration(self):
        self.run_layout("demo/Release", [], [""], external="/external/lib")

    def test_runpath_with_nested_configuration(self):
        self.run_layout("demo/Release", [], [""])

    def test_multiconfiguration_ignores_stale_build_type(self):
        self.run_layout("demo", ["Release"], ["Release", ""],
                        "CMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\nCMAKE_BUILD_TYPE:STRING=Debug\n")

    def test_multiconfiguration_stale_build_type_does_not_hide_ambiguity(self):
        self.run_layout("demo", ["Release", "Debug"], None,
                        "CMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\nCMAKE_BUILD_TYPE:STRING=Debug\n")

    def test_nested_configuration_with_root_library(self):
        self.run_layout("demo/Release", [""], [""])

    def test_custom_configuration(self):
        self.run_layout("demo/Profile", ["Profile", "Debug"], ["Profile", ""],
                        "CMAKE_CONFIGURATION_TYPES:STRING=Debug;Profile\n")


if __name__ == "__main__":
    unittest.main()
