# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression for special values in the shared precision verifier."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


_SPECIAL_VALUE_MAIN = r'''
#include <limits>
#include "test/frame/verify.h"
int main()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float values[] = {inf, -inf, nan, 0.0f, 1.0f};
    for (auto mode : {sparse_test::PrecisionMode::MERE_MARE,
                      sparse_test::PrecisionMode::COMBINED}) {
        sparse_test::VerifyConfig config;
        config.SetMode(mode);
        for (float actual : values) {
            for (float golden : values) {
                const bool expected = actual == golden ||
                    (std::isnan(actual) && std::isnan(golden));
                if (sparse_test::Verifier::verifyVector(
                        &actual, &golden, 1, 1, config, "special") != expected) return 1;
                const float output[] = {1.0f, actual, 2.0f};
                const float reference[] = {1.0f, golden, 2.0f};
                if (sparse_test::Verifier::verifyVector(
                        output, reference, 3, 1, config, "mixed") != expected) return 2;
            }
        }
        const float actual = 1.00001f, golden = 1.0f;
        if (!sparse_test::Verifier::verifyVector(
                &actual, &golden, 1, 1, config, "finite_tolerance")) return 3;
    }
}
'''


_SCALAR_MODE_MAIN = r'''
#include <cmath>
#include <cstdio>
#include "test/frame/verify.h"

using sparse_test::PrecisionMode;
using sparse_test::VerifyConfig;
using sparse_test::Verifier;

static int failures = 0;

static void expect(bool actual, bool expected, const char* what)
{
    if (actual != expected) {
        std::printf("scalar mode mismatch: %s\n", what);
        failures++;
    }
}

int main()
{
    VerifyConfig exact;
    exact.SetMode(PrecisionMode::EXACT);
    expect(Verifier::verifyScalar(1.0f, 1.0f + 1e-6f, exact, "exact"), false,
           "EXACT must not pass near-equal values within absTol");
    expect(Verifier::verifyScalar(1.0f, 1.0f, exact, "exact_eq"), true,
           "EXACT must pass equal values");

    VerifyConfig integer;
    integer.SetMode(PrecisionMode::INTEGER);
    expect(Verifier::verifyScalar(3.0f, 3.9f, integer, "int"), true,
           "INTEGER must compare truncated values");
    expect(Verifier::verifyScalar(3.0f, 4.0f, integer, "int_diff"), false,
           "INTEGER must fail different values");

    VerifyConfig rel;
    rel.SetMode(PrecisionMode::REL);
    rel.SetRelTol(1e-3);
    expect(Verifier::verifyScalar(1000.0f, 1000.05f, rel, "rel"), true,
           "REL must use relative error, not absTol");

    VerifyConfig absCfg;
    absCfg.SetMode(PrecisionMode::ABS);
    absCfg.SetAbsTol(0.0009765625);
    const float out = 0.0f, gold = 0.0009765625f;
    expect(Verifier::verifyScalar(out, gold, absCfg, "abs_s"), true,
           "ABS boundary must pass at diff == absTol");
    expect(Verifier::verifyVector(&out, &gold, 1, 1, absCfg, "abs_v"), true,
           "ABS vector boundary must agree with scalar");

    VerifyConfig mereMare;
    mereMare.SetMode(PrecisionMode::MERE_MARE);
    mereMare.SetMERE(1e-2);
    expect(Verifier::verifyScalar(2.0f, 2.0001f, mereMare, "mere"), true,
           "MERE_MARE must use relative error, not absTol");

    return failures == 0 ? 0 : 1;
}
'''


class VerifyNonfiniteTest(unittest.TestCase):
    def test_special_value_matrix(self):
        self._compile_and_run(_SPECIAL_VALUE_MAIN, "verify")

    def test_scalar_mode_semantics(self):
        self._compile_and_run(_SCALAR_MODE_MAIN, "verify_scalar")

    def _compile_and_run(self, cpp_source, exe_name):
        compiler = shutil.which("g++")
        if compiler is None:
            self.skipTest("g++ is required")
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "acl").mkdir()
            # Only the data type enum is needed; no ACL runtime is called.
            (work / "acl/acl.h").write_text(
                "enum aclDataType {ACL_FLOAT, ACL_FLOAT16, ACL_BF16, "
                "ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E5M2};\n")
            source = work / "verify.cpp"
            source.write_text(cpp_source)
            executable = work / exe_name
            subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-I" + str(work), "-I" + str(root), str(source),
                            "-o", str(executable)], check=True)
            subprocess.run([str(executable)], check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
