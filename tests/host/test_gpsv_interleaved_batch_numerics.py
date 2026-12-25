# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host numerical regression tests for arch35 gpsv_interleaved_batch_kernel.cpp."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIR = "sparse/gpsv_interleaved_batch/arch35"
KERNEL_SRC = ROOT / KERNEL_DIR / "gpsv_interleaved_batch_kernel.cpp"

STUB_PREAMBLE = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define __simt_callee__
#define __gm__
using std::isfinite;
using std::isnan;
static inline float rsqrtf(float value) { return 1.0f / std::sqrt(value); }
static inline uint32_t __float_as_uint(float value)
{
    uint32_t bits = 0U; std::memcpy(&bits, &value, sizeof(bits)); return bits;
}
static inline float __uint_as_float(uint32_t bits)
{
    float value = 0.0f; std::memcpy(&value, &bits, sizeof(value)); return value;
}
"""

HARNESS_MAIN = r"""
static void Require(bool cond, const char *msg)
{
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}
static void ExpectClose(float got, float expected, float relTol, const char *msg)
{
    Require(std::isfinite(got), msg);
    const double err = std::fabs(static_cast<double>(got) - expected);
    if (err > relTol * std::fabs(static_cast<double>(expected))) {
        std::fprintf(stderr, "FAIL (%s): got=%g expected=%g\n", msg, got, expected);
        std::exit(1);
    }
}
// m=3 system whose row-1 product du[1] * x[2] = 2^20 * 2^120 = 2^140 overflows
// FP32 while the true x[1] = -2^140 / 2^100 = -2^40 is an ordinary finite
// float. Plain evaluation yields -Inf here and poisons x[0] via 0 * Inf = NaN.
static void TestBackSubProductOverflow()
{
    constexpr int32_t m = 3;
    float z[m] = {0.0f, 0.0f, 0.0f};
    float d[m] = {1.0f, 0x1p100f, 0x1p-100f};
    float du[m] = {0.0f, 0x1p20f, 0.0f};
    float x[m] = {3.0f, 0.0f, 0x1p20f};
    float wsD[m], wsDU[m], wsDW[m], wsD4[m], wsD5[m];
    GpsvProcessOneBatch(z, z, d, du, z, x, wsD, wsDU, wsDW, wsD4, wsD5, m, 1, 0);
    ExpectClose(x[2], 0x1p120f, 1e-5f, "m=3 last-row solve");
    ExpectClose(x[1], -0x1p40f, 1e-5f, "m=3 overflow rescue");
    ExpectClose(x[0], 3.0f, 1e-5f, "m=3 ordinary row stays finite");
}
// A shift beyond 126 must split into two normal-power steps without wrapping.
static void TestRowSolveTwoStepShift()
{
    const float got = GpsvBackwardRowSolve(0.0f, 0x1p126f, 0x1p126f, 0x1p126f,
                                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    ExpectClose(got, -0x1p126f, 1e-5f, "GpsvBackwardRowSolve two-step shift");
}
// Tiny coefficient whose low mantissa bits only survive if the rescale is
// applied to the large solution factor, not to the coefficient itself
// (2^-124 + 2^-144 would drop the 2^-144 term once scaled to subnormal 2^-130).
static void TestRowSolveTinyCoefficientKeepsLowBits()
{
    const float t = 0x1p-124f;
    const float c3 = t + 0x1p-144f;
    const float x = 0x1p127f;
    const float got = GpsvBackwardRowSolve(0.0f, 1.0f, 2.0f, x, -2.0f, x, c3, x, -t, x);
    ExpectClose(got, -0x1p-17f, 1e-5f, "RowSolve tiny coefficient keeps low bits");
}
// The singular-matrix signal (IEEE-754 Inf from a zero pivot) must survive.
static void TestSingularPivotSignal()
{
    float z[2] = {0.0f, 0.0f};
    float d[2] = {1.0f, 0.0f};
    float du[2] = {0.5f, 0.0f};
    float x[2] = {1.0f, 2.0f};
    float wsD[2], wsDU[2], wsDW[2], wsD4[2], wsD5[2];
    GpsvProcessOneBatch(z, z, d, du, z, x, wsD, wsDU, wsDW, wsD4, wsD5, 2, 1, 0);
    Require(std::isinf(x[1]) && x[1] > 0.0f, "zero pivot must signal +Inf");
    Require(std::isinf(x[0]) && x[0] < 0.0f, "inf-propagating row must signal -Inf");
}
// A zero diagonal inside RowSolve must still signal the IEEE-754 quotient.
static void TestRowSolveZeroDiagSignal()
{
    const float pos = GpsvBackwardRowSolve(2.0f, 0.0f, 0.0f, 0.0f);
    const float neg = GpsvBackwardRowSolve(-2.0f, 0.0f, 0.0f, 0.0f);
    const float negZero = GpsvBackwardRowSolve(2.0f, -0.0f, 0.0f, 0.0f);
    Require(std::isinf(pos) && pos > 0.0f, "zero diag signals +Inf");
    Require(std::isinf(neg) && neg < 0.0f, "negative rhs signals -Inf");
    Require(std::isinf(negZero) && negZero < 0.0f, "negative-zero diag flips sign");
    const float zeroOverZero = GpsvBackwardRowSolve(0.0f, 0.0f, 0.0f, 0.0f);
    Require(std::isnan(zeroOverZero), "0/0 signals NaN");
}
int main()
{
    TestBackSubProductOverflow();
    TestRowSolveTwoStepShift();
    TestRowSolveTinyCoefficientKeepsLowBits();
    TestSingularPivotSignal();
    TestRowSolveZeroDiagSignal();
    return 0;
}
"""


@pytest.mark.parametrize("opt_flag", ["-O0", "-O2"])
def test_gpsv_interleaved_batch_numerics(tmp_path: Path, opt_flag: str) -> None:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ not available on PATH")

    source = KERNEL_SRC.read_text(encoding="utf-8")
    core_start = source.index("__simt_callee__")
    core = source[core_start:source.index("__simt_vf__ __aicore__")]
    cpp_path = tmp_path / "gpsv_numerics_driver.cpp"
    exe_path = tmp_path / "gpsv_numerics_driver"
    cpp_path.write_text(STUB_PREAMBLE + "\n" + core + "\n" + HARNESS_MAIN,
                        encoding="utf-8")

    flags = [compiler, "-std=c++17", opt_flag, "-Wall", "-Wextra", "-Werror",
             str(cpp_path), "-o", str(exe_path)]
    comp = subprocess.run(flags, capture_output=True, text=True)
    assert comp.returncode == 0, f"compile failed ({opt_flag}):\n{comp.stderr}"

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, f"numerics check failed ({opt_flag}):\n{run.stderr}"
