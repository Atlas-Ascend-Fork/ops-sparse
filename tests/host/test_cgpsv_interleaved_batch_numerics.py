# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Host numerical regression tests for arch35 cgpsv_interleaved_batch_kernel.cpp."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_SRC = ROOT / "sparse/cgpsv_interleaved_batch/arch35/cgpsv_interleaved_batch_kernel.cpp"

STUB_PREAMBLE = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define __simt_callee__
#define __gm__

using ::fabsf;
using ::fmaf;
using ::fmaxf;
using std::isfinite;
using std::isnan;

static inline uint32_t __float_as_uint(float value)
{
    uint32_t bits = 0U;
    const unsigned char *src = reinterpret_cast<const unsigned char *>(&value);
    unsigned char *dst = reinterpret_cast<unsigned char *>(&bits);
    for (size_t i = 0; i < sizeof(bits); ++i) {
        dst[i] = src[i];
    }
    return bits;
}

static inline float __uint_as_float(uint32_t bits)
{
    float value = 0.0f;
    const unsigned char *src = reinterpret_cast<const unsigned char *>(&bits);
    unsigned char *dst = reinterpret_cast<unsigned char *>(&value);
    for (size_t i = 0; i < sizeof(value); ++i) {
        dst[i] = src[i];
    }
    return value;
}

static inline float cgpsv_test_rsqrtf(float value)
{
    return 1.0f / std::sqrt(value);
}

#define rsqrtf cgpsv_test_rsqrtf
"""

HARNESS_MAIN = r"""
static void CgpsvProcessOneBatch(
    const Complex *dsGm, const Complex *dlGm, const Complex *dGm,
    const Complex *duGm, const Complex *dwGm, Complex *xGm,
    Complex *wsD, Complex *wsDU, Complex *wsDW, Complex *wsD4, Complex *wsD5,
    int32_t m, int32_t rowStride, int32_t bc, uint32_t myBatch)
{
    if (m == 1) {
        CgpsvSolveM1(dGm, xGm, myBatch);
    } else if (m == 2) {
        CgpsvSolveM2(dlGm, dGm, duGm, xGm, rowStride, myBatch);
    } else {
        CgpsvSolveM3(dsGm, dlGm, dGm, duGm, dwGm, xGm,
                     wsD, wsDU, wsDW, wsD4, wsD5, m, rowStride, bc, myBatch);
    }
}

static void Require(bool cond, const char *msg)
{
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void ExpectClose(Complex got, Complex expected, float relTol, const char *msg)
{
    if (!std::isfinite(got.real) || !std::isfinite(got.imag)) {
        std::fprintf(stderr, "FAIL (%s): non-finite got=(%g, %g) expected=(%g, %g)\n",
                     msg, got.real, got.imag, expected.real, expected.imag);
        std::exit(1);
    }
    const double dr = static_cast<double>(got.real) - static_cast<double>(expected.real);
    const double di = static_cast<double>(got.imag) - static_cast<double>(expected.imag);
    const double err = std::hypot(dr, di);
    const double ref = std::hypot(static_cast<double>(expected.real), static_cast<double>(expected.imag));
    if (err > static_cast<double>(relTol) * std::fmax(ref, 1.0)) {
        std::fprintf(stderr, "FAIL (%s): got=(%g, %g) expected=(%g, %g) err=%g\n",
                     msg, got.real, got.imag, expected.real, expected.imag, err);
        std::exit(1);
    }
}

static void TestEquationScaleIgnoresInfinity()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float small = 0x1p-63f;
    Complex v0{inf, 0.0f};
    Complex v1{small, -small};
    Complex z{0.0f, 0.0f};
    const float factor = CgpsvEquationScale(v0, v1, z, z, z, z);
    Require(factor == 1.0f, "CgpsvEquationScale must return 1.0f when a row contains Inf");
    CgpsvScaleEquation(v0, v1, z, z, z, z);
    Require(v1.real == small && v1.imag == -small, "CgpsvScaleEquation must not flush finite entries on Inf");
}

static void TestFirstRowHugeUpperNoExponentWrap()
{
    const float exps[] = {0x1p124f, 0x1p125f, 0x1p126f, 0x1p127f};
    for (float mag : exps) {
        const Complex rhs{0.0f, 0.0f};
        const Complex upper{mag, 0.0f};
        const Complex x1{16.0f, -8.0f};
        const Complex pivot{mag, 0.0f};
        const Complex got = CgpsvFirstRow(rhs, upper, x1, pivot);
        ExpectClose(got, {-16.0f, 8.0f}, 1e-5f, "CgpsvFirstRow magnitude >= 2^124");
    }
}

static void TestSolveM2SmithNumeratorOverflow()
{
    // Row 0: (2 + 2i) x0 + 1 * x1 = 0
    // Row 1: 2^-120 * x1 = (-1.5 * 2^7, -1.5 * 2^7) => x1 = (-1.5 * 2^127, -1.5 * 2^127)
    // Exact x0 = (1.5 * 2^127, 1.5 * 2^127) / (2 + 2i) = (0.75 * 2^127, 0).
    Complex dl[2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    Complex d[2] = {{2.0f, 2.0f}, {0x1p-120f, 0.0f}};
    Complex du[2] = {{1.0f, 0.0f}, {0.0f, 0.0f}};
    Complex x[2] = {{0.0f, 0.0f}, {-192.0f, -192.0f}};
    CgpsvProcessOneBatch(nullptr, dl, d, du, nullptr, x, nullptr, nullptr, nullptr, nullptr, nullptr, 2, 1, 1, 0);
    ExpectClose(x[0], {0x1.8p126f, 0.0f}, 1e-5f, "m=2 Smith numerator protection");
}

static void TestBackwardSubOverflowAndSmithProtection()
{
    // Case A: m=3 intermediate product du[1] * x[2] = 2^20 * 2^120 = 2^140 overflows FP32,
    // while true x[1] = -(2^140) / 2^100 = -2^40 is an ordinary finite float.
    {
        constexpr int32_t m = 3;
        Complex ds[m] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        Complex dl[m] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        Complex d[m] = {{1.0f, 0.0f}, {0x1p100f, 0.0f}, {0x1p-100f, 0.0f}};
        Complex du[m] = {{0.0f, 0.0f}, {0x1p20f, 0.0f}, {0.0f, 0.0f}};
        Complex dw[m] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        Complex x[m] = {{3.0f, -2.0f}, {0.0f, 0.0f}, {0x1p20f, 0.0f}};
        Complex wsD[m], wsDU[m], wsDW[m], wsD4[m], wsD5[m];
        CgpsvProcessOneBatch(ds, dl, d, du, dw, x, wsD, wsDU, wsDW, wsD4, wsD5, m, 1, 1, 0);
        ExpectClose(x[2], {0x1p120f, 0.0f}, 1e-5f, "m=3 product overflow x[2]");
        ExpectClose(x[1], {-0x1p40f, 0.0f}, 1e-5f, "m=3 product overflow x[1]");
        ExpectClose(x[0], {3.0f, -2.0f}, 1e-5f, "m=3 product overflow x[0]");
    }

    // Case B: two-step shift (> 126) in CgpsvBackwardRowSlow (2^126 * 2^126 = 2^252).
    {
        const Complex zero{0.0f, 0.0f};
        const Complex diag[1] = {{0x1p126f, 0.0f}};
        const Complex du[1] = {{0x1p126f, 0.0f}};
        const Complex rhs[1] = {zero};
        const Complex zArr[1] = {zero};
        const Complex got = CgpsvBackwardRowSlow(
            diag, du, zArr, zArr, zArr, rhs, 0, 0,
            {0x1p126f, 0.0f}, zero, zero, zero);
        ExpectClose(got, {-0x1p126f, 0.0f}, 1e-5f, "CgpsvBackwardRowSlow two-step shift");
    }

    // Case C: m=3 Smith numerator overflow in CgpsvBackwardSub.
    {
        constexpr int32_t m = 3;
        Complex ds[m] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        Complex dl[m] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        Complex d[m] = {{1.0f, 0.0f}, {2.0f, 2.0f}, {0x1p-120f, 0.0f}};
        Complex du[m] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}};
        Complex dw[m] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        Complex x[m] = {{5.0f, 1.0f}, {0.0f, 0.0f}, {-192.0f, -192.0f}};
        Complex wsD[m], wsDU[m], wsDW[m], wsD4[m], wsD5[m];
        CgpsvProcessOneBatch(ds, dl, d, du, dw, x, wsD, wsDU, wsDW, wsD4, wsD5, m, 1, 1, 0);
        ExpectClose(x[1], {0x1.8p126f, 0.0f}, 1e-5f, "m=3 Smith numerator protection");
        ExpectClose(x[0], {5.0f, 1.0f}, 1e-5f, "m=3 Smith numerator x[0]");
    }

    // Case D: m=1 Smith numerator overflow via CgpsvSolveM1 slow path.
    {
        Complex d[1] = {{2.0f, 2.0f}};
        Complex x[1] = {{0x1.8p127f, 0x1.8p127f}};
        CgpsvProcessOneBatch(nullptr, nullptr, d, nullptr, nullptr, x,
                             nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 1, 0);
        ExpectClose(x[0], {0x1.8p126f, 0.0f}, 1e-5f, "m=1 Smith numerator protection");
    }

    // Case E: m=6 mid-sweep slow-path takeover (row 3 overflows, slow path finishes rows 3..0).
    {
        constexpr int32_t m = 6;
        Complex ds[m] = {};
        Complex dl[m] = {};
        Complex d[m] = {{2.0f, 0.0f}, {2.0f, 0.0f}, {2.0f, 0.0f}, {0x1p100f, 0.0f}, {0x1p-100f, 0.0f}, {1.0f, 0.0f}};
        Complex du[m] = {{0.5f, 0.0f}, {0.5f, 0.0f}, {0.0f, 0.0f}, {0x1p20f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        Complex dw[m] = {};
        Complex x[m] = {{2.5f, 0.0f}, {2.5f, 0.0f}, {2.0f, 0.0f}, {0.0f, 0.0f}, {0x1p20f, 0.0f}, {3.0f, -1.0f}};
        Complex wsD[m], wsDU[m], wsDW[m], wsD4[m], wsD5[m];
        CgpsvProcessOneBatch(ds, dl, d, du, dw, x, wsD, wsDU, wsDW, wsD4, wsD5, m, 1, 1, 0);
        ExpectClose(x[5], {3.0f, -1.0f}, 1e-5f, "m=6 mid-sweep x[5]");
        ExpectClose(x[4], {0x1p120f, 0.0f}, 1e-5f, "m=6 mid-sweep x[4]");
        ExpectClose(x[3], {-0x1p40f, 0.0f}, 1e-5f, "m=6 mid-sweep x[3]");
        ExpectClose(x[2], {1.0f, 0.0f}, 1e-5f, "m=6 mid-sweep x[2]");
        ExpectClose(x[1], {1.0f, 0.0f}, 1e-5f, "m=6 mid-sweep x[1]");
        ExpectClose(x[0], {1.0f, 0.0f}, 1e-5f, "m=6 mid-sweep x[0]");
    }
}

static void TestOrdinaryPentadiagonalResidual()
{
    constexpr int32_t m = 6;
    Complex ds[m] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.2f, -0.1f}, {-0.3f, 0.2f}, {0.1f, 0.1f}, {-0.2f, -0.1f}};
    Complex dl[m] = {{0.0f, 0.0f}, {-0.5f, 0.3f}, {0.4f, -0.2f}, {-0.1f, 0.6f}, {0.3f, -0.4f}, {0.2f, 0.5f}};
    Complex d[m]  = {{4.0f, 1.0f}, {5.0f, -1.0f}, {4.5f, 0.5f}, {5.5f, -0.5f}, {4.2f, 1.2f}, {4.8f, -0.8f}};
    Complex du[m] = {{0.3f, -0.4f}, {-0.2f, 0.5f}, {0.6f, 0.1f}, {-0.4f, -0.3f}, {0.5f, 0.2f}, {0.0f, 0.0f}};
    Complex dw[m] = {{-0.1f, 0.2f}, {0.2f, -0.1f}, {-0.2f, 0.3f}, {0.1f, -0.2f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    Complex xTrue[m] = {{1.0f, -1.0f}, {2.0f, 0.5f}, {-1.5f, 1.0f}, {0.5f, -2.0f}, {1.2f, 0.8f}, {-0.7f, 1.3f}};
    Complex b[m];
    for (int32_t i = 0; i < m; ++i) {
        Complex acc{0.0f, 0.0f};
        auto addMul = [&](Complex a, Complex v) {
            acc.real += a.real * v.real - a.imag * v.imag;
            acc.imag += a.real * v.imag + a.imag * v.real;
        };
        if (i >= 2) { addMul(ds[i], xTrue[i - 2]); }
        if (i >= 1) { addMul(dl[i], xTrue[i - 1]); }
        addMul(d[i], xTrue[i]);
        if (i + 1 < m) { addMul(du[i], xTrue[i + 1]); }
        if (i + 2 < m) { addMul(dw[i], xTrue[i + 2]); }
        b[i] = acc;
    }
    Complex wsD[m], wsDU[m], wsDW[m], wsD4[m], wsD5[m];
    CgpsvProcessOneBatch(ds, dl, d, du, dw, b, wsD, wsDU, wsDW, wsD4, wsD5, m, 1, 1, 0);
    for (int32_t i = 0; i < m; ++i) {
        ExpectClose(b[i], xTrue[i], 1e-4f, "ordinary pentadiagonal solve");
    }
}

static void TestFiniteHugeEqualComponentsExact()
{
    // Both components are 2^127 (finite), while real + imag = 2^128 overflows to +Inf.
    // Component-wise finiteness must keep these on the fast path with zero error.
    constexpr float kHuge = 0x1p127f;
    // m = 3, A = I, rhs = [1, 1, 2^127 + 2^127i].
    {
        constexpr int32_t m = 3;
        Complex ds[m] = {};
        Complex dl[m] = {};
        Complex d[m] = {{1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}};
        Complex du[m] = {};
        Complex dw[m] = {};
        Complex x[m] = {{1.0f, 0.0f}, {1.0f, 0.0f}, {kHuge, kHuge}};
        Complex wsD[m], wsDU[m], wsDW[m], wsD4[m], wsD5[m];
        CgpsvProcessOneBatch(ds, dl, d, du, dw, x, wsD, wsDU, wsDW, wsD4, wsD5, m, 1, 1, 0);
        Require(x[0].real == 1.0f && x[0].imag == 0.0f, "m=3 identity huge equal components x[0]");
        Require(x[1].real == 1.0f && x[1].imag == 0.0f, "m=3 identity huge equal components x[1]");
        Require(x[2].real == kHuge && x[2].imag == kHuge, "m=3 identity huge equal components x[2]");
    }
    // m = 1, A = [1], rhs = [2^127 + 2^127i].
    {
        Complex d[1] = {{1.0f, 0.0f}};
        Complex x[1] = {{kHuge, kHuge}};
        CgpsvProcessOneBatch(nullptr, nullptr, d, nullptr, nullptr, x,
                             nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 1, 0);
        Require(x[0].real == kHuge && x[0].imag == kHuge, "m=1 identity huge equal components");
    }
    // m = 2, A = I, rhs = [2^127 + 2^127i, 2^127 + 2^127i].
    {
        Complex dl[2] = {};
        Complex d[2] = {{1.0f, 0.0f}, {1.0f, 0.0f}};
        Complex du[2] = {};
        Complex x[2] = {{kHuge, kHuge}, {kHuge, kHuge}};
        CgpsvProcessOneBatch(nullptr, dl, d, du, nullptr, x,
                             nullptr, nullptr, nullptr, nullptr, nullptr, 2, 1, 1, 0);
        Require(x[0].real == kHuge && x[0].imag == kHuge, "m=2 identity huge equal components x[0]");
        Require(x[1].real == kHuge && x[1].imag == kHuge, "m=2 identity huge equal components x[1]");
    }
}

int main()
{
    TestEquationScaleIgnoresInfinity();
    TestFirstRowHugeUpperNoExponentWrap();
    TestSolveM2SmithNumeratorOverflow();
    TestBackwardSubOverflowAndSmithProtection();
    TestFiniteHugeEqualComponentsExact();
    TestOrdinaryPentadiagonalResidual();
    return 0;
}
"""


def _extract_solver_core() -> str:
    source = KERNEL_SRC.read_text(encoding="utf-8")
    start_marker = "struct Complex {"
    end_marker = "__simt_vf__ __aicore__"
    start_idx = source.index(start_marker)
    end_idx = source.index(end_marker)
    return source[start_idx:end_idx]


@pytest.mark.parametrize("opt_flag", ["-O0", "-O2"])
def test_cgpsv_interleaved_batch_numerics(tmp_path: Path, opt_flag: str) -> None:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ not available on PATH")

    cpp_path = tmp_path / "cgpsv_numerics_driver.cpp"
    exe_path = tmp_path / "cgpsv_numerics_driver"
    cpp_path.write_text(
        STUB_PREAMBLE + "\n" + _extract_solver_core() + "\n" + HARNESS_MAIN,
        encoding="utf-8",
    )

    compile_cmd = [
        compiler,
        "-std=c++17",
        opt_flag,
        "-Wall",
        "-Wextra",
        "-Werror",
        str(cpp_path),
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, f"compile failed ({opt_flag}):\n{comp.stderr}"

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, f"driver failed ({opt_flag}):\n{run.stdout}\n{run.stderr}"
