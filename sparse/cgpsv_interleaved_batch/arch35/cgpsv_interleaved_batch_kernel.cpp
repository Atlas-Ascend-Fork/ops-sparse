/**
 * ----------------------------------------------------------------------------------------------------------
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ----------------------------------------------------------------------------------------------------------
 */

/*!
 * \file cgpsv_interleaved_batch_kernel.cpp
 * \brief aclsparseCgpsvInterleavedBatch SIMT kernel (complex64 QR/Givens rotation pentadiagonal solver).
 *
 * Layered structure:
 *   kernel_do -> kernel<<<>>> -> Launcher::Process() -> asc_vf_call<CgpsvSimtCompute>
 *
 * SIMT model: each thread independently processes 1 batch.
 *
 * Algorithm: QR factorization via Givens rotations for pentadiagonal matrix.
 * For row i = 1..m-1:
 *   Step 1 (i>=2): Givens rotation on rows (i-2, i) to eliminate A[i, i-2]
 *   Step 2 (i>=1): Givens rotation on rows (i-1, i) to eliminate A[i, i-1]
 * Result: Q^H A = R (upper triangular), Q^H b = b'
 * Fill-in creates 4th and 5th upper diagonals: d4'[i]=R[i,i+3], d5'[i]=R[i,i+4].
 * Workspace stores R diagonals: d', du', dw', d4', d5'; b' is stored in x.
 * Backward substitution (Smith complex division):
 *   x[i] = (b'[i] - du'*x[i+1] - dw'*x[i+2] - d4'*x[i+3] - d5'*x[i+4]) / d'[i]
 *
 * Data layout: interleaved, element (row i, batch b) at i * rowStride + b.
 */

#include <cstdint>
#include <limits>
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"
#include "cgpsv_interleaved_batch_kernel.h"

namespace {

struct Complex {
    float real;
    float imag;
};

static_assert(sizeof(Complex) == 8, "complex64 layout");

__simt_callee__ inline Complex ReadComplex(__gm__ const Complex *values, int64_t i)
{
    return {values[i].real, values[i].imag};
}

__simt_callee__ inline void WriteComplex(__gm__ Complex *values, int64_t i, Complex value)
{
    values[i].real = value.real;
    values[i].imag = value.imag;
}

__simt_callee__ inline Complex CgpsvScale(Complex value, float factor)
{
    return {value.real * factor, value.imag * factor};
}

// A rotation combines two entries of different rows, so an equation whose largest
// magnitude exceeds this threshold is scaled down before it takes part in the rotations.
constexpr float kCgpsvEquationScaleThreshold = 0x1p120f;

__simt_callee__ inline float CgpsvMagnitude(Complex value)
{
    return fmaxf(fabsf(value.real), fabsf(value.imag));
}

// Power of two that brings the largest of six entries into [2^64, 2^65); 1 when no entry is huge.
__simt_callee__ inline float CgpsvEquationScale(Complex v0, Complex v1, Complex v2, Complex v3,
                                                Complex v4, Complex v5)
{
    constexpr uint32_t mantissaBits = 23U;
    const float magnitude = fmaxf(fmaxf(fmaxf(CgpsvMagnitude(v0), CgpsvMagnitude(v1)),
                                        fmaxf(CgpsvMagnitude(v2), CgpsvMagnitude(v3))),
                                  fmaxf(CgpsvMagnitude(v4), CgpsvMagnitude(v5)));
    if (__builtin_expect(magnitude > kCgpsvEquationScaleThreshold, 0)) {
        if (!isfinite(magnitude)) {
            return 1.0f;
        }
        const uint32_t exponent = (__float_as_uint(magnitude) >> mantissaBits) & 0xFFU;
        return __uint_as_float((318U - exponent) << mantissaBits);
    }
    return 1.0f;
}

// Multiply one equation (its coefficients and right-hand side) by a power of two when
// its largest entry is huge. Scaling an equation leaves the solution unchanged.
__simt_callee__ inline void CgpsvScaleEquation(Complex &v0, Complex &v1, Complex &v2, Complex &v3,
                                               Complex &v4, Complex &v5)
{
    const float factor = CgpsvEquationScale(v0, v1, v2, v3, v4, v5);
    if (factor != 1.0f) {
        v0 = CgpsvScale(v0, factor);
        v1 = CgpsvScale(v1, factor);
        v2 = CgpsvScale(v2, factor);
        v3 = CgpsvScale(v3, factor);
        v4 = CgpsvScale(v4, factor);
        v5 = CgpsvScale(v5, factor);
    }
}

// value - factor * other
__simt_callee__ inline Complex CgpsvSubProduct(Complex value, Complex factor, Complex other)
{
    return {fmaf(factor.imag, other.imag, fmaf(-factor.real, other.real, value.real)),
            fmaf(-factor.imag, other.real, fmaf(-factor.real, other.imag, value.imag))};
}

__simt_callee__ inline float CgpsvDivideComponent(float numerator, float denominator)
{
    if (denominator != 0.0f) {
        return numerator / denominator;
    }
    // Preserve IEEE classification and the sign of a zero denominator.
    if (numerator == 0.0f || isnan(numerator)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const bool negative = static_cast<bool>(__builtin_signbit(numerator)) !=
        static_cast<bool>(__builtin_signbit(denominator));
    return negative ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
}

// Recompute only an overflowing Smith numerator. Keep the divisor intact so
// a small divisor cannot flush to zero, and avoid scaling a finite component.
template <bool ProtectNumerator>
__simt_callee__ inline float CgpsvSmithComponent(float cross, float ratio, float leading, float denominator)
{
    const float numerator = fmaf(cross, ratio, leading);
    if (ProtectNumerator && !isfinite(numerator) && isfinite(cross) && isfinite(ratio) && isfinite(leading)) {
        const float halfNumerator = fmaf(cross * 0.5f, ratio, leading * 0.5f);
        return 2.0f * CgpsvDivideComponent(halfNumerator, denominator);
    }
    return CgpsvDivideComponent(numerator, denominator);
}

// Smith complex division: the larger denominator component carries the ratio, so
// neither the denominator nor its components are squared.
template <bool ProtectNumerator = false>
__simt_callee__ inline Complex CgpsvDivide(Complex a, Complex b)
{
    // Above 2^126 the sum c + d * (d / c) of the Smith formula can overflow. Scaling both
    // operands by the same power of two keeps the quotient and is exact. The larger
    // denominator component is brought into [2^63, 2^64), where every later sum stays small.
    constexpr uint32_t mantissaBits = 23U;
    const float denominatorScale = fmaxf(fabsf(b.real), fabsf(b.imag));
    if (denominatorScale > 0x1p126f && isfinite(denominatorScale)) {
        const uint32_t exponent = (__float_as_uint(denominatorScale) >> mantissaBits) & 0xFFU;
        const float factor = __uint_as_float((317U - exponent) << mantissaBits);
        a = CgpsvScale(a, factor);
        b = CgpsvScale(b, factor);
    }

    if (b.imag == 0.0f && isfinite(a.real) && isfinite(a.imag)) {
        return {a.real / b.real, a.imag / b.real};
    }
    if (b.real == 0.0f && isfinite(a.real) && isfinite(a.imag)) {
        return {a.imag / b.imag, -a.real / b.imag};
    }
    if (fabsf(b.real) >= fabsf(b.imag)) {
        const float ratio = b.imag / b.real;
        const float denominator = fmaf(b.imag, ratio, b.real);
        return {CgpsvSmithComponent<ProtectNumerator>(a.imag, ratio, a.real, denominator),
                CgpsvSmithComponent<ProtectNumerator>(-a.real, ratio, a.imag, denominator)};
    }
    const float ratio = b.real / b.imag;
    const float denominator = fmaf(b.real, ratio, b.imag);
    return {CgpsvSmithComponent<ProtectNumerator>(a.real, ratio, a.imag, denominator),
            CgpsvSmithComponent<ProtectNumerator>(a.imag, ratio, -a.real, denominator)};
}

__simt_callee__ inline Complex CgpsvConj(Complex value)
{
    return {value.real, -value.imag};
}

__simt_callee__ inline Complex CgpsvMul(Complex a, Complex b)
{
    return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}

// Givens rotation with a real cosine and a complex sine (|cos|^2 + |sin|^2 = 1):
//   [cos        sin] [pivot]   [hyp]
//   [-conj(sin) cos] [target]  [ 0 ]
struct CgpsvRotation {
    Complex hyp;
    float cos;
    Complex sin;
};

// With q = 1 / (|pivot| * n): cos = |pivot|^2 q, sin = pivot * conj(target) * q,
// hyp = pivot * (n^2 q), where n^2 = |pivot|^2 + |target|^2.
__simt_callee__ inline CgpsvRotation CgpsvRotationFromSquares(Complex pivot, Complex target, float pivotSq, float normSq)
{
    if (pivotSq == 0.0f) {
        // A zero pivot takes the whole target: cos = 0, sin = conj(target) / |target|.
        const float inverse = rsqrtf(normSq);
        return {{normSq * inverse, 0.0f}, 0.0f, CgpsvScale(CgpsvConj(target), inverse)};
    }
    const float q = rsqrtf(pivotSq * normSq);
    return {CgpsvScale(pivot, normSq * q), pivotSq * q, CgpsvScale(CgpsvMul(pivot, CgpsvConj(target)), q)};
}

// Avoid intermediate square underflow/overflow when the norm is representable.
// A zero column needs no rotation; later rows can still supply a nonzero pivot.
__simt_callee__ inline CgpsvRotation CgpsvGivens(Complex pivot, Complex target)
{
    const float pivotSq = fmaf(pivot.real, pivot.real, pivot.imag * pivot.imag);
    const float normSq = fmaf(target.real, target.real, fmaf(target.imag, target.imag, pivotSq));
    // The common range keeps |pivot| * n representable without any scaling; NaN takes the scaled path.
    constexpr float kMinProduct = 1e-30f;
    constexpr float kMaxProduct = 1e30f;
    const float product = pivotSq * normSq;
    if (product >= kMinProduct && product <= kMaxProduct) {
        return CgpsvRotationFromSquares(pivot, target, pivotSq, normSq);
    }

    const float scale = fmaxf(fmaxf(fabsf(pivot.real), fabsf(pivot.imag)),
                              fmaxf(fabsf(target.real), fabsf(target.imag)));
    if (scale <= 0.0f) {
        return {pivot, 1.0f, {0.0f, 0.0f}};
    }
    // Clamp the FP32 exponent to keep the power-of-two scaling factors normal.
    constexpr uint32_t mantissaBits = 23U;
    constexpr uint32_t twiceExponentBias = 254U;
    uint32_t exponent = (__float_as_uint(scale) >> mantissaBits) & 0xFFU;
    exponent = exponent < 1U ? 1U : exponent;
    exponent = exponent >= twiceExponentBias ? twiceExponentBias - 1U : exponent;
    const float scaleUp = __uint_as_float((twiceExponentBias - exponent) << mantissaBits);
    const float scaleDown = __uint_as_float(exponent << mantissaBits);
    const Complex p = CgpsvScale(pivot, scaleUp);
    const Complex t = CgpsvScale(target, scaleUp);
    // The largest scaled magnitude is in [1, 4), keeping both sums in [1, 64).
    const float scaledPivotSq = fmaf(p.real, p.real, p.imag * p.imag);
    const float scaledNormSq = fmaf(t.real, t.real, fmaf(t.imag, t.imag, scaledPivotSq));
    const CgpsvRotation rotation = CgpsvRotationFromSquares(p, t, scaledPivotSq, scaledNormSq);
    return {CgpsvScale(rotation.hyp, scaleDown), rotation.cos, rotation.sin};
}

// upperOut = cos * upper + sin * below;  belowOut = -conj(sin) * upper + cos * below.
__simt_callee__ inline void CgpsvRotatePair(float cos, Complex sin, Complex upper, Complex below,
                                            Complex &upperOut, Complex &belowOut)
{
    upperOut = {fmaf(sin.real, below.real, fmaf(-sin.imag, below.imag, cos * upper.real)),
                fmaf(sin.real, below.imag, fmaf(sin.imag, below.real, cos * upper.imag))};
    belowOut = {fmaf(-sin.real, upper.real, fmaf(-sin.imag, upper.imag, cos * below.real)),
                fmaf(sin.imag, upper.real, fmaf(-sin.real, upper.imag, cos * below.imag))};
}

__simt_callee__ inline bool CgpsvIsFinite(Complex value)
{
    return isfinite(value.real) && isfinite(value.imag);
}

__simt_callee__ inline int32_t CgpsvUnbiasedExp(float magnitude)
{
    constexpr uint32_t kMantissaBits = 23U;
    return static_cast<int32_t>((__float_as_uint(magnitude) >> kMantissaBits) & 0xFFU) - 127;
}

// Multiply by 2^(-shift) using only normal FP32 powers of two (at most two steps for shift <= 252).
__simt_callee__ inline Complex CgpsvScaleDownPow2(Complex value, int32_t shift)
{
    constexpr uint32_t kMantissaBits = 23U;
    constexpr int32_t kMaxStepShift = 126;
    while (shift > 0) {
        const int32_t step = (shift > kMaxStepShift) ? kMaxStepShift : shift;
        const float factor = __uint_as_float(static_cast<uint32_t>(127 - step) << kMantissaBits);
        value = CgpsvScale(value, factor);
        shift -= step;
    }
    return value;
}

__simt_callee__ inline int32_t CgpsvMaxTermExp(int32_t peakExp, Complex coeff, Complex sol)
{
    const float magC = CgpsvMagnitude(coeff);
    const float magX = CgpsvMagnitude(sol);
    if (magC > 0.0f && magX > 0.0f) {
        const int32_t prodExp = CgpsvUnbiasedExp(magC) + CgpsvUnbiasedExp(magX);
        return (prodExp > peakExp) ? prodExp : peakExp;
    }
    return peakExp;
}

__simt_callee__ inline void CgpsvAccumSlowTerm(
    Complex &val, Complex coeff, Complex sol, bool &allFinite, int32_t &peakExp)
{
    allFinite = allFinite && CgpsvIsFinite(coeff);
    peakExp = CgpsvMaxTermExp(peakExp, coeff, sol);
    val = CgpsvSubProduct(val, coeff, sol);
}

// Re-reads the five R bands and RHS from GM so the fast backward loop keeps
// none of them live across this cold path, preventing register spills.
__simt_callee__ inline Complex CgpsvBackwardRowSlow(
    __gm__ const Complex *wsD,
    __gm__ const Complex *wsDU,
    __gm__ const Complex *wsDW,
    __gm__ const Complex *wsD4,
    __gm__ const Complex *wsD5,
    __gm__ const Complex *xGm,
    int64_t idx, int64_t idxX,
    Complex x1, Complex x2, Complex x3, Complex x4)
{
    bool allFinite = CgpsvIsFinite(x1) && CgpsvIsFinite(x2) && CgpsvIsFinite(x3) && CgpsvIsFinite(x4);
    Complex val = ReadComplex(xGm, idxX);
    allFinite = allFinite && CgpsvIsFinite(val);
    const float magRhs = CgpsvMagnitude(val);
    int32_t peakExp = (magRhs > 0.0f) ? CgpsvUnbiasedExp(magRhs) : -150;
    CgpsvAccumSlowTerm(val, ReadComplex(wsDU, idx), x1, allFinite, peakExp);
    CgpsvAccumSlowTerm(val, ReadComplex(wsDW, idx), x2, allFinite, peakExp);
    CgpsvAccumSlowTerm(val, ReadComplex(wsD4, idx), x3, allFinite, peakExp);
    CgpsvAccumSlowTerm(val, ReadComplex(wsD5, idx), x4, allFinite, peakExp);
    Complex diag = ReadComplex(wsD, idx);
    if (!CgpsvIsFinite(val) && allFinite) {
        constexpr int32_t kTargetExp = 122;
        constexpr int32_t kMinShift = 4;
        const int32_t shift = (peakExp - kTargetExp > kMinShift) ? (peakExp - kTargetExp) : kMinShift;
        val = CgpsvScaleDownPow2(ReadComplex(xGm, idxX), shift);
        val = CgpsvSubProduct(val, CgpsvScaleDownPow2(ReadComplex(wsDU, idx), shift), x1);
        val = CgpsvSubProduct(val, CgpsvScaleDownPow2(ReadComplex(wsDW, idx), shift), x2);
        val = CgpsvSubProduct(val, CgpsvScaleDownPow2(ReadComplex(wsD4, idx), shift), x3);
        val = CgpsvSubProduct(val, CgpsvScaleDownPow2(ReadComplex(wsD5, idx), shift), x4);
        diag = CgpsvScaleDownPow2(diag, shift);
    }
    return CgpsvDivide<true>(val, diag);
}

// ---------------------------------------------------------------------------
// Backward substitution for the upper-triangular band system (bandwidth 4 above), m >= 3.
// R diagonals in workspace: d'[i], du'[i], dw'[i], d4'[i], d5'[i] at i*bc + myBatch.
// b'[i] stored in xGm[i*rowStride + myBatch]; the solution overwrites it in place.
// Every row reads all five diagonals: rows m-1 and m-2 store d4'/d5' as well, and the
// solution components beyond the last row are zero.
// No singularity guards: IEEE-754 division yields Inf/NaN for singular input.
// ---------------------------------------------------------------------------
__simt_callee__ inline void
CgpsvBackwardSub(
    __gm__ const Complex *wsD,
    __gm__ const Complex *wsDU,
    __gm__ const Complex *wsDW,
    __gm__ const Complex *wsD4,
    __gm__ const Complex *wsD5,
    __gm__ Complex *xGm,
    int32_t m, int32_t bc, int32_t rowStride, uint32_t myBatch)
{
    Complex xIp1{0.0f, 0.0f};
    Complex xIp2{0.0f, 0.0f};
    Complex xIp3{0.0f, 0.0f};
    Complex xIp4{0.0f, 0.0f};

    for (int32_t i = m - 1; i >= 0; i--) {
        int64_t idx = (int64_t)i * bc + myBatch;
        int64_t idxX = (int64_t)i * rowStride + myBatch;
        Complex val = CgpsvSubProduct(ReadComplex(xGm, idxX), ReadComplex(wsDU, idx), xIp1);
        val = CgpsvSubProduct(val, ReadComplex(wsDW, idx), xIp2);
        val = CgpsvSubProduct(val, ReadComplex(wsD4, idx), xIp3);
        val = CgpsvDivide(CgpsvSubProduct(val, ReadComplex(wsD5, idx), xIp4), ReadComplex(wsD, idx));
        if (__builtin_expect(!CgpsvIsFinite(val), 0)) {
            val = CgpsvBackwardRowSlow(wsD, wsDU, wsDW, wsD4, wsD5, xGm, idx, idxX, xIp1, xIp2, xIp3, xIp4);
        }
        xIp4 = xIp3; xIp3 = xIp2; xIp2 = xIp1; xIp1 = val;
        WriteComplex(xGm, idxX, val);
    }
}

// m == 1: trivial Smith division.
__simt_callee__ inline void CgpsvSolveM1(__gm__ const Complex *dGm, __gm__ Complex *xGm, uint32_t myBatch)
{
    const Complex rhs = ReadComplex(xGm, myBatch);
    const Complex diag = ReadComplex(dGm, myBatch);
    Complex val = CgpsvDivide(rhs, diag);
    if (__builtin_expect(!CgpsvIsFinite(val), 0)) {
        val = CgpsvDivide<true>(rhs, diag);
    }
    WriteComplex(xGm, myBatch, val);
}

// Keep both product residuals and the TwoSum error until after subtracting from rhs.
__simt_callee__ inline float CgpsvSubtractProducts(float rhs, float a, float b, float c, float d)
{
    const float p = a * b;
    const float q = c * d;
    const float sum = p + q;
    const float qPart = sum - p;
    const float sumError = (p - (sum - qPart)) + (q - qPart);
    const float productError = fmaf(a, b, -p) + fmaf(c, d, -q);
    return (rhs - sum) - (sumError + productError);
}

__simt_callee__ inline Complex CgpsvFirstRowSlow(
    Complex rhs, Complex upper, Complex x1, Complex pivot)
{
    Complex value = CgpsvSubProduct(rhs, upper, x1);
    if (!CgpsvIsFinite(value) && CgpsvIsFinite(rhs) && CgpsvIsFinite(upper) && CgpsvIsFinite(x1)) {
        const float magnitude = CgpsvMagnitude(upper);
        // Scaling by 2^(-exponent-3) leaves room for both complex components; split across
        // CgpsvScaleDownPow2 so exponents in [124, 127] never wrap the biased exponent <= 0.
        const int32_t exponent = CgpsvUnbiasedExp(magnitude);
        const int32_t shift = (exponent > 0 ? exponent : 0) + 3;
        const Complex scaledUpper = CgpsvScaleDownPow2(upper, shift);
        const Complex scaledRhs = CgpsvScaleDownPow2(rhs, shift);
        value = {
            CgpsvSubtractProducts(scaledRhs.real, scaledUpper.real, x1.real, -scaledUpper.imag, x1.imag),
            CgpsvSubtractProducts(scaledRhs.imag, scaledUpper.real, x1.imag, scaledUpper.imag, x1.real)};
        pivot = CgpsvScaleDownPow2(pivot, shift);
    }
    return CgpsvDivide<true>(value, pivot);
}

// A two-row solve needs just one product. Normalize the upper coefficient only
// on overflow, keeping the scaled product below FLT_MAX even for a huge x1.
__simt_callee__ inline Complex CgpsvFirstRow(Complex rhs, Complex upper, Complex x1, Complex pivot)
{
    Complex val = CgpsvDivide(CgpsvSubProduct(rhs, upper, x1), pivot);
    if (__builtin_expect(!CgpsvIsFinite(val), 0)) {
        return CgpsvFirstRowSlow(rhs, upper, x1, pivot);
    }
    return val;
}

// m == 2: keep the rotated pair in registers instead of storing five workspace bands.
__simt_callee__ inline void
CgpsvSolveM2(__gm__ const Complex *dlGm, __gm__ const Complex *dGm,
             __gm__ const Complex *duGm, __gm__ Complex *xGm, int32_t rowStride, uint32_t myBatch)
{
    const int64_t idx1 = static_cast<int64_t>(rowStride) + myBatch;
    Complex dR0 = ReadComplex(dGm, myBatch), duR0 = ReadComplex(duGm, myBatch);
    Complex bR0 = ReadComplex(xGm, myBatch), bR1 = ReadComplex(xGm, idx1);
    Complex dlR1 = ReadComplex(dlGm, idx1), dR1 = ReadComplex(dGm, idx1);
    Complex unused{0.0f, 0.0f};
    CgpsvScaleEquation(dR0, duR0, bR0, unused, unused, unused);
    CgpsvScaleEquation(dlR1, dR1, bR1, unused, unused, unused);
    const CgpsvRotation g = CgpsvGivens(dR0, dlR1);
    CgpsvRotatePair(g.cos, g.sin, duR0, dR1, duR0, dR1);
    CgpsvRotatePair(g.cos, g.sin, bR0, bR1, bR0, bR1);
    Complex x1 = CgpsvDivide(bR1, dR1);
    if (__builtin_expect(!CgpsvIsFinite(x1), 0)) {
        x1 = CgpsvDivide<true>(bR1, dR1);
    }
    WriteComplex(xGm, idx1, x1);
    WriteComplex(xGm, myBatch, CgpsvFirstRow(bR0, duR0, x1, g.hyp));
}

// One row's state in the R-factor diagonal space: main diagonal (d), super-
// diagonals du'/dw'/d4'/d5', and the transformed RHS (b).
struct RowState {
    Complex d, du, dw, d4, d5, b;
};

// m >= 3 main forward loop: apply 2 Givens rotations per row (Step 1 / Step 2),
// accumulate R-factor diagonals (d', du', dw', d4', d5') into workspace.
__simt_callee__ inline void
CgpsvForwardMainLoop(__gm__ const Complex *dsGm, __gm__ const Complex *dlGm,
                     __gm__ const Complex *dGm, __gm__ const Complex *duGm,
                     __gm__ const Complex *dwGm, __gm__ Complex *xGm,
                     __gm__ Complex *wsD, __gm__ Complex *wsDU, __gm__ Complex *wsDW,
                     __gm__ Complex *wsD4, __gm__ Complex *wsD5,
                     int32_t m, int32_t rowStride, int32_t bc, uint32_t myBatch,
                     RowState &rP2, RowState &rP1)
{
    for (int32_t i = 2; i < m; i++) {
        int64_t idxI = (int64_t)i * rowStride + myBatch;
        Complex dsI = ReadComplex(dsGm, idxI), dlI = ReadComplex(dlGm, idxI), dI = ReadComplex(dGm, idxI);
        Complex duI = ReadComplex(duGm, idxI), dwI = ReadComplex(dwGm, idxI), bI = ReadComplex(xGm, idxI);
        CgpsvScaleEquation(dsI, dlI, dI, duI, dwI, bI);

        // Step 1: rotate rows (i-2) and i to eliminate ds[i]
        {
            const CgpsvRotation g = CgpsvGivens(rP2.d, dsI);
            CgpsvRotatePair(g.cos, g.sin, rP2.du, dlI, rP2.du, dlI);
            CgpsvRotatePair(g.cos, g.sin, rP2.dw, dI, rP2.dw, dI);
            CgpsvRotatePair(g.cos, g.sin, rP2.d4, duI, rP2.d4, duI);
            CgpsvRotatePair(g.cos, g.sin, rP2.d5, dwI, rP2.d5, dwI);
            CgpsvRotatePair(g.cos, g.sin, rP2.b, bI, rP2.b, bI);
            int64_t idxW = (int64_t)(i - 2) * bc + myBatch;
            WriteComplex(wsD, idxW, g.hyp);
            WriteComplex(wsDU, idxW, rP2.du); WriteComplex(wsDW, idxW, rP2.dw);
            WriteComplex(wsD4, idxW, rP2.d4); WriteComplex(wsD5, idxW, rP2.d5);
            WriteComplex(xGm, (int64_t)(i - 2) * rowStride + myBatch, rP2.b);
        }
        // Step 2: rotate rows (i-1) and i to eliminate dl[i]
        {
            const CgpsvRotation g = CgpsvGivens(rP1.d, dlI);
            rP2.d = g.hyp;
            CgpsvRotatePair(g.cos, g.sin, rP1.du, dI, rP2.du, rP1.d);
            CgpsvRotatePair(g.cos, g.sin, rP1.dw, duI, rP2.dw, rP1.du);
            CgpsvRotatePair(g.cos, g.sin, rP1.d4, dwI, rP2.d4, rP1.dw);
            // Column i+3 of row i-1 has no counterpart in row i.
            const Complex zero{0.0f, 0.0f};
            CgpsvRotatePair(g.cos, g.sin, rP1.d5, zero, rP2.d5, rP1.d4);
            rP1.d5 = zero;
            CgpsvRotatePair(g.cos, g.sin, rP1.b, bI, rP2.b, rP1.b);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-batch pentadiagonal QR/Givens solver for m >= 3.
// ---------------------------------------------------------------------------
__simt_callee__ inline void
CgpsvSolveM3(
    __gm__ const Complex *dsGm, __gm__ const Complex *dlGm,
    __gm__ const Complex *dGm, __gm__ const Complex *duGm, __gm__ const Complex *dwGm,
    __gm__ Complex *xGm, __gm__ Complex *wsD, __gm__ Complex *wsDU, __gm__ Complex *wsDW,
    __gm__ Complex *wsD4, __gm__ Complex *wsD5,
    int32_t m, int32_t rowStride, int32_t bc, uint32_t myBatch)
{
    // m >= 3: row 1 special (only Step 2, since ds[1] == 0)
    int64_t idx1 = (int64_t)rowStride + myBatch;
    Complex dR0 = ReadComplex(dGm, myBatch), duR0 = ReadComplex(duGm, myBatch);
    Complex dwR0 = ReadComplex(dwGm, myBatch), bR0 = ReadComplex(xGm, myBatch);
    Complex d4R0{0.0f, 0.0f}, d5R0{0.0f, 0.0f};
    Complex dlR1 = ReadComplex(dlGm, idx1), dR1 = ReadComplex(dGm, idx1);
    Complex duR1 = ReadComplex(duGm, idx1), dwR1 = ReadComplex(dwGm, idx1);
    Complex bR1 = ReadComplex(xGm, idx1);

    // Scale each equation before the rotations so that no rotated entry can overflow.
    Complex unused{0.0f, 0.0f};
    CgpsvScaleEquation(dR0, duR0, dwR0, bR0, unused, unused);
    CgpsvScaleEquation(dlR1, dR1, duR1, dwR1, bR1, unused);

    {
        const CgpsvRotation g = CgpsvGivens(dR0, dlR1);
        dR0 = g.hyp;
        CgpsvRotatePair(g.cos, g.sin, duR0, dR1, duR0, dR1);
        CgpsvRotatePair(g.cos, g.sin, dwR0, duR1, dwR0, duR1);
        d4R0 = {fmaf(g.sin.real, dwR1.real, -g.sin.imag * dwR1.imag),
                fmaf(g.sin.real, dwR1.imag, g.sin.imag * dwR1.real)};
        dwR1 = {g.cos * dwR1.real, g.cos * dwR1.imag};
        CgpsvRotatePair(g.cos, g.sin, bR0, bR1, bR0, bR1);
    }

    RowState rP2{dR0, duR0, dwR0, d4R0, d5R0, bR0};
    RowState rP1{dR1, duR1, dwR1, {0.0f, 0.0f}, {0.0f, 0.0f}, bR1};
    CgpsvForwardMainLoop(dsGm, dlGm, dGm, duGm, dwGm, xGm,
                         wsD, wsDU, wsDW, wsD4, wsD5, m, rowStride, bc, myBatch, rP2, rP1);

    int64_t idxM2 = (int64_t)(m - 2) * bc + myBatch, idxM1 = (int64_t)(m - 1) * bc + myBatch;
    WriteComplex(wsD, idxM2, rP2.d); WriteComplex(wsDU, idxM2, rP2.du); WriteComplex(wsDW, idxM2, rP2.dw);
    WriteComplex(xGm, (int64_t)(m - 2) * rowStride + myBatch, rP2.b);
    WriteComplex(wsD, idxM1, rP1.d); WriteComplex(wsDU, idxM1, rP1.du); WriteComplex(wsDW, idxM1, rP1.dw);
    WriteComplex(xGm, (int64_t)(m - 1) * rowStride + myBatch, rP1.b);
    WriteComplex(wsD4, idxM2, rP2.d4); WriteComplex(wsD5, idxM2, rP2.d5);
    WriteComplex(wsD4, idxM1, rP1.d4); WriteComplex(wsD5, idxM1, rP1.d5);

    CgpsvBackwardSub(wsD, wsDU, wsDW, wsD4, wsD5, xGm, m, bc, rowStride, myBatch);
}

// ---------------------------------------------------------------------------
// Dispatch m == 1, m == 2, and m >= 3 on the scalar launcher so each SIMT
// entry stays leaf-only (accurate per-thread stack metadata) with minimal
// register spill pressure on the hot m >= 3 path.
// ---------------------------------------------------------------------------
__simt_vf__ __aicore__ __launch_bounds__(kCgpsvBatchPerBlock) inline void
CgpsvSimtComputeM1(
    __gm__ Complex *dGm,
    __gm__ Complex *xGm,
    int32_t batchCount, int32_t batchBase, int32_t gridStrideInBatches)
{
    dGm += batchBase;
    xGm += batchBase;

    for (uint32_t myBatch = blockIdx.x * kCgpsvBatchPerBlock + threadIdx.x;
         myBatch < static_cast<uint32_t>(batchCount);
         myBatch += static_cast<uint32_t>(gridStrideInBatches)) {
        CgpsvSolveM1(dGm, xGm, myBatch);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kCgpsvBatchPerBlock) inline void
CgpsvSimtComputeM2(
    __gm__ Complex *dlGm,
    __gm__ Complex *dGm,
    __gm__ Complex *duGm,
    __gm__ Complex *xGm,
    int32_t batchCount, int32_t rowStride, int32_t batchBase, int32_t gridStrideInBatches)
{
    dlGm += batchBase;
    dGm += batchBase;
    duGm += batchBase;
    xGm += batchBase;

    for (uint32_t myBatch = blockIdx.x * kCgpsvBatchPerBlock + threadIdx.x;
         myBatch < static_cast<uint32_t>(batchCount);
         myBatch += static_cast<uint32_t>(gridStrideInBatches)) {
        CgpsvSolveM2(dlGm, dGm, duGm, xGm, rowStride, myBatch);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kCgpsvBatchPerBlock) inline void
CgpsvSimtComputeM3(
    __gm__ Complex *dsGm,
    __gm__ Complex *dlGm,
    __gm__ Complex *dGm,
    __gm__ Complex *duGm,
    __gm__ Complex *dwGm,
    __gm__ Complex *xGm,
    __gm__ Complex *wsGm,
    int32_t m, int32_t batchCount, int32_t rowStride, int32_t batchBase,
    int32_t gridStrideInBatches, int64_t wsStride)
{
    // Element (i, b) of this launch's batches lives at i * rowStride + batchBase + b.
    dsGm += batchBase; dlGm += batchBase; dGm += batchBase; duGm += batchBase; dwGm += batchBase;
    xGm += batchBase;

    __gm__ Complex *wsD  = wsGm;
    __gm__ Complex *wsDU = wsGm + wsStride;
    __gm__ Complex *wsDW = wsGm + 2 * wsStride;
    __gm__ Complex *wsD4 = wsGm + 3 * wsStride;
    __gm__ Complex *wsD5 = wsGm + 4 * wsStride;

    for (uint32_t myBatch = blockIdx.x * kCgpsvBatchPerBlock + threadIdx.x;
         myBatch < static_cast<uint32_t>(batchCount);
         myBatch += static_cast<uint32_t>(gridStrideInBatches)) {
        CgpsvSolveM3(dsGm, dlGm, dGm, duGm, dwGm, xGm,
                     wsD, wsDU, wsDW, wsD4, wsD5, m, rowStride, batchCount, myBatch);
    }
}

// ---------------------------------------------------------------------------
class CgpsvInterleavedBatchSimtLauncher {
public:
    __aicore__ inline void Init(
        GM_ADDR ds, GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR dw, GM_ADDR x,
        GM_ADDR workspace,
        int32_t m, int32_t batchCount, int32_t rowStride, int32_t batchBase,
        int32_t numBlocks, int64_t wsStride)
    {
        ds_ = reinterpret_cast<__gm__ Complex *>(ds);
        dl_ = reinterpret_cast<__gm__ Complex *>(dl);
        d_  = reinterpret_cast<__gm__ Complex *>(d);
        du_ = reinterpret_cast<__gm__ Complex *>(du);
        dw_ = reinterpret_cast<__gm__ Complex *>(dw);
        x_  = reinterpret_cast<__gm__ Complex *>(x);
        ws_ = reinterpret_cast<__gm__ Complex *>(workspace);
        m_ = m;
        batchCount_ = batchCount;
        rowStride_ = rowStride;
        batchBase_ = batchBase;
        gridStrideInBatches_ = static_cast<int32_t>(
            static_cast<uint32_t>(numBlocks) * kCgpsvBatchPerBlock);
        wsStride_ = wsStride;
    }

    __aicore__ inline void Process()
    {
        if (m_ == 1) {
            asc_vf_call<CgpsvSimtComputeM1>(dim3{kCgpsvBatchPerBlock},
                d_, x_, batchCount_, batchBase_, gridStrideInBatches_);
        } else if (m_ == 2) {
            asc_vf_call<CgpsvSimtComputeM2>(dim3{kCgpsvBatchPerBlock},
                dl_, d_, du_, x_, batchCount_, rowStride_, batchBase_, gridStrideInBatches_);
        } else {
            asc_vf_call<CgpsvSimtComputeM3>(dim3{kCgpsvBatchPerBlock},
                ds_, dl_, d_, du_, dw_, x_, ws_, m_, batchCount_, rowStride_, batchBase_,
                gridStrideInBatches_, wsStride_);
        }
    }

private:
    __gm__ Complex *ds_{nullptr};
    __gm__ Complex *dl_{nullptr};
    __gm__ Complex *d_{nullptr};
    __gm__ Complex *du_{nullptr};
    __gm__ Complex *dw_{nullptr};
    __gm__ Complex *x_{nullptr};
    __gm__ Complex *ws_{nullptr};
    int32_t m_{0};
    int32_t batchCount_{0};
    int32_t rowStride_{0};
    int32_t batchBase_{0};
    int32_t gridStrideInBatches_{0};
    int64_t wsStride_{0};
};

} // namespace

// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void cgpsv_interleaved_batch_kernel(
    GM_ADDR ds, GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR dw, GM_ADDR x,
    GM_ADDR workspace,
    const CgpsvInterleavedBatchTilingData tiling, int32_t numBlocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CgpsvInterleavedBatchSimtLauncher launcher;
    launcher.Init(ds, dl, d, du, dw, x, workspace,
                  tiling.m, tiling.batchCount, tiling.rowStride, tiling.batchBase,
                  numBlocks, tiling.wsStride);
    launcher.Process();
}

// ---------------------------------------------------------------------------
// Host-callable launcher. Signature matches the forward declaration in
// cgpsv_interleaved_batch_kernel.h.
// ---------------------------------------------------------------------------
void cgpsv_interleaved_batch_kernel_do(GM_ADDR ds, GM_ADDR dl, GM_ADDR d,
                                       GM_ADDR du, GM_ADDR dw, GM_ADDR x,
                                       GM_ADDR workspace,
                                       const CgpsvInterleavedBatchTilingData &tiling,
                                       uint32_t numBlocks, void *stream) {
    cgpsv_interleaved_batch_kernel<<<numBlocks, nullptr, stream>>>(
        ds, dl, d, du, dw, x, workspace, tiling, static_cast<int32_t>(numBlocks));
}
