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
 * \file cgtsv_interleaved_batch_complex.h
 * \brief aclsparseCgtsvInterleavedBatch 的 complex64 标量运算与 GM 读写（GM 路径与 UB 路径共用）。
 *
 * 0x1p-60f ~ 0x1p+60f 是"直接成形 |z|^2 不溢出/不下溢"的安全窗口；窗口外回退 Smith
 * 分情况缩放（复数除法）或缩放求模。
 */

#ifndef CGTSV_INTERLEAVED_BATCH_COMPLEX_H_
#define CGTSV_INTERLEAVED_BATCH_COMPLEX_H_

#include <limits>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

namespace cgtsv_interleaved_batch {
namespace detail {

struct Complex {
    float real;
    float imag;
};
static_assert(sizeof(Complex) == 8, "complex64 layout");

union ComplexBits {
    uint64_t bits;
    Complex value;
};

union FloatBits {
    uint32_t bits;
    float value;
};

__simt_callee__ inline float NonzeroReciprocal(float value)
{
    if (value == 0.0f) {
        return 0.0f;
    }
    return 1.0f / value;
}

// One system per thread: the row stride is batchCount, adjacent GM threads access adjacent scratch elements.
struct System {
    const __gm__ Complex *dl;
    const __gm__ Complex *d;
    const __gm__ Complex *du;
    __gm__ Complex *x;
    __gm__ Complex *scratch;
    int64_t step;
    int32_t m;
    int64_t scratchStride = 1;
};

__simt_callee__ inline Complex LoadComplex(const __gm__ Complex *values, int64_t index)
{
    ComplexBits v;
    v.bits = *(reinterpret_cast<const __gm__ uint64_t *>(values) + index);
    return v.value;
}

__simt_callee__ inline void StoreComplex(__gm__ Complex *values, int64_t index, Complex value)
{
    ComplexBits v;
    v.value = value;
    *(reinterpret_cast<__gm__ uint64_t *>(values) + index) = v.bits;
}

__simt_callee__ inline Complex Add(Complex a, Complex b)
{
    return Complex{a.real + b.real, a.imag + b.imag};
}

__simt_callee__ inline Complex Sub(Complex a, Complex b)
{
    return Complex{a.real - b.real, a.imag - b.imag};
}

__simt_callee__ inline Complex Mul(Complex a, Complex b)
{
    return Complex{fmaf(a.real, b.real, -(a.imag * b.imag)), fmaf(a.real, b.imag, a.imag * b.real)};
}

__simt_callee__ inline Complex Scale(float factor, Complex z)
{
    return Complex{factor * z.real, factor * z.imag};
}

__simt_callee__ inline Complex Conj(Complex z)
{
    return Complex{z.real, -z.imag};
}

// Quotient with an explicit IEEE classification for a zero denominator.
__simt_callee__ inline float DivideComponent(float numerator, float denominator)
{
    float quotient = 0.0f;
    if (denominator != 0.0f) {
        quotient = numerator / denominator;
    } else if (numerator == 0.0f || isnan(numerator)) {
        quotient = std::numeric_limits<float>::quiet_NaN();
    } else {
        // Built from the bit pattern: a select between +Inf and -Inf lowers to an unsupported copysign.
        const bool negative = static_cast<bool>(__builtin_signbit(numerator)) !=
            static_cast<bool>(__builtin_signbit(denominator));
        FloatBits infinity;
        infinity.bits = negative ? 0xff800000u : 0x7f800000u;
        quotient = infinity.value;
    }
    return quotient;
}

// Smith complex division: case-based scaling keeps the intermediate products in range.
__simt_callee__ inline Complex DivideUnscaled(Complex a, Complex b)
{
    Complex quotient{0.0f, 0.0f};
    if (b.imag == 0.0f && isfinite(a.real) && isfinite(a.imag)) {
        quotient = Complex{DivideComponent(a.real, b.real), DivideComponent(a.imag, b.real)};
    } else if (b.real == 0.0f && isfinite(a.real) && isfinite(a.imag)) {
        quotient = Complex{DivideComponent(a.imag, b.imag), DivideComponent(-a.real, b.imag)};
    } else if (fabsf(b.real) >= fabsf(b.imag)) {
        const float ratio = DivideComponent(b.imag, b.real);
        const float denominator = fmaf(b.imag, ratio, b.real);
        quotient = Complex{DivideComponent(fmaf(a.imag, ratio, a.real), denominator),
            DivideComponent(fmaf(-a.real, ratio, a.imag), denominator)};
    } else {
        const float ratio = DivideComponent(b.real, b.imag);
        const float denominator = fmaf(b.real, ratio, b.imag);
        quotient = Complex{DivideComponent(fmaf(a.real, ratio, a.imag), denominator),
            DivideComponent(fmaf(a.imag, ratio, -a.real), denominator)};
    }
    return quotient;
}

// Smith ratios avoid squaring the divisor. Power-of-two scaling keeps large
// divisor sums and their reciprocals normal; a large numerator is halved separately.
__simt_callee__ inline Complex Divide(Complex a, Complex b)
{
    const float divisorScale = fmaxf(fabsf(b.real), fabsf(b.imag));
    const float largest = fmaxf(fmaxf(fabsf(a.real), fabsf(a.imag)), divisorScale);
    bool restoreNumerator = false;
    if ((largest > 0x1p+126f || divisorScale > 0x1p+120f) && isfinite(a.real) && isfinite(a.imag) &&
        isfinite(b.real) && isfinite(b.imag)) {
        if (divisorScale > 0x1p+120f) {
            a = Scale(0x1p-8f, a);
            b = Scale(0x1p-8f, b);
        } else {
            // Do not halve a tiny divisor into zero; restore only the quotient.
            a = Scale(0.5f, a);
            restoreNumerator = true;
        }
    }
    const Complex quotient = DivideUnscaled(a, b);
    return restoreNumerator ? Scale(2.0f, quotient) : quotient;
}

// 1/z. Inside the safe window |z|^2 is formed directly; the guard proves the
// divisor non-zero (|z| >= 2^-60). Outside it 1/z goes through Smith scaling.
__simt_callee__ inline Complex Reciprocal(Complex z)
{
    const float square = fmaf(z.real, z.real, z.imag * z.imag);
    const bool safe = square >= 0x1p-120f && square <= 0x1p+120f;
    Complex value{0.0f, 0.0f};
    if (safe) {
        const float inverse = NonzeroReciprocal(square);
        value = Complex{z.real * inverse, -z.imag * inverse};
    } else {
        value = DivideUnscaled(Complex{1.0f, 0.0f}, z);
    }
    return value;
}

// Modulus. Inside the safe window the sum of squares is formed directly; the
// scaled path covers values whose square would over- or underflow.
__simt_callee__ inline float Modulus(Complex z)
{
    const float square = fmaf(z.real, z.real, z.imag * z.imag);
    const bool safe = square >= 0x1p-120f && square <= 0x1p+120f;
    float value = 0.0f;
    if (safe) {
        value = __sqrtf(square);
    } else {
        value = hypotf(z.real, z.imag);
    }
    return value;
}
// Keep the actual pivot in scratch. Even for finite solutions its reciprocal
// may be subnormal and flush to zero before the multiplication.
__simt_callee__ __attribute__((noinline)) inline Complex DivideOutsideWindow(Complex a, Complex b)
{
    if ((b.real == 0.0f && b.imag == 0.0f) || !isfinite(b.real) || !isfinite(b.imag) ||
        !isfinite(a.real) || !isfinite(a.imag)) {
        return Mul(a, Reciprocal(b));
    }
    return Divide(a, b);
}

__simt_callee__ inline bool TryReciprocal(Complex q, Complex &reciprocal)
{
    const float square = fmaf(q.real, q.real, q.imag * q.imag);
    FloatBits norm;
    norm.value = square;
    // Nonnegative FP32 bits are ordered. Include both endpoints of [2^-120, 2^120].
    if (norm.bits < 0x03800000u || norm.bits > 0x7b800000u) {
        return false;
    }
    const float inv = NonzeroReciprocal(square);
    reciprocal = Complex{q.real * inv, -q.imag * inv};
    return true;
}

__simt_callee__ inline Complex ApplyPivot(Complex a, Complex b)
{
    Complex reciprocal;
    return TryReciprocal(b, reciprocal) ? Mul(a, reciprocal) : DivideOutsideWindow(a, b);
}

__simt_callee__ inline bool CanReduce(float value, float minimum)
{
    return value == 0.0f || (isfinite(value) && fabsf(value) >= minimum);
}

__simt_callee__ inline bool CanReduce(Complex value, float minimum)
{
    return CanReduce(value.real, minimum) && CanReduce(value.imag, minimum);
}

// Keep a tiny rotation cosine in the normal range.
__simt_callee__ inline void BalanceRow(Complex a, Complex &low, Complex &d, Complex &u, Complex &rhs)
{
    const float scaleA = fmaxf(fabsf(a.real), fabsf(a.imag));
    const float scaleLow = fmaxf(fabsf(low.real), fabsf(low.imag));
    constexpr float minBeforeShift = 0x1p-118f; // 2^-126 / 2^-8
    if (scaleA > 0.0f && scaleLow > 0x1p+120f && scaleA < scaleLow * 0x1p-125f &&
        CanReduce(low, minBeforeShift) && CanReduce(d, minBeforeShift) &&
        CanReduce(u, minBeforeShift) && CanReduce(rhs, minBeforeShift)) {
        low = Scale(0x1p-8f, low);
        d = Scale(0x1p-8f, d);
        u = Scale(0x1p-8f, u);
        rhs = Scale(0x1p-8f, rhs);
    }
}

// One row of the four interleaved inputs, and its 8-byte-per-complex GM load.
struct Row {
    Complex dl;
    Complex d;
    Complex du;
    Complex x;
};

__simt_callee__ inline bool HasHeadroom(Complex z)
{
    return fabsf(z.real) <= 0x1p+111f && fabsf(z.imag) <= 0x1p+111f;
}

// The pivot row stays intact. Raise the eliminated equation together so that
// both the multiplier and the resulting diagonal can survive flush-to-zero.
__simt_callee__ inline void BalanceEliminatedRow(Complex pivot, Row &other)
{
    const float largest = fmaxf(fabsf(pivot.real), fabsf(pivot.imag));
    const float small = fmaxf(fabsf(other.dl.real), fabsf(other.dl.imag));
    if (largest > 0x1p+120f && isfinite(largest) && small > 0.0f && small < largest * 0x1p-125f &&
        HasHeadroom(other.d) && HasHeadroom(other.du) && HasHeadroom(other.x)) {
        other.dl = Scale(0x1p+16f, other.dl);
        other.d = Scale(0x1p+16f, other.d);
        other.du = Scale(0x1p+16f, other.du);
        other.x = Scale(0x1p+16f, other.x);
    }
}

// Fuse the common range check while preserving the rounded-modulus tie rule.
__simt_callee__ inline bool SwapPivot(Complex low, Complex a, float &square)
{
    const float dl = fmaf(low.real, low.real, low.imag * low.imag);
    const float da = fmaf(a.real, a.real, a.imag * a.imag);
    // When the sum is in range, the larger magnitude is normal. If the
    // smaller square underflows, it cannot affect the pivot decision.
    const float sum = da + dl;
    const bool safe = sum >= 0x1p-110f && sum <= 0x1p+120f;
    const bool swap = safe ? __sqrtf(dl) > __sqrtf(da) : Modulus(low) > Modulus(a);
    square = swap ? dl : da;
    return swap;
}

// Cache reciprocals until the first exceptional pivot. Keep the remaining
// pivots for direct division, including the last row.
__simt_callee__ inline Complex LuFactor(Row &other, Complex &pivot, float square, int32_t row, int32_t &split)
{
    if (square >= 0x1p-120f && square <= 0x1p+120f) {
        const float inv = NonzeroReciprocal(square);
        const Complex reciprocal{pivot.real * inv, -pivot.imag * inv};
        if (row < split) {
            pivot = reciprocal;
        }
        return Mul(other.dl, reciprocal);
    }
    if (row < split) {
        split = row;
    }
    BalanceEliminatedRow(pivot, other);
    return DivideOutsideWindow(other.dl, pivot);
}

template <bool Mixed>
__simt_callee__ inline Complex BackDivide(int32_t row, int32_t split, Complex a, Complex cached)
{
    if (Mixed && row >= split) {
        return ApplyPivot(a, cached);
    }
    return Mul(a, cached);
}

struct Givens {
    float cosine;
    Complex sine;
    Complex pivot;
    bool reduce = false;
};

// Scale only the rotation axes. An unrelated large upper band or RHS must not
// erase a small, useful pivot (or RHS) by rescaling the whole equation.
__simt_callee__ __attribute__((noinline)) inline Givens ScaledGivens(Complex a, Complex low, bool reduce)
{
    const float scaleA = fmaxf(fabsf(a.real), fabsf(a.imag));
    const float scaleLow = fmaxf(fabsf(low.real), fabsf(low.imag));
    const float scale = fmaxf(scaleA, scaleLow);
    if (scale > 0x1p+120f && isfinite(a.real) && isfinite(a.imag) &&
        isfinite(low.real) && isfinite(low.imag)) {
        Complex alpha{1.0f, 0.0f};
        if (scaleA > 0.0f) {
            const float reduceA = scaleA > 0x1p+120f ? 0x1p-64f : 1.0f;
            const float divisorA = scaleA * reduceA;
            const Complex unitA{(a.real * reduceA) / divisorA, (a.imag * reduceA) / divisorA};
            alpha = Scale(1.0f / Modulus(unitA), unitA);
        }
        const float divisor = scale * 0x1p-64f;
        const Complex scaledA{(a.real * 0x1p-64f) / divisor, (a.imag * 0x1p-64f) / divisor};
        const Complex scaledLow{(low.real * 0x1p-64f) / divisor, (low.imag * 0x1p-64f) / divisor};
        const float na = Modulus(scaledA);
        const float norm = Modulus(Complex{na, Modulus(scaledLow)});
        const float inverse = NonzeroReciprocal(norm);
        const Complex unitPivot = Scale(norm, alpha);
        // A tiny upper band must not veto scaling an otherwise unrepresentable pivot.
        const float component = fmaxf(fabsf(unitPivot.real), fabsf(unitPivot.imag));
        reduce = reduce || component * (scale * 0.25f) > std::numeric_limits<float>::max() * 0.25f;
        return Givens{na * inverse, Scale(inverse, Mul(alpha, Conj(scaledLow))),
            Scale(reduce ? 0.25f * scale : scale, unitPivot), reduce};
    }
    const float na = Modulus(a);
    const float norm = Modulus(Complex{na, Modulus(low)});
    const bool nonzero = norm > 0.0f;
    const float inverse = nonzero ? 1.0f / norm : 0.0f;
    Complex alpha{1.0f, 0.0f};
    if (na > 0.0f) {
        alpha = Scale(1.0f / na, a);
    }
    return Givens{nonzero ? na * inverse : 1.0f, Scale(inverse, Mul(alpha, Conj(low))), Scale(norm, alpha)};
}

__simt_callee__ inline Givens MakeGivens(Complex a, Complex low, Complex &d, Complex &u, Complex &rhs,
                                          Complex &r1, Complex &r2, Complex &bb)
{
    const float da = fmaf(a.real, a.real, a.imag * a.imag);
    const float dl = fmaf(low.real, low.real, low.imag * low.imag);
    if (da >= 0x1p-100f && da + dl <= 0x1p+120f) {
        const float na = __sqrtf(da);
        const float norm = __sqrtf(da + dl);
        const float inv = NonzeroReciprocal(norm);
        const Complex alpha = Scale(NonzeroReciprocal(na), a);
        return Givens{na * inv, Scale(inv, Mul(alpha, Conj(low))), Scale(norm, alpha)};
    }
    BalanceRow(a, low, d, u, rhs);
    // A finite column can have a norm above FLT_MAX. Reduce both equations
    // before rotating so the pivot and RHS stay in the same representable range.
    const float peak = fmaxf(fmaxf(fabsf(a.real), fabsf(a.imag)), fmaxf(fabsf(low.real), fabsf(low.imag)));
    constexpr float minBeforeShift = 0x1p-124f; // 2^-126 / 0.25
    bool reduce = peak > 0x1p+126f && CanReduce(a, minBeforeShift) && CanReduce(low, minBeforeShift) &&
        CanReduce(d, minBeforeShift) && CanReduce(u, minBeforeShift) && CanReduce(rhs, minBeforeShift) &&
        CanReduce(r1, minBeforeShift) && CanReduce(r2, minBeforeShift) && CanReduce(bb, minBeforeShift);
    // A common binary scale leaves the rotation coefficients unchanged.
    const Givens rotation = ScaledGivens(a, low, reduce);
    if (rotation.reduce) {
        d = Scale(0.25f, d);
        u = Scale(0.25f, u);
        rhs = Scale(0.25f, rhs);
        r1 = Scale(0.25f, r1);
        r2 = Scale(0.25f, r2);
        bb = Scale(0.25f, bb);
    }
    return rotation;
}

__simt_callee__ inline Row LoadRow(const System &sys, int64_t index)
{
    Row row;
    row.dl = LoadComplex(sys.dl, index);
    row.d = LoadComplex(sys.d, index);
    row.du = LoadComplex(sys.du, index);
    row.x = LoadComplex(sys.x, index);
    return row;
}

}  // namespace detail
}  // namespace cgtsv_interleaved_batch

#endif  // CGTSV_INTERLEAVED_BATCH_COMPLEX_H_
