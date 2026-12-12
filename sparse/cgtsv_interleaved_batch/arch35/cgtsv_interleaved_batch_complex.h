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

// One system per thread: the row stride is batchCount, the scratch slot holds kArrays * m values.
struct System {
    const __gm__ Complex *dl;
    const __gm__ Complex *d;
    const __gm__ Complex *du;
    __gm__ Complex *x;
    __gm__ Complex *scratch;
    int64_t step;
    int32_t m;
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
__simt_callee__ inline Complex Divide(Complex a, Complex b)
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

// |z|^2 is formed directly inside the safe window; outside it 1/z goes through Smith scaling.
// 1/z. Inside the safe window |z|^2 is formed directly; the guard proves the
// divisor non-zero (|z| >= 2^-60). Outside it 1/z goes through Smith scaling.
__simt_callee__ inline Complex Reciprocal(Complex z)
{
    const float scale = fmaxf(fabsf(z.real), fabsf(z.imag));
    const bool safe = scale >= 0x1p-60f && scale <= 0x1p+60f;
    Complex value{0.0f, 0.0f};
    if (safe) {
        const float inverse = 1.0f / fmaf(z.real, z.real, z.imag * z.imag);
        value = Complex{z.real * inverse, -z.imag * inverse};
    } else {
        value = Divide(Complex{1.0f, 0.0f}, z);
    }
    return value;
}

// Modulus. Inside the safe window the sum of squares is formed directly; the
// scaled path covers values whose square would over- or underflow.
__simt_callee__ inline float Modulus(Complex z)
{
    const float scale = fmaxf(fabsf(z.real), fabsf(z.imag));
    const bool safe = scale >= 0x1p-60f && scale <= 0x1p+60f;
    float value = 0.0f;
    if (safe) {
        value = __sqrtf(fmaf(z.real, z.real, z.imag * z.imag));
    } else {
        value = hypotf(z.real, z.imag);
    }
    return value;
}
// One row of the four interleaved inputs, and its 8-byte-per-complex GM load.
struct Row {
    Complex dl;
    Complex d;
    Complex du;
    Complex x;
};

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
