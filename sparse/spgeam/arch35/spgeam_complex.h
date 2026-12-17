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
#ifndef SPGEAM_COMPLEX_H
#define SPGEAM_COMPLEX_H

// Four finite FP32 products occupy bits -298 through 257. The signed
// accumulator retains all exponent tiers until cancellation and one rounding.
constexpr int SPGEAM_SUM_WORDS = 18;

constexpr uint32_t SPGEAM_FP32_SIGN_MASK = 0x80000000U;
constexpr uint32_t SPGEAM_FP32_MAGNITUDE_MASK = 0x7fffffffU;
constexpr uint32_t SPGEAM_FP32_INFINITY_BITS = 0x7f800000U;
constexpr uint32_t SPGEAM_FP32_FRACTION_MASK = 0x007fffffU;
constexpr uint32_t SPGEAM_FP32_HIDDEN_BIT = 0x00800000U;
constexpr uint32_t SPGEAM_FP32_MANTISSA_CARRY = 0x01000000U;
constexpr int SPGEAM_FP32_FRACTION_BITS = 23;
constexpr int SPGEAM_FP32_SIGN_SHIFT = 31;
constexpr int SPGEAM_FP32_EXPONENT_MASK = 255;
constexpr int SPGEAM_FP32_EXPONENT_BIAS = 127;
constexpr int SPGEAM_WORD_BITS = 32;
constexpr int SPGEAM_WIDE_WORD_BITS = 64;
constexpr int SPGEAM_SUM_EXPONENT_BIAS = 298;
constexpr int SPGEAM_SUBNORMAL_SHIFT = 149;
constexpr int SPGEAM_PRODUCT_EXPONENT_BIAS = 150;
constexpr int SPGEAM_NORMAL_ROUND_TOP = 172;

__simt_callee__ inline void SpGeamAddWord(uint32_t *sum, uint32_t value, int index, bool negative)
{
    while (value != 0 && index < SPGEAM_SUM_WORDS) {
        const uint32_t old = sum[index];
        sum[index++] = negative ? old - value : old + value;
        value = negative ? static_cast<uint32_t>(old < value) : static_cast<uint32_t>(sum[index - 1] < old);
    }
}

__simt_callee__ inline void SpGeamAddProduct(uint32_t *sum, float a, float b)
{
    uint32_t x;
    uint32_t y;
    __builtin_memcpy(&x, &a, sizeof(x));
    __builtin_memcpy(&y, &b, sizeof(y));
    const int ex = static_cast<int>((x >> SPGEAM_FP32_FRACTION_BITS) & SPGEAM_FP32_EXPONENT_MASK);
    const int ey = static_cast<int>((y >> SPGEAM_FP32_FRACTION_BITS) & SPGEAM_FP32_EXPONENT_MASK);
    const uint64_t mx = (x & SPGEAM_FP32_FRACTION_MASK) | (ex == 0 ? 0 : SPGEAM_FP32_HIDDEN_BIT);
    const uint64_t my = (y & SPGEAM_FP32_FRACTION_MASK) | (ey == 0 ? 0 : SPGEAM_FP32_HIDDEN_BIT);
    const uint64_t product = mx * my;
    const int bit = (ex == 0 ? -SPGEAM_SUBNORMAL_SHIFT : ex - SPGEAM_PRODUCT_EXPONENT_BIAS) +
        (ey == 0 ? -SPGEAM_SUBNORMAL_SHIFT : ey - SPGEAM_PRODUCT_EXPONENT_BIAS) + SPGEAM_SUM_EXPONENT_BIAS;
    const int offset = bit % SPGEAM_WORD_BITS;
    const int index = bit / SPGEAM_WORD_BITS;
    const bool negative = ((x ^ y) >> SPGEAM_FP32_SIGN_SHIFT) != 0;
    SpGeamAddWord(sum, static_cast<uint32_t>(product << offset), index, negative);
    SpGeamAddWord(sum, static_cast<uint32_t>(product >> (SPGEAM_WORD_BITS - offset)), index + 1, negative);
    if (offset != 0) {
        SpGeamAddWord(sum, static_cast<uint32_t>(product >> (SPGEAM_WIDE_WORD_BITS - offset)), index + 2, negative);
    }
}

__simt_callee__ inline float SpGeamRoundSum(uint32_t *sum)
{
    const bool negative = (sum[SPGEAM_SUM_WORDS - 1] >> SPGEAM_FP32_SIGN_SHIFT) != 0;
    if (negative) {
        uint64_t carry = 1;
        for (int i = 0; i < SPGEAM_SUM_WORDS; ++i) {
            carry += static_cast<uint32_t>(~sum[i]);
            sum[i] = static_cast<uint32_t>(carry);
            carry >>= SPGEAM_WORD_BITS;
        }
    }
    int topWord = SPGEAM_SUM_WORDS - 1;
    while (topWord >= 0 && sum[topWord] == 0) {
        --topWord;
    }
    if (topWord < 0) {
        return 0.0f;
    }
    const int top = topWord * SPGEAM_WORD_BITS + SPGEAM_FP32_SIGN_SHIFT - static_cast<int>(__builtin_clz(sum[topWord]));
    const int shift = top > SPGEAM_NORMAL_ROUND_TOP ? top - SPGEAM_FP32_FRACTION_BITS : SPGEAM_SUBNORMAL_SHIFT;
    const int word = shift / SPGEAM_WORD_BITS;
    const int offset = shift % SPGEAM_WORD_BITS;
    uint32_t mantissa = sum[word] >> offset;
    if (offset != 0 && word + 1 < SPGEAM_SUM_WORDS) {
        mantissa |= sum[word + 1] << (SPGEAM_WORD_BITS - offset);
    }
    const int roundBit = shift - 1;
    bool sticky = (sum[roundBit / SPGEAM_WORD_BITS] & ((1U << (roundBit % SPGEAM_WORD_BITS)) - 1)) != 0;
    for (int i = 0; i < roundBit / SPGEAM_WORD_BITS; ++i) {
        sticky |= sum[i] != 0;
    }
    const bool round = ((sum[roundBit / SPGEAM_WORD_BITS] >> (roundBit % SPGEAM_WORD_BITS)) & 1U) != 0;
    mantissa += static_cast<uint32_t>(round && (sticky || (mantissa & 1U)));
    int exponent = top - SPGEAM_SUM_EXPONENT_BIAS + SPGEAM_FP32_EXPONENT_BIAS;
    if (mantissa >= SPGEAM_FP32_MANTISSA_CARRY) {
        mantissa >>= 1;
        ++exponent;
    }
    uint32_t bits = exponent <= 0 ? mantissa :
        exponent >= SPGEAM_FP32_EXPONENT_MASK ? SPGEAM_FP32_INFINITY_BITS :
            (static_cast<uint32_t>(exponent) << SPGEAM_FP32_FRACTION_BITS) | (mantissa & SPGEAM_FP32_FRACTION_MASK);
    bits |= static_cast<uint32_t>(negative) << SPGEAM_FP32_SIGN_SHIFT;
    float result;
    __builtin_memcpy(&result, &bits, sizeof(result));
    return result;
}

__simt_callee__ __attribute__((noinline)) inline float SpGeamRecoverComponent(
    float original, float a, float x, float b, float y, float c, float z, float d, float w)
{
    if (!isfinite(a) || !isfinite(x) || !isfinite(b) || !isfinite(y) ||
        !isfinite(c) || !isfinite(z) || !isfinite(d) || !isfinite(w)) {
        return original;
    }
    uint32_t sum[SPGEAM_SUM_WORDS] = {};
    SpGeamAddProduct(sum, a, x);
    SpGeamAddProduct(sum, b, y);
    SpGeamAddProduct(sum, c, z);
    SpGeamAddProduct(sum, d, w);
    return SpGeamRoundSum(sum);
}

__simt_callee__ inline uint32_t SpGeamFloatBits(float value)
{
    uint32_t bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    return bits;
}

__simt_callee__ inline bool SpGeamMatchingBits(float a, float b, bool opposite)
{
    const uint32_t x = SpGeamFloatBits(a);
    const uint32_t y = SpGeamFloatBits(b);
    return x == (y ^ (opposite ? SPGEAM_FP32_SIGN_MASK : 0)) || ((x | y) & SPGEAM_FP32_MAGNITUDE_MASK) == 0;
}

// For finite FP32, a bit gap of at most one exponent step implies the
// operands have the same sign and, for normal operands, are within 2x.
__simt_callee__ __attribute__((always_inline)) inline bool SpGeamRecoverRealDifference(
    float factor, float lhs, float rhs, float &out)
{
    const uint32_t gap = SpGeamFloatBits(lhs) - SpGeamFloatBits(rhs);
    if (gap + SPGEAM_FP32_HIDDEN_BIT > 2U * SPGEAM_FP32_HIDDEN_BIT) {
        return false;
    }
    out = factor * (lhs - rhs);
    return true;
}

__simt_callee__ inline float SpGeamRecoverOppositePair(float original, float factor, float x, float y)
{
    float result;
    if (SpGeamRecoverRealDifference(factor, x, y, result)) {
        return result;
    }
    return SpGeamRecoverComponent(original, factor, x, -factor, y, 0, 0, 0, 0);
}

__simt_callee__ inline bool SpGeamRecoverSymmetric(
    float ar, float ai, float ax, float ay, float br, float bi, float bx, float by, float &re, float &im)
{
    if (!SpGeamMatchingBits(ar, br, true) || !SpGeamMatchingBits(ai, bi, true) ||
        !isfinite(ar) || !isfinite(ai) || !isfinite(ax) || !isfinite(ay) || !isfinite(bx) || !isfinite(by)) {
        return false;
    }
    const bool equalValues = SpGeamMatchingBits(ax, bx, false) && SpGeamMatchingBits(ay, by, false);
    if (!equalValues && (SpGeamFloatBits(ai) & SPGEAM_FP32_MAGNITUDE_MASK) != 0) {
        return false;
    }
    if (!isfinite(re)) {
        re = equalValues ? 0.0f : SpGeamRecoverOppositePair(re, ar, ax, bx);
    }
    if (!isfinite(im)) {
        im = equalValues ? 0.0f : SpGeamRecoverOppositePair(im, ar, ay, by);
    }
    return true;
}

__simt_callee__ inline bool SpGeamNormalMagnitude(uint32_t value)
{
    return value - SPGEAM_FP32_HIDDEN_BIT < SPGEAM_FP32_INFINITY_BITS - SPGEAM_FP32_HIDDEN_BIT;
}

// Compare exact products without forming FP32 intermediates. Two normal
// significands multiply to a 47- or 48-bit integer, so equal products can
// differ by at most one in their exponent sums.
__simt_callee__ inline bool SpGeamOppositeNormalProducts(float a, float x, float b, float y)
{
    const uint32_t rawA = SpGeamFloatBits(a);
    const uint32_t rawX = SpGeamFloatBits(x);
    const uint32_t rawB = SpGeamFloatBits(b);
    const uint32_t rawY = SpGeamFloatBits(y);
    if (((rawA ^ rawX ^ rawB ^ rawY) >> SPGEAM_FP32_SIGN_SHIFT) == 0) {
        return false;
    }
    const uint32_t ma = rawA & SPGEAM_FP32_MAGNITUDE_MASK;
    const uint32_t mx = rawX & SPGEAM_FP32_MAGNITUDE_MASK;
    const uint32_t mb = rawB & SPGEAM_FP32_MAGNITUDE_MASK;
    const uint32_t my = rawY & SPGEAM_FP32_MAGNITUDE_MASK;
    if (!SpGeamNormalMagnitude(ma) || !SpGeamNormalMagnitude(mx) ||
        !SpGeamNormalMagnitude(mb) || !SpGeamNormalMagnitude(my)) {
        return false;
    }
    const uint32_t expA = (ma >> SPGEAM_FP32_FRACTION_BITS) + (mx >> SPGEAM_FP32_FRACTION_BITS);
    const uint32_t expB = (mb >> SPGEAM_FP32_FRACTION_BITS) + (my >> SPGEAM_FP32_FRACTION_BITS);
    const uint32_t shift = expA - expB + 1U;
    if (shift > 2U) {
        return false;
    }
    if (((ma | mb) & SPGEAM_FP32_FRACTION_MASK) == 0) {
        return shift == 1U && (mx & SPGEAM_FP32_FRACTION_MASK) == (my & SPGEAM_FP32_FRACTION_MASK);
    }
    const uint64_t first = uint64_t((ma & SPGEAM_FP32_FRACTION_MASK) | SPGEAM_FP32_HIDDEN_BIT) *
        ((mx & SPGEAM_FP32_FRACTION_MASK) | SPGEAM_FP32_HIDDEN_BIT);
    const uint64_t second = uint64_t((mb & SPGEAM_FP32_FRACTION_MASK) | SPGEAM_FP32_HIDDEN_BIT) *
        ((my & SPGEAM_FP32_FRACTION_MASK) | SPGEAM_FP32_HIDDEN_BIT);
    return (first << (shift == 2U)) == (second << (shift == 0U));
}

// Exact cancellation if the two FP32 factors match in magnitude, in either
// order, and the signs of the real products are opposite.
__simt_callee__ __attribute__((always_inline)) inline bool SpGeamOppositeProducts(
    float a, float x, float b, float y)
{
    const uint32_t aBits = SpGeamFloatBits(a);
    const uint32_t xBits = SpGeamFloatBits(x);
    const uint32_t bBits = SpGeamFloatBits(b);
    const uint32_t yBits = SpGeamFloatBits(y);
    const bool sameFactors = (((aBits ^ bBits) | (xBits ^ yBits)) & SPGEAM_FP32_MAGNITUDE_MASK) == 0;
    const bool swappedFactors = (((aBits ^ yBits) | (xBits ^ bBits)) & SPGEAM_FP32_MAGNITUDE_MASK) == 0;
    if (sameFactors || swappedFactors) {
        return ((aBits ^ xBits ^ bBits ^ yBits) >> SPGEAM_FP32_SIGN_SHIFT) != 0;
    }
    return SpGeamOppositeNormalProducts(a, x, b, y);
}

__simt_callee__ __attribute__((always_inline)) inline bool SpGeamSingleProduct(
    float coefficient, float value, float &out)
{
    const uint32_t a = SpGeamFloatBits(coefficient) & SPGEAM_FP32_MAGNITUDE_MASK;
    const uint32_t x = SpGeamFloatBits(value) & SPGEAM_FP32_MAGNITUDE_MASK;
    const float product = coefficient * value;
    if ((SpGeamFloatBits(product) & SPGEAM_FP32_MAGNITUDE_MASK) >= SPGEAM_FP32_HIDDEN_BIT) {
        out = product;
        return true;
    }
    if (a == 0 || x == 0) {
        out = 0.0f;
        return true;
    }
    return false;
}

// Once a pair is cancelled exactly, directly round the other contribution
// only if its partner vanishes. Keep nonzero subnormals in the exact fallback.

template<typename Left, typename Right>
__simt_callee__ __attribute__((always_inline)) inline bool SpGeamCancelPairedProducts(
    Left a, Right b, uint64_t first,
    float aFirst, float bFirst, float aOther, float bOther, float &out)
{
    if (!SpGeamOppositeProducts(aFirst, a[first], bFirst, b[first])) {
        return false;
    }
    const uint64_t other = first ^ 1U;
    if ((SpGeamFloatBits(bOther) & SPGEAM_FP32_MAGNITUDE_MASK) == 0) {
        return SpGeamSingleProduct(aOther, a[other], out);
    }
    if ((SpGeamFloatBits(aOther) & SPGEAM_FP32_MAGNITUDE_MASK) == 0) {
        return SpGeamSingleProduct(bOther, b[other], out);
    }
    const float aValue = a[other];
    const float bValue = b[other];
    if ((SpGeamFloatBits(bValue) & SPGEAM_FP32_MAGNITUDE_MASK) == 0) {
        return SpGeamSingleProduct(aOther, aValue, out);
    }
    if ((SpGeamFloatBits(aValue) & SPGEAM_FP32_MAGNITUDE_MASK) == 0) {
        return SpGeamSingleProduct(bOther, bValue, out);
    }
    return false;
}

template<typename Left, typename Right>
__simt_callee__ __attribute__((always_inline)) inline bool SpGeamTryOppositeScale(
    Left a, Right b,
    float ar, float ai, float br, float bi, bool realFinite, float &re, float &im)
{
    if ((SpGeamFloatBits(ar) ^ SpGeamFloatBits(br)) != SPGEAM_FP32_SIGN_MASK || !isfinite(ar)) {
        return false;
    }
    const uint32_t aImag = SpGeamFloatBits(ai) & SPGEAM_FP32_MAGNITUDE_MASK;
    const uint32_t bImag = SpGeamFloatBits(bi) & SPGEAM_FP32_MAGNITUDE_MASK;
    if ((aImag | bImag) == 0) {
        const uint64_t component = static_cast<uint64_t>(realFinite);
        return SpGeamRecoverRealDifference(ar, a[component], b[component], realFinite ? im : re);
    }
    if (realFinite || (aImag != 0 && bImag != 0)) {
        return false;
    }
    if (SpGeamFloatBits(a[0]) != SpGeamFloatBits(b[0])) {
        return false;
    }
    // The equal real values cancel under opposite scales. One imaginary
    // coefficient is zero, so only one product of the other terms survives.
    const bool useA = bImag == 0;
    return SpGeamSingleProduct(useA ? -ai : -bi, useA ? a[1] : b[1], re);
}

template<typename Left, typename Right>
__simt_callee__ inline bool SpGeamTryOtherPairedProducts(
    Left a, Right b,
    float ar, float ai, float br, float bi, bool realFinite, float &out)
{
    const float aFirst = realFinite ? ai : ar;
    const float bFirst = realFinite ? bi : br;
    const float aOther = realFinite ? ar : -ai;
    const float bOther = realFinite ? br : -bi;
    return SpGeamCancelPairedProducts(a, b, 0, aFirst, bFirst, aOther, bOther, out) ||
        SpGeamCancelPairedProducts(a, b, 1, aOther, bOther, aFirst, bFirst, out);
}

struct SpGeamComplexValue {
    float real;
    float imag;

    __simt_callee__ inline float operator[](uint64_t component) const
    {
        return component == 0 ? real : imag;
    }
};

__simt_callee__ __attribute__((always_inline)) inline bool SpGeamTryScaledCancellation(
    SpGeamComplexValue a, SpGeamComplexValue b, float ar, float ai, float br, float bi, bool realFinite, float &out)
{
    const float aTail = realFinite ? ar : -ai;
    const float bTail = realFinite ? br : -bi;
    const bool zeroA = (SpGeamFloatBits(aTail) & SPGEAM_FP32_MAGNITUDE_MASK) == 0 ||
        (SpGeamFloatBits(a.imag) & SPGEAM_FP32_MAGNITUDE_MASK) == 0;
    const bool zeroB = (SpGeamFloatBits(bTail) & SPGEAM_FP32_MAGNITUDE_MASK) == 0 ||
        (SpGeamFloatBits(b.imag) & SPGEAM_FP32_MAGNITUDE_MASK) == 0;
    if ((!zeroA && !zeroB) || !SpGeamOppositeNormalProducts(realFinite ? ai : ar, a.real,
        realFinite ? bi : br, b.real)) {
        return false;
    }
    return zeroB ? SpGeamSingleProduct(aTail, a.imag, out) : SpGeamSingleProduct(bTail, b.imag, out);
}

__simt_callee__ __attribute__((noinline)) inline void SpGeamRecoverComplexSlow(
    SpGeamComplexValue a, bool hasA, SpGeamComplexValue b, bool hasB,
    float ar, float ai, float br, float bi, bool realFinite, bool imagFinite, float &re, float &im)
{
    if (hasA && hasB) {
        if (realFinite != imagFinite &&
            SpGeamTryOtherPairedProducts(a, b, ar, ai, br, bi, realFinite, realFinite ? im : re)) {
            return;
        }
        if (SpGeamRecoverSymmetric(ar, ai, a.real, a.imag, br, bi, b.real, b.imag, re, im)) {
            return;
        }
    } else {
        // The missing side is zero. If the active real scale or either
        // input component is zero, each component contains only one product.
        ar = hasA ? ar : 0.0f;
        ai = hasA ? ai : 0.0f;
        br = hasB ? br : 0.0f;
        bi = hasB ? bi : 0.0f;
        if (((SpGeamFloatBits(ar) | SpGeamFloatBits(br)) & SPGEAM_FP32_MAGNITUDE_MASK) == 0 ||
            ((SpGeamFloatBits(a.real) | SpGeamFloatBits(b.real)) & SPGEAM_FP32_MAGNITUDE_MASK) == 0 ||
            ((SpGeamFloatBits(a.imag) | SpGeamFloatBits(b.imag)) & SPGEAM_FP32_MAGNITUDE_MASK) == 0) {
            return;
        }
    }
    if (!realFinite) {
        re = SpGeamRecoverComponent(re, ar, a.real, -ai, a.imag, br, b.real, -bi, b.imag);
    }
    if (!imagFinite) {
        im = SpGeamRecoverComponent(im, ai, a.real, ar, a.imag, bi, b.real, br, b.imag);
    }
}

__simt_callee__ inline bool SpGeamKeepSingleSide(
    SpGeamComplexValue value, float ar, float ai, bool realFinite, bool imagFinite, float re, float im)
{
    const uint32_t arBits = SpGeamFloatBits(ar) & SPGEAM_FP32_MAGNITUDE_MASK;
    const uint32_t aiBits = SpGeamFloatBits(ai) & SPGEAM_FP32_MAGNITUDE_MASK;
    const uint32_t x = SpGeamFloatBits(value.real) & SPGEAM_FP32_MAGNITUDE_MASK;
    const uint32_t y = SpGeamFloatBits(value.imag) & SPGEAM_FP32_MAGNITUDE_MASK;
    if (arBits == 0 || aiBits == 0 || x == 0 || y == 0) {
        return true;
    }
    // A finite sibling proves finite inputs. A nonzero product with
    // exponent sum >= 382 has magnitude at least 2^128. If the other
    // exponent sum <= 355, its magnitude is below 2^103, so even
    // cancellation cannot bring the result below the overflow midpoint.
    if (realFinite == imagFinite ||
        (SpGeamFloatBits(realFinite ? im : re) & SPGEAM_FP32_MAGNITUDE_MASK) != SPGEAM_FP32_INFINITY_BITS) {
        return false;
    }
    const uint32_t e1 = ((realFinite ? aiBits : arBits) >> SPGEAM_FP32_FRACTION_BITS) +
        (x >> SPGEAM_FP32_FRACTION_BITS);
    const uint32_t e2 = ((realFinite ? arBits : aiBits) >> SPGEAM_FP32_FRACTION_BITS) +
        (y >> SPGEAM_FP32_FRACTION_BITS);
    const uint32_t high = e1 > e2 ? e1 : e2;
    const uint32_t low = e1 < e2 ? e1 : e2;
    constexpr uint32_t dominantExponent = 128 + 254;
    constexpr uint32_t smallExponent = 101 + 254;
    return high >= dominantExponent && low <= smallExponent;
}

__simt_callee__ __attribute__((always_inline)) inline void SpGeamRecoverComplexValues(
    SpGeamComplexValue a, bool hasA, SpGeamComplexValue b, bool hasB,
    float ar, float ai, float br, float bi, float &re, float &im)
{
    const bool realFinite = isfinite(re);
    const bool imagFinite = isfinite(im);
    if (realFinite && imagFinite) {
        return;
    }
    if (hasA != hasB &&
        SpGeamKeepSingleSide(hasA ? a : b, hasA ? ar : br, hasA ? ai : bi, realFinite, imagFinite, re, im)) {
        return;
    }
    if (hasA && hasB && realFinite != imagFinite &&
        (SpGeamTryOppositeScale(a, b, ar, ai, br, bi, realFinite, re, im) ||
         SpGeamTryScaledCancellation(a, b, ar, ai, br, bi, realFinite, realFinite ? im : re))) {
        return;
    }
    SpGeamRecoverComplexSlow(a, hasA, b, hasB, ar, ai, br, bi, realFinite, imagFinite, re, im);
}

__simt_callee__ __attribute__((always_inline)) inline void SpGeamRecoverComplex(
    const __gm__ float *va, uint64_t a, bool hasA, const __gm__ float *vb, uint64_t b, bool hasB,
    float ar, float ai, float br, float bi, float &re, float &im)
{
    if (isfinite(re) && isfinite(im)) {
        return;
    }
    if (hasA != hasB && (SpGeamFloatBits(hasA ? ai : bi) & SPGEAM_FP32_MAGNITUDE_MASK) == 0) {
        return;
    }
    SpGeamComplexValue left{};
    SpGeamComplexValue right{};
    if (hasA) {
        left = {va[2 * a], va[2 * a + 1]};
    }
    if (hasB) {
        right = {vb[2 * b], vb[2 * b + 1]};
    }
    SpGeamRecoverComplexValues(left, hasA, right, hasB, ar, ai, br, bi, re, im);
}
#endif
