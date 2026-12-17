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

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "spgeam_kernel.h"
#include "spgeam_complex.h"

namespace {
constexpr uint32_t LANES_PER_SIMT_BLOCK = 128;
constexpr uint32_t LANES_PER_SIMT_WARP = 32;
constexpr uint32_t LANES_PER_GROUPED_BLOCK = 512;
constexpr float REAL_OPERAND_SCALE = 0x1p-66f;
constexpr int REAL_PRODUCT_RESTORE_EXPONENT = 132; // Undo the two factors of 2^-66.
constexpr uint32_t SCALED_OVERFLOW_BOUNDARY_BITS = 0x3d800000U;

__simt_callee__ __aicore__ inline float SumRealProducts(float alpha, float x, float beta, float y)
{
    const float sum = alpha * x + beta * y;
    if (isfinite(sum) || !isfinite(alpha) || !isfinite(x) || !isfinite(beta) || !isfinite(y)) {
        return sum;
    }
    // Scaling each operand keeps both products below 2^124. Use TwoSum
    // for their rounded parts and recover both multiplication errors before
    // restoring the exponent: rounding the high sum alone can cross FLT_MAX.
    const float a = alpha * REAL_OPERAND_SCALE;
    const float u = x * REAL_OPERAND_SCALE;
    const float b = beta * REAL_OPERAND_SCALE;
    const float v = y * REAL_OPERAND_SCALE;
    const float left = a * u;
    const float right = b * v;
    const float high = left + right;
    const float rightPart = high - left;
    const float sumError = (left - (high - rightPart)) + (right - rightPart);
    const float productError = fmaf(a, u, -left) + fmaf(b, v, -right);
    const float scaled = high + (sumError + productError);
    // A scaled magnitude of 2^-4 restores to 2^128, the FP32 overflow boundary.
    // Resolve this rounding boundary exactly before restoring the exponent.
    if ((SpGeamFloatBits(scaled) & SPGEAM_FP32_MAGNITUDE_MASK) == SCALED_OVERFLOW_BOUNDARY_BITS) {
        return SpGeamRecoverComponent(sum, alpha, x, beta, y, 0, 0, 0, 0);
    }
    return ldexpf(scaled, REAL_PRODUCT_RESTORE_EXPONENT);
}

template<bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void Scale(
    const __gm__ float *value, uint64_t at, float re, float im, float &outRe, float &outIm)
{
    if (Complex) {
        const float x = value[2 * at];
        const float y = value[2 * at + 1];
        outRe = re * x - im * y;
        outIm = im * x + re * y;
    } else {
        outRe = re * value[at];
    }
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool IsContiguous(
    const __gm__ Index *cols, uint64_t first, uint64_t end)
{
    return end > first &&
        static_cast<uint64_t>(cols[end - 1]) - static_cast<uint64_t>(cols[first]) == end - first - 1;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint64_t LowerBound(
    const __gm__ Index *cols, uint64_t first, uint64_t end, Index key)
{
    while (first < end) {
        const uint64_t mid = first + (end - first) / 2;
        if (cols[mid] < key) {
            first = mid + 1;
        } else {
            end = mid;
        }
    }
    return first;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint64_t IntervalIntersection(
    Index a0, Index a1, Index b0, Index b1)
{
    const Index lo = a0 > b0 ? a0 : b0;
    const Index hi = a1 < b1 ? a1 : b1;
    return hi < lo ? 0 : static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo) + 1;
}

// Strictly increasing columns make the excess over a consecutive interval
// monotone. A binary search locates the first gap without walking a long run.
template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint64_t FirstGap(
    const __gm__ Index *cols, uint64_t begin, uint64_t end, Index low)
{
    uint64_t left = begin + 1;
    uint64_t right = end;
    while (left < right) {
        const uint64_t mid = left + (right - left) / 2;
        if (static_cast<uint64_t>(cols[mid]) - static_cast<uint64_t>(low) == mid - begin) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint64_t CountDenseSparseUnion(
    const __gm__ Index *sparse, uint64_t begin, uint64_t end, Index low, Index high, uint64_t total)
{
    const uint64_t first = LowerBound(sparse, begin, end, low);
    uint64_t last = LowerBound(sparse, first, end, high);
    if (last != end && sparse[last] == high) {
        ++last;
    }
    return total - (last - first);
}

// Opposite parity proves disjointness when every column retains its
// row's parity. Read the short interiors independently before reducing.
template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool HasOppositeParityShort(
    const __gm__ Index *ca, uint64_t a, const __gm__ Index *cb, uint64_t b, uint64_t n,
    Index a0, Index a1, Index b0, Index b1)
{
    if (n > 8 || ((a0 ^ b0) & 1) == 0 || (((a0 ^ a1) | (b0 ^ b1)) & 1) != 0) {
        return false;
    }
    uint32_t changes = 0;
#pragma unroll
    for (uint32_t i = 1; i < 7; ++i) {
        if (i + 1 < n) {
            changes |= static_cast<uint32_t>((ca[a + i] ^ a0) | (cb[b + i] ^ b0));
        }
    }
    return (changes & 1U) == 0;
}

// Opposite low bits in every entry certify disjointness. Independent
// column reads avoid the serial dependency of walking two interleaved rows.
template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool HasOppositeParityWide(
    const __gm__ Index *ca, uint64_t a, const __gm__ Index *cb, uint64_t b, uint64_t n,
    Index a0, Index a1, Index b0, Index b1)
{
    if (sizeof(Index) != 4 || n < 16 || n > 32) {
        return false;
    }
    if (((a0 ^ b0) & 1) == 0 || (((a0 ^ a1) | (b0 ^ b1)) & 1) != 0) {
        return false;
    }
    uint32_t changes = 0;
#pragma unroll 4
    for (uint32_t i = 1; i < n - 1; ++i) {
        changes |= static_cast<uint32_t>((ca[a + i] ^ a0) | (cb[b + i] ^ b0));
    }
    return (changes & 1U) == 0;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool TryCountTwoRunUnion(
    const __gm__ Index *ca, uint64_t a, uint64_t ea, Index a0, Index a1,
    const __gm__ Index *cb, uint64_t b, uint64_t eb, Index b0, Index b1,
    uint64_t total, uint64_t &outCount)
{
    if (ea - a < 16 || eb - b < 16) {
        return false;
    }
    const uint64_t splitA = FirstGap(ca, a, ea, a0);
    const uint64_t splitB = FirstGap(cb, b, eb, b0);
    if (!IsContiguous(ca, splitA, ea) || !IsContiguous(cb, splitB, eb)) {
        return false;
    }
    const Index ap = ca[splitA - 1];
    const Index aq = ca[splitA];
    const Index bp = cb[splitB - 1];
    const Index bq = cb[splitB];
    outCount = total - IntervalIntersection(a0, ap, b0, bp) - IntervalIntersection(a0, ap, bq, b1) -
        IntervalIntersection(aq, a1, b0, bp) - IntervalIntersection(aq, a1, bq, b1);
    return true;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint64_t CountLinearUnion(
    const __gm__ Index *ca, uint64_t a, uint64_t ea,
    const __gm__ Index *cb, uint64_t b, uint64_t eb, uint64_t count)
{
    while (a < ea && b < eb) {
        const Index ac = ca[a];
        const Index bc = cb[b];
        count -= static_cast<uint64_t>(ac == bc);
        a += static_cast<uint64_t>(ac <= bc);
        b += static_cast<uint64_t>(bc <= ac);
    }
    return count;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool TryCountDenseUnion(
    const __gm__ Index *ca, uint64_t a, uint64_t ea, Index a0, Index a1,
    const __gm__ Index *cb, uint64_t b, uint64_t eb, Index b0, Index b1,
    uint64_t total, uint64_t &outCount)
{
    const bool denseA = IsContiguous(ca, a, ea);
    const bool denseB = IsContiguous(cb, b, eb);
    if (!denseA && !denseB) {
        return false;
    }
    if (denseA && b0 >= a0 && b1 <= a1) {
        outCount = ea - a;
        return true;
    }
    if (denseB && a0 >= b0 && a1 <= b1) {
        outCount = eb - b;
        return true;
    }
    if (denseA && denseB) {
        outCount = total - IntervalIntersection(a0, a1, b0, b1);
        return true;
    }
    outCount = CountDenseSparseUnion(denseA ? cb : ca, denseA ? b : a, denseA ? eb : ea,
        denseA ? a0 : b0, denseA ? a1 : b1, total);
    return true;
}

template<typename Index, bool ShortParity = false>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint64_t CountUnion(
    const __gm__ Index *ca, uint64_t a, uint64_t ea, const __gm__ Index *cb, uint64_t b, uint64_t eb)
{
    const uint64_t count = (ea - a) + (eb - b);
    if (a == ea || b == eb) {
        return count;
    }
    const Index a0 = ca[a];
    const Index a1 = ca[ea - 1];
    const Index b0 = cb[b];
    const Index b1 = cb[eb - 1];
    if (a1 < b0 || b1 < a0) {
        return count;
    }
    uint64_t fastCount = 0;
    if (TryCountDenseUnion(ca, a, ea, a0, a1, cb, b, eb, b0, b1, count, fastCount)) {
        return fastCount;
    }
    const uint64_t na = ea - a;
    if (ShortParity && na == eb - b &&
        (HasOppositeParityShort(ca, a, cb, b, na, a0, a1, b0, b1) ||
         HasOppositeParityWide(ca, a, cb, b, na, a0, a1, b0, b1))) {
        return count;
    }
    if (TryCountTwoRunUnion(ca, a, ea, a0, a1, cb, b, eb, b0, b1, count, fastCount)) {
        return fastCount;
    }
    return CountLinearUnion(ca, a, ea, cb, b, eb, count);
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool IsSingleHoleShift(
    const __gm__ Index *ca, uint64_t a, const __gm__ Index *cb, uint64_t b, uint64_t n, Index a0, Index a1)
{
    const uint64_t split = FirstGap(ca, a, a + n, a0) - a;
    // The prefix is consecutive by FirstGap. A consecutive suffix
    // proves that this row has exactly one hole.
    if (split >= n || static_cast<uint64_t>(a1) - static_cast<uint64_t>(ca[a + split]) != n - split - 1) {
        return false;
    }
    const uint64_t low = static_cast<uint64_t>(a0);
    const uint64_t high = static_cast<uint64_t>(a1);
    // B's prefix extends A's by one or ends one element earlier.
    // Strict column order and the suffix length certify both runs.
    if (split + 1 < n && static_cast<uint64_t>(cb[b + split]) - low == split &&
        high - static_cast<uint64_t>(cb[b + split + 1]) == n - split - 2) {
        return true;
    }
    return split >= 2 && static_cast<uint64_t>(cb[b + split - 2]) - low == split - 2 &&
        high - static_cast<uint64_t>(cb[b + split - 1]) == n - split;
}

// Rows containing two contiguous runs can differ by moving a single
// endpoint across the gap. Verify the endpoints using sorted uniqueness.
template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint64_t CountShiftedUnion(
    const __gm__ Index *ca, uint64_t a, uint64_t ea, const __gm__ Index *cb, uint64_t b, uint64_t eb)
{
    const uint64_t n = ea - a;
    if (n == eb - b && n >= 2) {
        const Index a0 = ca[a];
        const Index a1 = ca[ea - 1];
        const Index b0 = cb[b];
        const Index b1 = cb[eb - 1];
        const uint64_t spanA = static_cast<uint64_t>(a1) - static_cast<uint64_t>(a0);
        const uint64_t spanB = static_cast<uint64_t>(b1) - static_cast<uint64_t>(b0);
        if (spanA == n - 1 && spanB == n - 1) {
            const uint64_t delta = a0 < b0 ? static_cast<uint64_t>(b0) - a0 : static_cast<uint64_t>(a0) - b0;
            return n + (delta < n ? delta : n);
        }
        if ((spanA == n - 1 && b0 < a0 && b1 <= a1 && cb[b + 1] >= a0) ||
            (spanB == n - 1 && a1 > b1 && a0 >= b0 && ca[ea - 2] <= b1)) {
            return n + 1;
        }
        if (a0 == b0 && a1 == b1 && spanA >= n && IsSingleHoleShift(ca, a, cb, b, n, a0, a1)) {
            return n + 1;
        }
    }
    return CountUnion(ca, a, ea, cb, b, eb);
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void MergeWriteRow(
    const __gm__ Index *ca, const __gm__ float *va, uint64_t a, uint64_t ea,
    const __gm__ Index *cb, const __gm__ float *vb, uint64_t b, uint64_t eb,
    __gm__ Index *cc, __gm__ float *vc, uint64_t output, float ar, float ai, float br, float bi)
{
    while (a < ea || b < eb) {
        const Index ac = a < ea ? ca[a] : 0;
        const Index bc = b < eb ? cb[b] : 0;
        const bool takeA = a < ea && (b == eb || ac <= bc);
        const bool takeB = b < eb && (a == ea || bc <= ac);
        float re = 0;
        float im = 0;
        const bool pairedReal = !Complex && takeA && takeB;
        if (pairedReal) {
            re = SumRealProducts(ar, va[a], br, vb[b]);
        } else if (takeA) {
            Scale<Complex>(va, a, ar, ai, re, im);
        }
        if (takeB && !pairedReal) {
            float bRe = 0;
            float bIm = 0;
            Scale<Complex>(vb, b, br, bi, bRe, bIm);
            re = takeA ? re + bRe : bRe;
            im = takeA ? im + bIm : bIm;
        }
        if (Complex) {
            SpGeamRecoverComplex(va, a, takeA, vb, b, takeB, ar, ai, br, bi, re, im);
        }
        cc[output] = takeA ? ac : bc;
        if (Complex) {
            vc[2 * output] = re;
            vc[2 * output + 1] = im;
        } else {
            vc[output] = re;
        }
        a += static_cast<uint64_t>(takeA);
        b += static_cast<uint64_t>(takeB);
        ++output;
    }
}

template<typename Index, bool Write, bool Complex>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_SIMT_BLOCK) inline void MergeRows(
    const __gm__ Index *ra, const __gm__ Index *ca, const __gm__ float *va,
    const __gm__ Index *rb, const __gm__ Index *cb, const __gm__ float *vb,
    const __gm__ Index *rc, __gm__ Index *cc, __gm__ float *vc, __gm__ uint64_t *counts,
    uint64_t first, uint64_t end, int32_t base, uint32_t active, float ar, float ai, float br, float bi)
{
    for (uint64_t r = first + threadIdx.x; r < end; r += LANES_PER_SIMT_BLOCK) {
        uint64_t a = 0;
        uint64_t b = 0;
        uint64_t ea = 0;
        uint64_t eb = 0;
        if ((active & 1U) != 0) {
            a = ra[r] - base;
            ea = ra[r + 1] - base;
        }
        if ((active & 2U) != 0) {
            b = rb[r] - base;
            eb = rb[r + 1] - base;
        }
        if (!Write) {
            counts[r] = CountUnion(ca, a, ea, cb, b, eb);
            continue;
        }
        const uint64_t output = static_cast<uint64_t>(rc[r] - base);
        MergeWriteRow<Index, Complex>(ca, va, a, ea, cb, vb, b, eb, cc, vc, output, ar, ai, br, bi);
    }
}

template<typename Index, bool ShortParity, bool Shifted>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void CountLaneRows(
    const SpGeamArgs &p, uint64_t begin, uint64_t end, uint32_t rowsPerLane,
    int32_t *within, int32_t &local, uint32_t &longest)
{
    const auto *ra = reinterpret_cast<const __gm__ Index *>(p.rowA);
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *rb = reinterpret_cast<const __gm__ Index *>(p.rowB);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    uint32_t irregular = 0;
    for (uint32_t i = 0; i < rowsPerLane && begin + i < end; ++i) {
        const uint64_t r = begin + i;
        const uint64_t a = p.activeA ? ra[r] - p.base : 0;
        const uint64_t ea = p.activeA ? ra[r + 1] - p.base : 0;
        const uint64_t b = p.activeB ? rb[r] - p.base : 0;
        const uint64_t eb = p.activeB ? rb[r + 1] - p.base : 0;
        const int32_t n = static_cast<int32_t>(Shifted ? CountShiftedUnion(ca, a, ea, cb, b, eb) :
            CountUnion<Index, ShortParity>(ca, a, ea, cb, b, eb));
        local += n;
        longest = longest > static_cast<uint32_t>(n) ? longest : static_cast<uint32_t>(n);
        if (ea - a != p.widthA || eb - b != p.widthB) {
            irregular |= IRREGULAR_INPUT_WIDTHS;
        }
        if (n != 0 && (ea - a != eb - b || static_cast<uint64_t>(n) != ea - a + 1)) {
            irregular |= NOT_SINGLE_SUBSTITUTION;
        }
        within[i] = local;
    }
    longest |= irregular;
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline void WarpScanAndMax(
    uint32_t lane, int32_t &sum, uint32_t &longest)
{
    for (uint32_t step = 1; step < LANES_PER_SIMT_WARP; step <<= 1) {
        const int32_t earlier = asc_shfl_up(sum, step);
        const uint32_t before = asc_shfl_up(longest, step);
        if (lane >= step) {
            sum += earlier;
            const uint32_t m = longest & ROW_WIDTH_MASK;
            const uint32_t n = before & ROW_WIDTH_MASK;
            longest = ((longest | before) & ~ROW_WIDTH_MASK) | (m > n ? m : n);
        }
    }
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void WriteCountScanOutputs(
    const SpGeamArgs &p, uint64_t begin, uint64_t end, uint32_t rowsPerLane, uint32_t group,
    int32_t prefix, uint32_t blockTotal, const int32_t *within)
{
    auto *counts = reinterpret_cast<__gm__ uint64_t *>(p.workspace);
    auto *rowC = reinterpret_cast<__gm__ Index *>(p.rowC);
    for (uint32_t i = 0; i < rowsPerLane && begin + i < end; ++i) {
        const int32_t position = prefix + within[i];
        if (p.groups == 1) {
            rowC[begin + i + 1] = static_cast<Index>(position + p.base);
            continue;
        }
        counts[begin + i] = static_cast<uint64_t>(position);
        if (p.tryUniformOffsets) {
            const uint32_t width = static_cast<uint32_t>(within[i] - (i != 0 ? within[i - 1] : 0));
            const uint64_t rowEnd = begin + i + 1;
            const uint64_t guess = p.certifyBlockTotals ?
                uint64_t(group) * blockTotal + static_cast<uint64_t>(position) : rowEnd * width;
            rowC[rowEnd] = static_cast<Index>(guess + p.base);
            if (rowEnd == p.rows) {
                counts[p.rows + p.groups] = guess;
            }
        }
    }
}

// A block covers at most 128 rows on this path. Each lane merges up to four
// consecutive rows and exchanges its segment sum with the other 31 lanes.
template<typename Index, bool ShortParity = false, bool Shifted = false>
__simt_vf__ __aicore__ __launch_bounds__(32) inline void CountScan(
    SpGeamArgs p, uint64_t first, uint64_t end, uint32_t group)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t rowsPerLane = end > first ? static_cast<uint32_t>((end - first + LANES_PER_SIMT_WARP - 1) / LANES_PER_SIMT_WARP) : 0;
    const uint64_t begin = first + lane * rowsPerLane;
    int32_t within[4];
    int32_t local = 0;
    uint32_t longest = 0;
    CountLaneRows<Index, ShortParity, Shifted>(p, begin, end, rowsPerLane, within, local, longest);
    int32_t sum = local;
    WarpScanAndMax(lane, sum, longest);
    const int32_t prefix = sum - local;
    const uint32_t blockTotal = p.certifyBlockTotals ? static_cast<uint32_t>(asc_shfl(sum, 31, 32)) : 0;
    WriteCountScanOutputs<Index>(p, begin, end, rowsPerLane, group, prefix, blockTotal, within);
    auto *counts = reinterpret_cast<__gm__ uint64_t *>(p.workspace);
    auto *rowC = reinterpret_cast<__gm__ Index *>(p.rowC);
    if ((p.groups == 1 || p.tryUniformOffsets) && group == 0 && lane == 0) {
        rowC[0] = p.base;
    }
    if (lane == LANES_PER_SIMT_WARP - 1) {
        counts[p.rows + (p.groups == 1 ? p.groups : group)] =
            (uint64_t(longest) << 32) | static_cast<uint32_t>(sum);
    }
}

template<typename Index, bool Write, bool Complex>
__aicore__ __attribute__((always_inline)) inline void DispatchMerge(SpGeamArgs p, uint64_t first, uint64_t end)
{
    asc_vf_call<MergeRows<Index, Write, Complex>>(dim3{LANES_PER_SIMT_BLOCK},
        reinterpret_cast<const __gm__ Index *>(p.rowA), reinterpret_cast<const __gm__ Index *>(p.colA),
        reinterpret_cast<const __gm__ float *>(p.valA), reinterpret_cast<const __gm__ Index *>(p.rowB),
        reinterpret_cast<const __gm__ Index *>(p.colB), reinterpret_cast<const __gm__ float *>(p.valB),
        reinterpret_cast<const __gm__ Index *>(p.rowC), reinterpret_cast<__gm__ Index *>(p.colC),
        reinterpret_cast<__gm__ float *>(p.valC), reinterpret_cast<__gm__ uint64_t *>(p.workspace),
        first, end, p.base, static_cast<uint32_t>(p.activeA) + 2U * static_cast<uint32_t>(p.activeB),
        p.alphaReal, p.alphaImag, p.betaReal, p.betaImag);
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint64_t Match(
    const __gm__ Index *cols, uint64_t first, uint64_t end, bool contiguous, Index key)
{
    if (first == end) {
        return end;
    }
    if (contiguous) {
        const uint64_t delta = static_cast<uint64_t>(key) - static_cast<uint64_t>(cols[first]);
        return delta < end - first ? first + delta : end;
    }
    const uint64_t i = LowerBound(cols, first, end, key);
    return i != end && cols[i] == key ? i : end;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void StoreUnionReal(
    const SpGeamArgs &p, uint64_t at, Index column, uint64_t a, bool hasA, uint64_t b, bool hasB)
{
    float re = 0;
    const auto *va = reinterpret_cast<const __gm__ float *>(p.valA);
    const auto *vb = reinterpret_cast<const __gm__ float *>(p.valB);
    if (hasA && hasB) {
        re = SumRealProducts(p.alphaReal, va[a], p.betaReal, vb[b]);
    } else if (hasA) {
        re = p.alphaReal * va[a];
    } else if (hasB) {
        re = p.betaReal * vb[b];
    }
    reinterpret_cast<__gm__ Index *>(p.colC)[at] = column;
    reinterpret_cast<__gm__ float *>(p.valC)[at] = re;
}

template<typename Args>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline SpGeamComplexValue ComputeUnionComplex(
    const Args &p, uint64_t a, bool hasA, uint64_t b, bool hasB)
{
    const auto *va = reinterpret_cast<const __gm__ float *>(p.valA);
    const auto *vb = reinterpret_cast<const __gm__ float *>(p.valB);
    SpGeamComplexValue left{};
    SpGeamComplexValue right{};
    SpGeamComplexValue result{};
    if (hasA) {
        left = {va[2 * a], va[2 * a + 1]};
        result = {p.alphaReal * left.real - p.alphaImag * left.imag,
            p.alphaImag * left.real + p.alphaReal * left.imag};
    }
    if (hasB) {
        right = {vb[2 * b], vb[2 * b + 1]};
        const float real = p.betaReal * right.real - p.betaImag * right.imag;
        const float imag = p.betaImag * right.real + p.betaReal * right.imag;
        result.real = hasA ? result.real + real : real;
        result.imag = hasA ? result.imag + imag : imag;
    }
    SpGeamRecoverComplexValues(left, hasA, right, hasB,
        p.alphaReal, p.alphaImag, p.betaReal, p.betaImag, result.real, result.imag);
    return result;
}

template<typename Index, bool Complex, typename Args>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void StoreUnion(
    const Args &p, uint64_t at, Index column, uint64_t a, bool hasA, uint64_t b, bool hasB)
{
    if constexpr (Complex) {
        const auto value = ComputeUnionComplex(p, a, hasA, b, hasB);
        reinterpret_cast<__gm__ Index *>(p.colC)[at] = column;
        auto *values = reinterpret_cast<__gm__ float *>(p.valC);
        values[2 * at] = value.real;
        values[2 * at + 1] = value.imag;
    } else {
        StoreUnionReal<Index>(p, at, column, a, hasA, b, hasB);
    }
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeRowsDirect(
    const SpGeamArgs &p, uint32_t lane, uint64_t out, uint64_t nc,
    uint64_t a0, uint64_t ae, uint64_t b0, uint64_t be, Index lo)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint64_t na = ae - a0;
    const uint64_t nb = be - b0;
    const bool denseA = IsContiguous(ca, a0, ae);
    const bool denseB = IsContiguous(cb, b0, be);
    for (uint64_t j = lane; j < nc; j += LANES_PER_SIMT_WARP) {
        const Index key = nc == na ? ca[a0 + j] : (nc == nb ? cb[b0 + j] : static_cast<Index>(lo + j));
        const uint64_t a = nc == na ? a0 + j : Match(ca, a0, ae, denseA, key);
        const uint64_t b = nc == nb ? b0 + j : Match(cb, b0, be, denseB, key);
        StoreUnion<Index, Complex>(p, out + j, key, a, a != ae, b, b != be);
    }
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeRowsSliced(
    const SpGeamArgs &p, uint32_t lane, uint64_t out, uint64_t nc,
    uint64_t a0, uint64_t ae, uint64_t b0, uint64_t be)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint64_t na = ae - a0;
    const uint64_t nb = be - b0;
    const uint64_t a = a0 + na * lane / LANES_PER_SIMT_WARP;
    const uint64_t endA = a0 + na * (lane + 1) / LANES_PER_SIMT_WARP;
    const uint64_t b = lane == 0 ? b0 : LowerBound(cb, b0, be, ca[a]);
    const uint64_t endB = endA == ae ? be : LowerBound(cb, b0, be, ca[endA]);
    uint64_t pos = out + (a - a0) + (b - b0);
    if (nc != na + nb) {
        const int32_t local = static_cast<int32_t>(CountUnion(ca, a, endA, cb, b, endB));
        int32_t sum = local;
        for (uint32_t step = 1; step < LANES_PER_SIMT_WARP; step <<= 1) {
            const int32_t prev = asc_shfl_up(sum, step);
            if (lane >= step) {
                sum += prev;
            }
        }
        pos = out + static_cast<uint64_t>(sum - local);
    }
    uint64_t i = a;
    uint64_t j = b;
    while (i < endA || j < endB) {
        const Index ac = i < endA ? ca[i] : 0;
        const Index bc = j < endB ? cb[j] : 0;
        const bool takeA = i < endA && (j == endB || ac <= bc);
        const bool takeB = j < endB && (i == endA || bc <= ac);
        StoreUnion<Index, Complex>(p, pos++, takeA ? ac : bc, i, takeA, j, takeB);
        i += static_cast<uint64_t>(takeA);
        j += static_cast<uint64_t>(takeB);
    }
}

// A warp owns a row. Equal patterns or a union containing every column in an
// interval have directly addressable output coordinates. For other patterns,
// split A into ordered slices and split B at the same column boundaries.
template<typename Index, bool Complex>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_SIMT_BLOCK) inline void ComputeRows(SpGeamArgs p, uint32_t group)
{
    constexpr uint32_t warps = LANES_PER_SIMT_BLOCK / LANES_PER_SIMT_WARP;
    const uint32_t lane = threadIdx.x % LANES_PER_SIMT_WARP;
    const auto *ra = reinterpret_cast<const __gm__ Index *>(p.rowA);
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *rb = reinterpret_cast<const __gm__ Index *>(p.rowB);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const auto *rc = reinterpret_cast<const __gm__ Index *>(p.rowC);
    for (uint64_t r = group * warps + threadIdx.x / LANES_PER_SIMT_WARP; r < p.rows; r += p.groups * warps) {
        const uint64_t out = rc[r] - p.base;
        const uint64_t nc = static_cast<uint64_t>(rc[r + 1] - p.base) - out;
        if (nc == 0) {
            continue;
        }
        const uint64_t a0 = p.activeA ? ra[r] - p.base : 0;
        const uint64_t ae = p.activeA ? ra[r + 1] - p.base : 0;
        const uint64_t b0 = p.activeB ? rb[r] - p.base : 0;
        const uint64_t be = p.activeB ? rb[r + 1] - p.base : 0;
        const uint64_t na = ae - a0;
        const uint64_t nb = be - b0;
        if (na == 0 || nb == 0 || (na == nc && nb == nc)) {
            for (uint64_t j = lane; j < nc; j += LANES_PER_SIMT_WARP) {
                const Index key = na != 0 ? ca[a0 + j] : cb[b0 + j];
                StoreUnion<Index, Complex>(p, out + j, key, a0 + j, na != 0, b0 + j, nb != 0);
            }
            continue;
        }
        const Index lo = ca[a0] < cb[b0] ? ca[a0] : cb[b0];
        const Index hi = ca[ae - 1] > cb[be - 1] ? ca[ae - 1] : cb[be - 1];
        if (nc == na || nc == nb || static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo) == nc - 1) {
            ComputeRowsDirect<Index, Complex>(p, lane, out, nc, a0, ae, b0, be, lo);
        } else {
            ComputeRowsSliced<Index, Complex>(p, lane, out, nc, a0, ae, b0, be);
        }
    }
}

// Map a consecutive interval of output slots to lanes. The scaled row estimate
// is only a hint. The offsets bound the final lookup for arbitrarily skewed CSR.
template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint32_t OutputRow(
    const __gm__ Index *offsets, const SpGeamArgs &p, uint32_t pos)
{
    const uint32_t rows = static_cast<uint32_t>(p.rows);
    const Index target = static_cast<Index>(pos + p.base);
    const uint32_t estimated = static_cast<uint32_t>((uint64_t(pos) * p.rowScale) >> 32);
    if (offsets[estimated] <= target && target < offsets[estimated + 1]) {
        return estimated;
    }
    if (target < offsets[1]) {
        return 0;
    }
    uint32_t first = 0;
    uint32_t end = rows;
    while (first + 1 < end) {
        const uint32_t mid = first + (end - first) / 2;
        if (offsets[mid] <= target) {
            first = mid;
        } else {
            end = mid;
        }
    }
    return first;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint32_t FindColumn(
    const __gm__ Index *cols, uint32_t begin, uint32_t end, Index low, Index high, Index key)
{
    if (key < low || key > high) {
        return end;
    }
    const uint64_t delta = static_cast<uint64_t>(key) - static_cast<uint64_t>(low);
    const uint64_t span = static_cast<uint64_t>(high) - static_cast<uint64_t>(low);
    if (span == end - begin - 1) {
        return begin + static_cast<uint32_t>(delta);
    }
    // Verify a stride-two prediction against actual neighboring entries. Every
    // other legal spacing falls back to the ordered lookup when necessary.
    const uint32_t guess = begin + static_cast<uint32_t>(delta >> 1);
    if (span == 2ULL * (end - begin - 1)) {
        const Index column = cols[guess];
        if (column == key) {
            return guess;
        }
        if (column < key && (guess + 1 == end || key < cols[guess + 1])) {
            return end;
        }
    }
    const uint32_t at = static_cast<uint32_t>(LowerBound(cols, begin, end, key));
    return at < end && cols[at] == key ? at : end;
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void MergeSerialRow32(
    const SpGeamArgs &p, uint32_t a, uint32_t ae, uint32_t b, uint32_t be, uint32_t dest)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    uint32_t ai = a;
    uint32_t bi = b;
    while (ai != ae || bi != be) {
        const Index ac = ai != ae ? ca[ai] : 0;
        const Index bc = bi != be ? cb[bi] : 0;
        const bool takeA = ai != ae && (bi == be || ac <= bc);
        const bool takeB = bi != be && (ai == ae || bc <= ac);
        StoreUnion<Index, Complex>(p, dest++, takeA ? ac : bc, ai, takeA, bi, takeB);
        ai += static_cast<uint32_t>(takeA);
        bi += static_cast<uint32_t>(takeB);
    }
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeFlatSlot(
    const SpGeamArgs &p, uint32_t pos, uint32_t out, uint32_t nc,
    uint32_t a, uint32_t ae, uint32_t b, uint32_t be)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint32_t j = pos - out;
    const uint32_t na = ae - a;
    const uint32_t nb = be - b;
    if (na == 0 || nb == 0 || (na == nc && nb == nc)) {
        const Index key = na != 0 ? ca[a + j] : cb[b + j];
        StoreUnion<Index, Complex>(p, pos, key, a + j, na != 0, b + j, nb != 0);
        return;
    }
    const Index al = ca[a];
    const Index ah = ca[ae - 1];
    const Index bl = cb[b];
    const Index bh = cb[be - 1];
    const Index lo = al < bl ? al : bl;
    const Index hi = ah > bh ? ah : bh;
    if (nc == na || nc == nb || static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo) == nc - 1) {
        const Index key = nc == na ? ca[a + j] : (nc == nb ? cb[b + j] : static_cast<Index>(lo + j));
        const uint32_t ai = nc == na ? a + j : FindColumn(ca, a, ae, al, ah, key);
        const uint32_t bi = nc == nb ? b + j : FindColumn(cb, b, be, bl, bh, key);
        StoreUnion<Index, Complex>(p, pos, key, ai, ai != ae, bi, bi != be);
    } else if (j == 0) {
        MergeSerialRow32<Index, Complex>(p, a, ae, b, be, out);
    }
}

template<typename Index, bool Complex>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_SIMT_BLOCK) inline void ComputeFlat(SpGeamArgs p, uint32_t group)
{
    const auto *ra = reinterpret_cast<const __gm__ Index *>(p.rowA);
    const auto *rb = reinterpret_cast<const __gm__ Index *>(p.rowB);
    const auto *rc = reinterpret_cast<const __gm__ Index *>(p.rowC);
    for (uint32_t pos = group * LANES_PER_SIMT_BLOCK + threadIdx.x; pos < p.outputSize; pos += p.groups * LANES_PER_SIMT_BLOCK) {
        const uint32_t r = OutputRow(rc, p, pos);
        const uint32_t out = static_cast<uint32_t>(rc[r] - p.base);
        const uint32_t nc = static_cast<uint32_t>(rc[r + 1] - p.base) - out;
        const uint32_t a = p.activeA ? static_cast<uint32_t>(ra[r] - p.base) : 0;
        const uint32_t ae = p.activeA ? static_cast<uint32_t>(ra[r + 1] - p.base) : 0;
        const uint32_t b = p.activeB ? static_cast<uint32_t>(rb[r] - p.base) : 0;
        const uint32_t be = p.activeB ? static_cast<uint32_t>(rb[r + 1] - p.base) : 0;
        ComputeFlatSlot<Index, Complex>(p, pos, out, nc, a, ae, b, be);
    }
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool TryFindSingleDiffRank(
    const __gm__ Index *a, const __gm__ Index *b, uint32_t n, uint32_t split, uint32_t &rank)
{
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t k = split - t;
        if (k < n && a[k] != b[k] && (k == 0 || a[k - 1] == b[k - 1]) &&
            (k + 1 == n || a[k + 1] == b[k + 1])) {
            rank = k;
            return true;
        }
    }
    return false;
}

// Two sorted rows of length n with n+1 distinct union entries each omit
// exactly one element. The ranks where they disagree form a single interval.
template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ExclusiveRanks(
    const __gm__ Index *a, const __gm__ Index *b, uint32_t n, uint32_t &onlyA, uint32_t &onlyB)
{
    uint32_t first = 0;
    if (a[0] == b[0]) {
        // A gap in a consecutive run often locates the entire disagreement.
        const uint32_t split = static_cast<uint32_t>(FirstGap(a, 0, n, a[0]));
        uint32_t rank = 0;
        if (TryFindSingleDiffRank(a, b, n, split, rank)) {
            onlyA = rank;
            onlyB = rank;
            return;
        }
        while (first < n - 1 && a[first] == b[first]) {
            ++first;
        }
    }
    uint32_t last = n - 1;
    if (a[last] == b[last]) {
        uint32_t begin = first + 1;
        uint32_t end = last;
        while (begin < end) {
            const uint32_t mid = begin + (end - begin) / 2;
            if (a[mid] == b[mid]) {
                end = mid;
            } else {
                begin = mid + 1;
            }
        }
        last = begin - 1;
    }
    const bool aFirst = a[first] < b[first];
    onlyA = aFirst ? first : last;
    onlyB = aFirst ? last : first;
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ResolveNearEqualUnionRanks(
    const __gm__ Index *a, const __gm__ Index *b, Index ac, Index bc, uint32_t n,
    uint32_t &unionA, uint32_t &unionB)
{
    if (n == 32) {
        // Each lane owns one rank of the same certified near-equal row.
        // The two distinct entries bound a single interval of differing ranks.
        const uint32_t different = asc_ballot(ac != bc);
        const bool aFirst = asc_ballot(ac < bc) != 0;
        const uint32_t firstDiff = __builtin_ctz(different);
        const uint32_t afterLast = 32U - __builtin_clz(different);
        unionA = aFirst ? firstDiff : afterLast;
        unionB = aFirst ? afterLast : firstDiff;
        return;
    }
    uint32_t onlyA = 0;
    uint32_t onlyB = 0;
    ExclusiveRanks(a, b, n, onlyA, onlyB);
    const bool aFirst = a[onlyA] < b[onlyB];
    unionA = onlyA + static_cast<uint32_t>(!aFirst);
    unionB = onlyB + static_cast<uint32_t>(aFirst);
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool ResolveShortNearEqualUnionRanks(
    Index ac, Index bc, uint32_t width, uint32_t &unionA, uint32_t &unionB)
{
    const uint32_t warpLane = threadIdx.x & (LANES_PER_SIMT_WARP - 1);
    const uint32_t subgroupBase = warpLane & ~(width - 1);
    const uint32_t mask = (1U << width) - 1U;
    // All lanes in the warp reach both votes. Restrict each to this row.
    const uint32_t different = (asc_ballot(ac != bc) >> subgroupBase) & mask;
    const uint32_t less = (asc_ballot(ac < bc) >> subgroupBase) & mask;
    if (different == 0) {
        return false;
    }
    const uint32_t first = __builtin_ctz(different);
    const uint32_t afterLast = LANES_PER_SIMT_WARP - __builtin_clz(different);
    unionA = less != 0 ? first : afterLast;
    unionB = less != 0 ? afterLast : first;
    return true;
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void StoreNearEqualRank(
    const SpGeamArgs &p, const __gm__ Index *ca, const __gm__ Index *cb,
    uint32_t out, uint32_t i, uint32_t j, uint32_t n, uint32_t unionA, uint32_t unionB)
{
    const uint32_t ai = i - static_cast<uint32_t>(j > unionB);
    const uint32_t bi = i - static_cast<uint32_t>(j > unionA);
    StoreUnion<Index, Complex>(p, out, j == unionB ? cb[bi] : ca[ai], ai, j != unionB, bi, j != unionA);
    if (j == n - 1) {
        const Index alast = ca[i];
        const Index blast = cb[i];
        StoreUnion<Index, Complex>(p, out + 1, alast > blast ? alast : blast, i, unionB != n, i, unionA != n);
    }
}

constexpr uint32_t NEAR_EQUAL_INPUT_WIDTH = 8;
constexpr uint32_t NEAR_EQUAL_OUTPUT_WIDTH = NEAR_EQUAL_INPUT_WIDTH + 1;
constexpr uint32_t NEAR_EQUAL_ROWS_PER_WARP = LANES_PER_SIMT_WARP / NEAR_EQUAL_INPUT_WIDTH;
// In a 512-lane VF, 14 warps process 56 full rows. Two more warps
// handle those rows' final output slots without mixing the two paths.
constexpr uint32_t NEAR_EQUAL_COMMON_WARPS = 14;
constexpr uint32_t NEAR_EQUAL_ROWS_PER_BLOCK = NEAR_EQUAL_COMMON_WARPS * NEAR_EQUAL_ROWS_PER_WARP;

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeNearEqualCommonSlots(
    const SpGeamArgs &p, uint32_t group, uint32_t warp, uint32_t lane)
{
    constexpr uint32_t width = NEAR_EQUAL_INPUT_WIDTH;
    const uint32_t rowInWarp = lane / width;
    const uint32_t slot = lane % width;
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint32_t firstRow = group * NEAR_EQUAL_ROWS_PER_BLOCK + warp * NEAR_EQUAL_ROWS_PER_WARP;
    const uint32_t step = p.groups * NEAR_EQUAL_ROWS_PER_BLOCK;
    for (uint32_t begin = firstRow; begin < p.rows; begin += step) {
        const uint32_t row = begin + rowInWarp;
        const uint32_t i = row * width + slot;
        Index ac = 0;
        Index bc = 0;
        if (row < p.rows) {
            ac = ca[i];
            bc = cb[i];
        }
        uint32_t unionA = 0;
        uint32_t unionB = 0;
        const bool haveRanks = ResolveShortNearEqualUnionRanks(ac, bc, width, unionA, unionB);
        if (row >= p.rows || !haveRanks) {
            continue;
        }
        const uint32_t a = i - static_cast<uint32_t>(slot > unionB);
        const uint32_t b = i - static_cast<uint32_t>(slot > unionA);
        const bool hasA = slot != unionB;
        const bool hasB = slot != unionA;
        const Index column = hasA ? ca[a] : cb[b];
        StoreUnion<Index, true>(p, row * NEAR_EQUAL_OUTPUT_WIDTH + slot, column, a, hasA, b, hasB);
    }
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeNearEqualFinalSlots(
    const SpGeamArgs &p, uint32_t group, uint32_t warp, uint32_t lane)
{
    const uint32_t localRow = (warp - NEAR_EQUAL_COMMON_WARPS) * LANES_PER_SIMT_WARP + lane;
    if (localRow >= NEAR_EQUAL_ROWS_PER_BLOCK) {
        return;
    }
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint32_t firstRow = group * NEAR_EQUAL_ROWS_PER_BLOCK + localRow;
    const uint32_t step = p.groups * NEAR_EQUAL_ROWS_PER_BLOCK;
    for (uint32_t row = firstRow; row < p.rows; row += step) {
        const uint32_t last = row * NEAR_EQUAL_INPUT_WIDTH + NEAR_EQUAL_INPUT_WIDTH - 1U;
        const Index a = ca[last];
        const Index b = cb[last];
        const uint32_t output = row * NEAR_EQUAL_OUTPUT_WIDTH + NEAR_EQUAL_OUTPUT_WIDTH - 1U;
        StoreUnion<Index, true>(p, output, a > b ? a : b, last, a >= b, last, b >= a);
    }
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeNearEqualComplexSlots(
    const SpGeamArgs &p, uint32_t group)
{
    const uint32_t warp = threadIdx.x / LANES_PER_SIMT_WARP;
    const uint32_t lane = threadIdx.x % LANES_PER_SIMT_WARP;
    if (warp < NEAR_EQUAL_COMMON_WARPS) {
        ComputeNearEqualCommonSlots<Index>(p, group, warp, lane);
    } else {
        ComputeNearEqualFinalSlots<Index>(p, group, warp, lane);
    }
}

template<typename Index, bool Complex>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_GROUPED_BLOCK) inline void ComputeNearEqual(
    SpGeamArgs p, uint32_t group)
{
    const uint32_t n = p.widthA;
    // General complex scales can require recovery for either exclusive entry.
    if (Complex && n == NEAR_EQUAL_INPUT_WIDTH && (p.alphaImag != 0.0f || p.betaImag != 0.0f)) {
        ComputeNearEqualComplexSlots<Index>(p, group);
        return;
    }
    const uint32_t size = static_cast<uint32_t>(p.rows) * n;
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    for (uint32_t i = group * LANES_PER_GROUPED_BLOCK + threadIdx.x; i < size;
        i += p.groups * LANES_PER_GROUPED_BLOCK) {
        const uint32_t j = i & (n - 1);
        const uint32_t first = i - j;
        const uint32_t out = i + (i >> p.inputShift);
        const auto *a = ca + first;
        const auto *b = cb + first;
        if constexpr (Complex) {
            const uint32_t warpFirst = i & ~(LANES_PER_SIMT_WARP - 1);
            if (n <= LANES_PER_SIMT_WARP / 2 && size - warpFirst >= LANES_PER_SIMT_WARP) {
                uint32_t unionA = 0;
                uint32_t unionB = 0;
                if (ResolveShortNearEqualUnionRanks(ca[i], cb[i], n, unionA, unionB)) {
                    StoreNearEqualRank<Index, Complex>(p, ca, cb, out, i, j, n, unionA, unionB);
                    continue;
                }
            }
        }
        const Index al = a[0];
        const Index bl = b[0];
        const Index ah = a[n - 1];
        const Index bh = b[n - 1];
        if (al != bl && ah != bh) {
            const bool aFirst = al < bl;
            if (j != 0) {
                const uint32_t ai = i - static_cast<uint32_t>(!aFirst);
                const uint32_t bi = i - static_cast<uint32_t>(aFirst);
                StoreUnion<Index, Complex>(p, out, ca[ai], ai, true, bi, true);
            } else {
                StoreUnion<Index, Complex>(p, out, aFirst ? al : bl, i, aFirst, i, !aFirst);
                StoreUnion<Index, Complex>(p, out + n, aFirst ? bh : ah, i + n - 1, !aFirst, i + n - 1, aFirst);
            }
            continue;
        }
        uint32_t unionA = 0;
        uint32_t unionB = 0;
        ResolveNearEqualUnionRanks(a, b, ca[i], cb[i], n, unionA, unionB);
        StoreNearEqualRank<Index, Complex>(p, ca, cb, out, i, j, n, unionA, unionB);
    }
}

// For disjoint rows the output rank is the input rank plus the number of
// smaller keys in the other row. Check the neighboring bound before using a
// predicted rank. A binary search handles any other ordering.
template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint32_t DisjointRank(
    const __gm__ Index *other, uint32_t width, uint32_t j, Index key, bool before)
{
    if (before) {
        if (j == 0 || other[j - 1] < key) {
            return j;
        }
        return static_cast<uint32_t>(LowerBound(other, 0, j, key));
    }
    if (j + 1 == width || key < other[j + 1]) {
        return j + 1;
    }
    return static_cast<uint32_t>(LowerBound(other, j + 1, width, key));
}

template<typename Index, bool Complex>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_GROUPED_BLOCK) inline void ComputeDisjoint(
    SpGeamArgs p, uint32_t group)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint32_t width = p.widthA;
    const uint32_t lanes = p.lanesPerRow;
    const uint32_t lane = threadIdx.x & (lanes - 1);
    const uint32_t tile = LANES_PER_GROUPED_BLOCK >> p.laneShift;
    for (uint32_t row = group * tile + (threadIdx.x >> p.laneShift); row < p.rows; row += p.groups * tile) {
        const uint32_t first = row * width;
        for (uint32_t j = lane; j < width; j += lanes) {
            const uint32_t i = first + j;
            const Index ac = ca[i];
            const Index bc = cb[i];
            const bool aFirst = ac < bc;
            const uint32_t out = 2U * first + j;
            const uint32_t a = DisjointRank(cb + first, width, j, ac, aFirst);
            const uint32_t b = DisjointRank(ca + first, width, j, bc, !aFirst);
            StoreUnion<Index, Complex>(p, out + a, ac, i, true, i, false);
            StoreUnion<Index, Complex>(p, out + b, bc, i, false, i, true);
        }
    }
}

template<typename Index>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void LoadGroupedRowBounds(
    const SpGeamArgs &p, uint32_t r, uint32_t &a, uint32_t &ae, uint32_t &b, uint32_t &be)
{
    if (p.regularInputs) {
        a = r * p.widthA;
        ae = a + p.widthA;
        b = r * p.widthB;
        be = b + p.widthB;
        return;
    }
    const auto *ra = reinterpret_cast<const __gm__ Index *>(p.rowA);
    const auto *rb = reinterpret_cast<const __gm__ Index *>(p.rowB);
    a = p.activeA ? static_cast<uint32_t>(ra[r] - p.base) : 0;
    ae = p.activeA ? static_cast<uint32_t>(ra[r + 1] - p.base) : 0;
    b = p.activeB ? static_cast<uint32_t>(rb[r] - p.base) : 0;
    be = p.activeB ? static_cast<uint32_t>(rb[r + 1] - p.base) : 0;
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeGroupedOppositeEnds(
    const SpGeamArgs &p, uint32_t lane, uint32_t out, uint32_t nc,
    uint32_t a, uint32_t ae, uint32_t b, uint32_t be, Index al, Index ah, Index bl, Index bh)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const uint32_t na = ae - a;
    const bool aFirst = al < bl;
    for (uint32_t j = lane; j + 1 < na; j += p.lanesPerRow) {
        const uint32_t ai = a + j + static_cast<uint32_t>(aFirst);
        const uint32_t bi = b + j + static_cast<uint32_t>(!aFirst);
        StoreUnion<Index, Complex>(p, out + 1 + j, ca[ai], ai, true, bi, true);
    }
    if (lane == 0) {
        StoreUnion<Index, Complex>(p, out, aFirst ? al : bl, a, aFirst, b, !aFirst);
    }
    if (lane == 1) {
        StoreUnion<Index, Complex>(p, out + nc - 1, aFirst ? bh : ah, ae - 1, !aFirst, be - 1, aFirst);
    }
}

// If two rows of length n have n+1 union entries, they differ in
// exactly one coordinate each. Matching immediate neighbors prove that
// the two unmatched entries occupy the same input rank.
template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool TryComputeGroupedSingleRank(
    const SpGeamArgs &p, uint32_t lane, uint32_t out, uint32_t a, uint32_t b, uint32_t na, Index al)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint32_t split = static_cast<uint32_t>(FirstGap(ca, a, a + na, al)) - a;
    uint32_t rank = na;
    if (!TryFindSingleDiffRank(ca + a, cb + b, na, split, rank)) {
        return false;
    }
    for (uint32_t j = lane; j < na; j += p.lanesPerRow) {
        const uint32_t ai = a + j;
        const uint32_t bi = b + j;
        if (j == rank) {
            const bool aLower = ca[ai] < cb[bi];
            StoreUnion<Index, Complex>(p, out + j + static_cast<uint32_t>(!aLower), ca[ai], ai, true, bi, false);
            StoreUnion<Index, Complex>(p, out + j + static_cast<uint32_t>(aLower), cb[bi], ai, false, bi, true);
        } else {
            StoreUnion<Index, Complex>(p, out + j + static_cast<uint32_t>(j > rank), ca[ai], ai, true, bi, true);
        }
    }
    return true;
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeGroupedDirect(
    const SpGeamArgs &p, uint32_t lane, uint32_t out, uint32_t nc,
    uint32_t a, uint32_t ae, uint32_t b, uint32_t be, Index al, Index ah, Index bl, Index bh, Index lo)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint32_t na = ae - a;
    const uint32_t nb = be - b;
    for (uint32_t j = lane; j < nc; j += p.lanesPerRow) {
        const Index key = nc == na ? ca[a + j] : (nc == nb ? cb[b + j] : static_cast<Index>(lo + j));
        const uint32_t ai = nc == na ? a + j : FindColumn(ca, a, ae, al, ah, key);
        const uint32_t bi = nc == nb ? b + j : FindColumn(cb, b, be, bl, bh, key);
        StoreUnion<Index, Complex>(p, out + j, key, ai, ai != ae, bi, bi != be);
    }
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool TryComputeGroupedNearEqual(
    const SpGeamArgs &p, uint32_t lane, uint32_t out, uint32_t nc,
    uint32_t a, uint32_t ae, uint32_t b, uint32_t be, Index al, Index ah, Index bl, Index bh)
{
    const uint32_t na = ae - a;
    const uint32_t nb = be - b;
    // If each sorted input omits one union entry and both endpoints
    // differ, the missing entries must be opposite ends of the union.
    if (na + 1 == nc && nb + 1 == nc && al != bl && ah != bh) {
        ComputeGroupedOppositeEnds<Index, Complex>(p, lane, out, nc, a, ae, b, be, al, ah, bl, bh);
        return true;
    }
    if (na == nb && nc == na + 1 && al == bl && ah == bh && na >= 8) {
        return TryComputeGroupedSingleRank<Index, Complex>(p, lane, out, a, b, na, al);
    }
    return false;
}

template<typename Index, bool Complex>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeGroupedRow(
    const SpGeamArgs &p, uint32_t lane, uint32_t out, uint32_t nc,
    uint32_t a, uint32_t ae, uint32_t b, uint32_t be)
{
    const auto *ca = reinterpret_cast<const __gm__ Index *>(p.colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(p.colB);
    const uint32_t na = ae - a;
    const uint32_t nb = be - b;
    if (na == 0 || nb == 0 || (na == nc && nb == nc)) {
        for (uint32_t j = lane; j < nc; j += p.lanesPerRow) {
            const Index key = na != 0 ? ca[a + j] : cb[b + j];
            StoreUnion<Index, Complex>(p, out + j, key, a + j, na != 0, b + j, nb != 0);
        }
        return;
    }
    const Index al = ca[a];
    const Index ah = ca[ae - 1];
    const Index bl = cb[b];
    const Index bh = cb[be - 1];
    if (TryComputeGroupedNearEqual<Index, Complex>(p, lane, out, nc, a, ae, b, be, al, ah, bl, bh)) {
        return;
    }
    const Index lo = al < bl ? al : bl;
    const Index hi = ah > bh ? ah : bh;
    if (nc == na || nc == nb || static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo) == nc - 1) {
        ComputeGroupedDirect<Index, Complex>(p, lane, out, nc, a, ae, b, be, al, ah, bl, bh, lo);
    } else if (lane == 0) {
        MergeSerialRow32<Index, Complex>(p, a, ae, b, be, out);
    }
}

template<typename Index, bool Complex>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_GROUPED_BLOCK) inline void ComputeGrouped(
    SpGeamArgs p, uint32_t group)
{
    const auto *rc = reinterpret_cast<const __gm__ Index *>(p.rowC);
    const uint32_t lane = threadIdx.x & (p.lanesPerRow - 1);
    const uint32_t rowTile = LANES_PER_GROUPED_BLOCK >> p.laneShift;
    for (uint32_t r = group * rowTile + (threadIdx.x >> p.laneShift); r < p.rows; r += p.groups * rowTile) {
        const uint32_t out = p.uniformWidth != 0 ? r * p.uniformWidth : static_cast<uint32_t>(rc[r] - p.base);
        const uint32_t nc = p.uniformWidth != 0 ? p.uniformWidth : static_cast<uint32_t>(rc[r + 1] - p.base) - out;
        if (lane >= nc) {
            continue;
        }
        uint32_t a = 0;
        uint32_t ae = 0;
        uint32_t b = 0;
        uint32_t be = 0;
        LoadGroupedRowBounds<Index>(p, r, a, ae, b, be);
        ComputeGroupedRow<Index, Complex>(p, lane, out, nc, a, ae, b, be);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_SIMT_BLOCK) inline void ScanChunk(
    __gm__ uint64_t *counts, __gm__ uint64_t *totals, uint64_t first, uint64_t end, uint32_t group)
{
    uint64_t sum = 0;
    for (uint64_t r = first; r < end; ++r) {
        sum += counts[r];
        counts[r] = sum;
    }
    totals[group] = sum;
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint32_t CombineRowInfo(uint32_t a, uint32_t b)
{
    const uint32_t x = a & ROW_WIDTH_MASK;
    const uint32_t y = b & ROW_WIDTH_MASK;
    return ((a | b) & ~ROW_WIDTH_MASK) | (x > y ? x : y);
}

template<bool Packed>
struct PrefixType {
    using Type = uint64_t;
};

template<>
struct PrefixType<true> {
    using Type = uint32_t;
};

template<typename Index, bool Packed>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_SIMT_BLOCK) inline void FinishOffsets(
    const __gm__ uint64_t *counts, __gm__ uint64_t *totals, __gm__ Index *rowC,
    uint64_t first, uint64_t end, uint32_t group, uint32_t groups, int32_t base)
{
    // Sum earlier block totals across a warp. Each warp in this block needs
    // the same base, and every lane receives it from the butterfly reduction.
    typename PrefixType<Packed>::Type prefix = 0;
    uint32_t longest = 0;
    for (uint32_t i = threadIdx.x % LANES_PER_SIMT_WARP; i < group; i += LANES_PER_SIMT_WARP) {
        const uint64_t v = totals[i];
        prefix += Packed ? static_cast<uint32_t>(v) : v;
        if (Packed && group + 1 == groups) {
            longest = CombineRowInfo(longest, static_cast<uint32_t>(v >> 32));
        }
    }
    for (uint32_t mask = 1; mask < LANES_PER_SIMT_WARP; mask <<= 1) {
        prefix += asc_shfl_xor(prefix, mask);
        if (Packed && group + 1 == groups) {
            const uint32_t other = asc_shfl_xor(longest, mask);
            longest = CombineRowInfo(longest, other);
        }
    }
    if (threadIdx.x == 0) {
        if (group == 0) {
            rowC[0] = base;
        }
        if (group + 1 == groups) {
            const uint64_t last = totals[group];
            if (Packed) {
                const uint32_t finalMax = CombineRowInfo(static_cast<uint32_t>(last >> 32), longest);
                const uint32_t total = static_cast<uint32_t>(prefix + static_cast<uint32_t>(last));
                totals[groups] = (uint64_t(finalMax) << 32) | total;
            } else {
                totals[groups] = prefix + last;
            }
        }
    }
    for (uint64_t r = first + threadIdx.x; r < end; r += LANES_PER_SIMT_BLOCK) {
        rowC[r + 1] = static_cast<Index>(base + prefix + counts[r]);
    }
}

template<typename Index>
__aicore__ __attribute__((always_inline)) inline void DispatchCountPhase(
    SpGeamPhase phase, SpGeamArgs p, uint64_t first, uint64_t end, uint32_t group)
{
    auto *counts = reinterpret_cast<__gm__ uint64_t *>(p.workspace);
    if (phase == SpGeamPhase::COUNT_SCAN_SHIFTED) {
        asc_vf_call<CountScan<Index, false, true>>(dim3{32U}, p, first, end, group);
    } else if (phase == SpGeamPhase::COUNT_SCAN_SHORT) {
        asc_vf_call<CountScan<Index, true>>(dim3{32U}, p, first, end, group);
    } else if (phase == SpGeamPhase::COUNT_SCAN) {
        asc_vf_call<CountScan<Index>>(dim3{32U}, p, first, end, group);
    } else if (phase == SpGeamPhase::COUNT) {
        DispatchMerge<Index, false, false>(p, first, end);
    } else if (phase == SpGeamPhase::SCAN) {
        asc_vf_call<ScanChunk>(dim3{1U}, counts, counts + p.rows, first, end, group);
    } else if (p.packedTotals) {
        asc_vf_call<FinishOffsets<Index, true>>(dim3{LANES_PER_SIMT_BLOCK}, counts, counts + p.rows,
            reinterpret_cast<__gm__ Index *>(p.rowC), first, end, group, p.groups, p.base);
    } else {
        asc_vf_call<FinishOffsets<Index, false>>(dim3{LANES_PER_SIMT_BLOCK}, counts, counts + p.rows,
            reinterpret_cast<__gm__ Index *>(p.rowC), first, end, group, p.groups, p.base);
    }
}

constexpr uint32_t SUBSTITUTION_INPUT_WIDTH = 3U;
constexpr uint32_t SUBSTITUTION_OUTPUT_WIDTH = SUBSTITUTION_INPUT_WIDTH + 1U;

// Local to the VF. Only the individual addresses and scalars cross the launch boundary.
struct SpGeamComplexUnionArgs {
    uint64_t valA;
    uint64_t valB;
    uint64_t colC;
    uint64_t valC;
    float alphaReal;
    float alphaImag;
    float betaReal;
    float betaImag;
};

template<typename Index>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_GROUPED_BLOCK) inline void ComputeUniformComplex(
    uint64_t colA, uint64_t valA, uint64_t valB, uint64_t colC, uint64_t valC,
    float alphaReal, float alphaImag, float betaReal, float betaImag,
    uint32_t outputSize, uint32_t groups, uint32_t group)
{
    const SpGeamComplexUnionArgs p{valA, valB, colC, valC, alphaReal, alphaImag, betaReal, betaImag};
    const auto *columns = reinterpret_cast<const __gm__ Index *>(colA);
    const uint32_t step = groups * LANES_PER_GROUPED_BLOCK;
    for (uint32_t out = group * LANES_PER_GROUPED_BLOCK + threadIdx.x; out < outputSize; out += step) {
        StoreUnion<Index, true>(p, out, columns[out], out, true, out, true);
    }
}

template<typename Index>
__simt_vf__ __aicore__ __launch_bounds__(LANES_PER_GROUPED_BLOCK) inline void ComputeUniformSubstitutionComplex(
    uint64_t colA, uint64_t colB, uint64_t valA, uint64_t valB, uint64_t colC, uint64_t valC,
    float alphaReal, float alphaImag, float betaReal, float betaImag,
    uint32_t outputSize, uint32_t groups, uint32_t group)
{
    const SpGeamComplexUnionArgs p{valA, valB, colC, valC, alphaReal, alphaImag, betaReal, betaImag};
    const auto *ca = reinterpret_cast<const __gm__ Index *>(colA);
    const auto *cb = reinterpret_cast<const __gm__ Index *>(colB);
    const uint32_t step = groups * LANES_PER_GROUPED_BLOCK;
    for (uint32_t out = group * LANES_PER_GROUPED_BLOCK + threadIdx.x; out < outputSize; out += step) {
        const uint32_t first = (out / SUBSTITUTION_OUTPUT_WIDTH) * SUBSTITUTION_INPUT_WIDTH;
        const uint32_t rank = out % SUBSTITUTION_OUTPUT_WIDTH;
        uint32_t onlyA = 0;
        uint32_t onlyB = 0;
        ExclusiveRanks(ca + first, cb + first, SUBSTITUTION_INPUT_WIDTH, onlyA, onlyB);
        const bool aFirst = ca[first + onlyA] < cb[first + onlyB];
        const uint32_t unionA = onlyA + static_cast<uint32_t>(!aFirst);
        const uint32_t unionB = onlyB + static_cast<uint32_t>(aFirst);
        const uint32_t a = first + rank - static_cast<uint32_t>(rank > unionB);
        const uint32_t b = first + rank - static_cast<uint32_t>(rank > unionA);
        const bool hasA = rank != unionB;
        const bool hasB = rank != unionA;
        StoreUnion<Index, true>(p, out, hasA ? ca[a] : cb[b], a, hasA, b, hasB);
    }
}

template<typename Index>
__aicore__ __attribute__((always_inline)) inline void DispatchGroupedCompute(SpGeamArgs p, uint32_t group)
{
    if (p.inputShift != 0) {
        if (p.complex) {
            asc_vf_call<ComputeNearEqual<Index, true>>(dim3{LANES_PER_GROUPED_BLOCK}, p, group);
        } else {
            asc_vf_call<ComputeNearEqual<Index, false>>(dim3{LANES_PER_GROUPED_BLOCK}, p, group);
        }
        return;
    }
    if (p.complex && p.activeA && p.activeB && p.regularInputs && p.uniformWidth != 0 && p.widthA == p.widthB) {
        if (p.widthA == p.uniformWidth) {
            asc_vf_call<ComputeUniformComplex<Index>>(dim3{LANES_PER_GROUPED_BLOCK},
                p.colA, p.valA, p.valB, p.colC, p.valC,
                p.alphaReal, p.alphaImag, p.betaReal, p.betaImag, p.outputSize, p.groups, group);
            return;
        }
        // A four-entry union of two three-entry rows certifies a single
        // replacement. Bound per-output rank searches to these short rows.
        if (p.widthA == SUBSTITUTION_INPUT_WIDTH && p.uniformWidth == SUBSTITUTION_OUTPUT_WIDTH) {
            asc_vf_call<ComputeUniformSubstitutionComplex<Index>>(dim3{LANES_PER_GROUPED_BLOCK},
                p.colA, p.colB, p.valA, p.valB, p.colC, p.valC,
                p.alphaReal, p.alphaImag, p.betaReal, p.betaImag, p.outputSize, p.groups, group);
            return;
        }
    }
    const bool disjointFast = p.regularInputs && p.widthA > 0 && p.widthA <= 8 &&
        p.widthA == p.widthB && p.uniformWidth == 2U * p.widthA;
    if (disjointFast) {
        if (p.complex) {
            asc_vf_call<ComputeDisjoint<Index, true>>(dim3{LANES_PER_GROUPED_BLOCK}, p, group);
        } else {
            asc_vf_call<ComputeDisjoint<Index, false>>(dim3{LANES_PER_GROUPED_BLOCK}, p, group);
        }
        return;
    }
    if (p.complex) {
        asc_vf_call<ComputeGrouped<Index, true>>(dim3{LANES_PER_GROUPED_BLOCK}, p, group);
    } else {
        asc_vf_call<ComputeGrouped<Index, false>>(dim3{LANES_PER_GROUPED_BLOCK}, p, group);
    }
}

template<typename Index>
__aicore__ __attribute__((always_inline)) inline void DispatchComputePhase(
    SpGeamPhase phase, SpGeamArgs p, uint64_t first, uint64_t end, uint32_t group)
{
    if (phase == SpGeamPhase::COMPUTE_GROUPED) {
        DispatchGroupedCompute<Index>(p, group);
    } else if (phase == SpGeamPhase::COMPUTE_FLAT) {
        if (p.complex) {
            asc_vf_call<ComputeFlat<Index, true>>(dim3{LANES_PER_SIMT_BLOCK}, p, group);
        } else {
            asc_vf_call<ComputeFlat<Index, false>>(dim3{LANES_PER_SIMT_BLOCK}, p, group);
        }
    } else if (phase == SpGeamPhase::COMPUTE_WARP) {
        if (p.complex) {
            asc_vf_call<ComputeRows<Index, true>>(dim3{LANES_PER_SIMT_BLOCK}, p, group);
        } else {
            asc_vf_call<ComputeRows<Index, false>>(dim3{LANES_PER_SIMT_BLOCK}, p, group);
        }
    } else if (p.complex) {
        DispatchMerge<Index, true, true>(p, first, end);
    } else {
        DispatchMerge<Index, true, false>(p, first, end);
    }
}

template<typename Index>
__aicore__ inline void Dispatch(SpGeamPhase phase, SpGeamArgs p)
{
    const uint32_t group = AscendC::GetBlockIdx();
    const uint64_t width = (p.rows + p.groups - 1) / p.groups;
    const uint64_t first = group * width;
    const uint64_t end = first + width < p.rows ? first + width : p.rows;
    const bool isCount = phase == SpGeamPhase::COUNT_SCAN_SHIFTED || phase == SpGeamPhase::COUNT_SCAN_SHORT ||
        phase == SpGeamPhase::COUNT_SCAN || phase == SpGeamPhase::COUNT ||
        phase == SpGeamPhase::SCAN || phase == SpGeamPhase::OFFSETS;
    if (isCount) {
        DispatchCountPhase<Index>(phase, p, first, end, group);
    } else {
        DispatchComputePhase<Index>(phase, p, first, end, group);
    }
}

template<SpGeamPhase Phase>
__aicore__ inline void DispatchIndex(SpGeamArgs args)
{
    if (args.index64) {
        Dispatch<int64_t>(Phase, args);
    } else {
        Dispatch<int32_t>(Phase, args);
    }
}
} // namespace

// Distinct entry points preserve phase identities in device profiler traces.
extern "C" __global__ __aicore__ void spgeam_count(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::COUNT>(args);
}

extern "C" __global__ __aicore__ void spgeam_count_scan(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::COUNT_SCAN>(args);
}

extern "C" __global__ __aicore__ void spgeam_count_scan_short(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::COUNT_SCAN_SHORT>(args);
}

extern "C" __global__ __aicore__ void spgeam_count_scan_shifted(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::COUNT_SCAN_SHIFTED>(args);
}

extern "C" __global__ __aicore__ void spgeam_scan(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::SCAN>(args);
}

extern "C" __global__ __aicore__ void spgeam_offsets(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::OFFSETS>(args);
}

extern "C" __global__ __aicore__ void spgeam_compute(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::COMPUTE>(args);
}

extern "C" __global__ __aicore__ void spgeam_compute_warp(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::COMPUTE_WARP>(args);
}

extern "C" __global__ __aicore__ void spgeam_compute_flat(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::COMPUTE_FLAT>(args);
}

extern "C" __global__ __aicore__ void spgeam_compute_grouped(SpGeamArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchIndex<SpGeamPhase::COMPUTE_GROUPED>(args);
}

bool SpGeamLaunch(SpGeamPhase phase, const SpGeamArgs &args, void *stream)
{
    switch (phase) {
        case SpGeamPhase::COUNT_SCAN:
            spgeam_count_scan<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::COUNT_SCAN_SHORT:
            spgeam_count_scan_short<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::COUNT_SCAN_SHIFTED:
            spgeam_count_scan_shifted<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::COUNT:
            spgeam_count<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::SCAN:
            spgeam_scan<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::OFFSETS:
            spgeam_offsets<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::COMPUTE:
            spgeam_compute<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::COMPUTE_GROUPED:
            spgeam_compute_grouped<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::COMPUTE_FLAT:
            spgeam_compute_flat<<<args.groups, nullptr, stream>>>(args);
            break;
        case SpGeamPhase::COMPUTE_WARP:
            spgeam_compute_warp<<<args.groups, nullptr, stream>>>(args);
            break;
        default:
            return false;
    }
    return true;
}
