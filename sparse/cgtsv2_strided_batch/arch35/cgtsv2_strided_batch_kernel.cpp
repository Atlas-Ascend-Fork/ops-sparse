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


#include <limits>
#include <type_traits>

#include "acl/acl_rt.h"

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/math_functions.h"

#include "cgtsv2_strided_batch_kernel.h"
#include "log/log.h"

namespace {
using Complex = aclsparseComplex64;
constexpr uint32_t kThreads = 128;
constexpr int32_t kRowWords = 8;

struct Equation {
    Complex lower;
    Complex diagonal;
    Complex upper;
    Complex rhs;
};

__simt_callee__ inline bool IsZero(Complex value)
{
    return value.real == 0.0f && value.imag == 0.0f;
}

__simt_callee__ inline Complex SubProduct(Complex value, Complex factor, Complex input)
{
    if (IsZero(factor)) {
        return value;
    }
    return {
        fmaf(-factor.real, input.real, fmaf(factor.imag, input.imag, value.real)),
        fmaf(-factor.real, input.imag, fmaf(-factor.imag, input.real, value.imag)),
    };
}

__simt_callee__ inline Complex Multiply(Complex a, Complex b)
{
    return {
        fmaf(-a.imag, b.imag, a.real * b.real),
        fmaf(a.imag, b.real, a.real * b.imag),
    };
}

__simt_callee__ inline Complex DivideByReal(Complex numerator, float denominator)
{
    if (denominator == 0.0f) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        return {nan, nan};
    }
    return {numerator.real / denominator, numerator.imag / denominator};
}

__simt_callee__ inline Complex Divide(Complex a, Complex b)
{
    if (IsZero(b)) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        return {nan, nan};
    }
    if (b.imag == 0.0f) {
        return {a.real / b.real, a.imag / b.real};
    }
    if (b.real == 0.0f) {
        return {a.imag / b.imag, -a.real / b.imag};
    }

    // Smith's ratio avoids squaring the components of the denominator.
    // The ratio has magnitude at most one, but either FMA can add two
    // near-limit components. Scale both operands to preserve the quotient.
    const float numeratorMax = fmaxf(fabsf(a.real), fabsf(a.imag));
    const float denominatorMax = fmaxf(fabsf(b.real), fabsf(b.imag));
    constexpr float halfMax = std::numeric_limits<float>::max() * 0.5f;
    if (denominatorMax > 0x1p126f || numeratorMax > halfMax) {
        a = {a.real * 0.5f, a.imag * 0.5f};
        b = {b.real * 0.5f, b.imag * 0.5f};
    }
    if (fabsf(b.real) >= fabsf(b.imag)) {
        const float ratio = b.imag / b.real;
        const float denom = fmaf(b.imag, ratio, b.real);
        return DivideByReal({fmaf(a.imag, ratio, a.real), fmaf(-a.real, ratio, a.imag)}, denom);
    }
    const float ratio = b.real / b.imag;
    const float denom = fmaf(b.real, ratio, b.imag);
    return DivideByReal({fmaf(a.real, ratio, a.imag), fmaf(a.imag, ratio, -a.real)}, denom);
}

template <bool FastMedium>
__simt_callee__ inline Complex DivideForCr(Complex a, Complex b)
{
    if constexpr (FastMedium) {
        const float norm = fmaf(b.real, b.real, b.imag * b.imag);
        const bool inRange = (norm >= 0x1p-60f) & (norm <= 0x1p60f) &
            (fabsf(a.real) <= 0x1p60f) & (fabsf(a.imag) <= 0x1p60f);
        if (inRange) {
            const float scale = fdividef(1.0f, norm);
            return {
                fmaf(a.imag, b.imag, a.real * b.real) * scale,
                fmaf(-a.real, b.imag, a.imag * b.real) * scale,
            };
        }
    }
    return Divide(a, b);
}

template <typename Pointer>
__simt_callee__ inline Complex LoadComplex(Pointer ptr)
{
    return {ptr[0], ptr[1]};
}

template <typename Pointer>
__simt_callee__ inline void StoreComplex(Pointer ptr, Complex value)
{
    ptr[0] = value.real;
    ptr[1] = value.imag;
}

template <typename Pointer>
__simt_callee__ inline Equation LoadEquation(Pointer ptr)
{
    return {
        LoadComplex(ptr),
        LoadComplex(ptr + 2),
        LoadComplex(ptr + 4),
        LoadComplex(ptr + 6),
    };
}

template <typename Pointer>
__simt_callee__ inline void StoreEquation(Pointer ptr, const Equation& eq)
{
    StoreComplex(ptr, eq.lower);
    StoreComplex(ptr + 2, eq.diagonal);
    StoreComplex(ptr + 4, eq.upper);
    StoreComplex(ptr + 6, eq.rhs);
}

template <bool GM>
__simt_callee__ inline void SyncRows()
{
    if constexpr (GM) {
        asc_threadfence_block();
    }
    asc_syncthreads();
}

template <bool FastMedium, typename Pointer, typename Index>
__simt_callee__ inline void ReduceRow(Pointer work, Index row, Index distance, Index m)
{
    auto current = work + row * kRowWords;
    const auto original = LoadEquation(current);
    constexpr Complex zero{0.0f, 0.0f};
    Equation reduced{zero, original.diagonal, zero, original.rhs};
    if (row >= distance && !IsZero(original.lower)) {
        const auto left = LoadEquation(current - distance * kRowWords);
        const auto factor = DivideForCr<FastMedium>(original.lower, left.diagonal);
        reduced.lower = Multiply({-factor.real, -factor.imag}, left.lower);
        reduced.diagonal = SubProduct(reduced.diagonal, factor, left.upper);
        reduced.rhs = SubProduct(reduced.rhs, factor, left.rhs);
    }
    if (row + distance < m && !IsZero(original.upper)) {
        const auto right = LoadEquation(current + distance * kRowWords);
        const auto factor = DivideForCr<FastMedium>(original.upper, right.diagonal);
        reduced.upper = Multiply({-factor.real, -factor.imag}, right.upper);
        reduced.diagonal = SubProduct(reduced.diagonal, factor, right.lower);
        reduced.rhs = SubProduct(reduced.rhs, factor, right.rhs);
    }
    StoreEquation(current, reduced);
}

template <bool FastMedium, typename Pointer, typename Index>
__simt_callee__ inline Complex RestoreValue(Pointer work, Index row, Index distance, Index m)
{
    auto current = work + row * kRowWords;
    const auto eq = LoadEquation(current);
    const auto left = current - distance * kRowWords;
    auto rhs = SubProduct(eq.rhs, eq.lower, LoadComplex(left + 6));
    if (row + distance < m && !IsZero(eq.upper)) {
        rhs = SubProduct(rhs, eq.upper, LoadComplex(current + distance * kRowWords + 6));
    }
    return DivideForCr<FastMedium>(rhs, eq.diagonal);
}

template <bool FastMedium, typename Pointer, typename Index>
__simt_callee__ inline void RestoreRow(Pointer work, Index row, Index distance, Index m)
{
    const auto value = RestoreValue<FastMedium>(work, row, distance, m);
    StoreComplex(work + row * kRowWords + 6, value);
}

template <bool GM, bool FastMedium, bool FoldCr, typename Pointer, typename RowIndex>
__simt_callee__ inline void SolveCrLevels(
    Pointer slot,
    RowIndex tid,
    RowIndex localRows,
    RowIndex rows,
    RowIndex rowThreads
)
{
    // Surviving rows are multiples of 2*distance. The neighboring eliminated
    // rows stay untouched, so each level can update its survivors in place.
    RowIndex distance = 1;
    for (; distance < rows; distance *= 2) {
        if constexpr (FoldCr) {
            if (2 * distance >= rows) {
                break;
            }
        }
        const RowIndex step = 2 * distance;
        for (RowIndex row = tid * step; row < localRows; row += rowThreads * step) {
            ReduceRow<FastMedium>(slot, row, distance, rows);
        }
        SyncRows<GM>();
    }
    if (tid == 0 && localRows != 0) {
        if constexpr (FoldCr) {
            // At the top, one lane owns the reduction, root, and first restore.
            ReduceRow<FastMedium>(slot, RowIndex{0}, distance, rows);
        }
        const auto first = LoadEquation(slot);
        StoreComplex(slot + 6, DivideForCr<FastMedium>(first.rhs, first.diagonal));
        if constexpr (FoldCr) {
            RestoreRow<FastMedium>(slot, distance, distance, rows);
        }
    }
    SyncRows<GM>();

    for (distance /= 2; distance > (FoldCr ? 1 : 0); distance /= 2) {
        const RowIndex step = 2 * distance;
        for (RowIndex row = distance + tid * step; row < localRows; row += rowThreads * step) {
            RestoreRow<FastMedium>(slot, row, distance, rows);
        }
        SyncRows<GM>();
    }
}

template <bool GM, bool FastMedium, bool FoldCr, typename Pointer, typename RowIndex>
__simt_callee__ inline void WriteCrSolution(
    Pointer slot,
    __gm__ float* output,
    int64_t base,
    RowIndex tid,
    RowIndex localRows,
    RowIndex rows,
    RowIndex rowThreads,
    bool reuseSlot
)
{
    if constexpr (FoldCr) {
        // Odd rows only read the already stable even rows and can write
        // straight to GM rather than publishing a temporary UB solution.
        for (RowIndex row = 2 * tid; row < localRows; row += 2 * rowThreads) {
            StoreComplex(output + base + 2 * row, LoadComplex(slot + row * kRowWords + 6));
            if (row + 1 < localRows) {
                const auto value = RestoreValue<FastMedium>(slot, row + 1, RowIndex{1}, rows);
                StoreComplex(output + base + 2 * (row + 1), value);
            }
        }
        if (reuseSlot) {
            SyncRows<GM>();
        }
    } else {
        for (RowIndex row = tid; row < localRows; row += rowThreads) {
            StoreComplex(output + base + 2 * row, LoadComplex(slot + row * kRowWords + 6));
        }
        // All threads must finish reading this slot before it is reused.
        SyncRows<GM>();
    }
}

template <bool GM, uint32_t Threads, uint32_t PairRows = 0, bool FastMedium = false, bool FoldCr = false,
    typename Pointer>
__simt_callee__ inline void SolveSystems(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ float* x,
    Pointer work,
    int64_t m,
    int64_t batches,
    int64_t stride,
    uint32_t blocks
)
{
    constexpr bool Pair = PairRows != 0;
    // UB offsets and every active distance fit in 32 bits. Retain 64-bit
    // arithmetic for the GM fallback and for batch base/stride offsets.
    using RowIndex = std::conditional_t<GM, int64_t, int32_t>;
    const auto rows = static_cast<RowIndex>(m);
    constexpr auto kRowThreads = static_cast<RowIndex>(Threads);
    const int64_t group = Pair ? threadIdx.x / Threads : 0;
    const auto tid = static_cast<RowIndex>(Pair ? threadIdx.x % Threads : threadIdx.x);
    const int64_t block = blockIdx.x;
    const int64_t first = Pair ? batches * block / blocks : block;
    const int64_t last = Pair ? batches * (block + 1) / blocks : batches;
    const int64_t stepBatch = Pair ? 2 : blocks;
    auto slot = work + group * PairRows * kRowWords;
    constexpr Complex zero{0.0f, 0.0f};
    for (int64_t batchBase = first; batchBase < last; batchBase += stepBatch) {
        const int64_t batch = batchBase + group;
        // An inactive group still arrives at the block barriers.
        const RowIndex localRows = Pair && batch >= last ? 0 : rows;
        const int64_t base = 2 * batch * stride;
        for (RowIndex row = tid; row < localRows; row += kRowThreads) {
            const int64_t offset = base + 2 * row;
            const Equation eq{
                row == 0 ? zero : LoadComplex(dl + offset),
                LoadComplex(d + offset),
                row == m - 1 ? zero : LoadComplex(du + offset),
                LoadComplex(x + offset),
            };
            StoreEquation(slot + row * kRowWords, eq);
        }
        SyncRows<GM>();

        SolveCrLevels<GM, FastMedium, FoldCr>(slot, tid, localRows, rows, kRowThreads);
        WriteCrSolution<GM, FastMedium, FoldCr>(
            slot, x, base, tid, localRows, rows, kRowThreads, batchBase + stepBatch < last
        );
    }
}

constexpr uint32_t kMediumPairGroupThreads = 128;
constexpr uint32_t kPairThreads = 2 * kMediumPairGroupThreads;
constexpr uint32_t kShortPairGroupThreads = 64;
constexpr uint32_t kShortPairThreads = 2 * kShortPairGroupThreads;

__simt_vf__ __aicore__ __launch_bounds__(kThreads) inline void SolveInGm(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ float* x,
    __gm__ float* workspace,
    int32_t m,
    int32_t batches,
    int32_t stride,
    uint32_t blocks,
    uint64_t slotWords
)
{
    auto work = workspace + static_cast<uint64_t>(blockIdx.x) * slotWords;
    SolveSystems<true, kThreads>(dl, d, du, x, work, m, batches, stride, blocks);
}
constexpr uint32_t kShortGroup = 80;
constexpr uint32_t kShortThreads = 96;
constexpr int32_t kShortBatchThreshold = 512;

__simt_callee__ inline bool ValueInScaleRange(Complex value)
{
    return (fabsf(value.real) <= 0x1p60f) & (fabsf(value.imag) <= 0x1p60f);
}

__simt_callee__ inline void DivideShortPair(Complex pivot, Complex& upper, Complex& rhs)
{
    const float norm = fmaf(pivot.real, pivot.real, pivot.imag * pivot.imag);
    // A finite quotient can still overflow in a partial product with the inverse.
    const bool inRange = (norm >= 0x1p-60f) & (norm <= 0x1p60f) &
        ValueInScaleRange(upper) & ValueInScaleRange(rhs);
    if (norm != 0.0f && inRange) {
        const float inverseNorm = 1.0f / norm;
        const Complex inverse{pivot.real * inverseNorm, -pivot.imag * inverseNorm};
        upper = Multiply(upper, inverse);
        rhs = Multiply(rhs, inverse);
    } else {
        upper = Divide(upper, pivot);
        rhs = Divide(rhs, pivot);
    }
}

__simt_callee__ inline Equation LoadShortEquation(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ const float* x,
    int64_t word
)
{
    return {
        LoadComplex(dl + word),
        LoadComplex(d + word),
        LoadComplex(du + word),
        LoadComplex(x + word),
    };
}

__simt_callee__ inline void SolveShortBatches(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ float* x,
    __ubuf__ float* upperRows,
    __ubuf__ float* rhsRows,
    int32_t m,
    int32_t batches,
    int32_t stride,
    uint32_t blocks
)
{
    // Each lane owns one system. Rows at the same iteration share a
    // contiguous UB strip, and independent systems need no barriers.
    constexpr Complex zero{0.0f, 0.0f};
    const auto lane = static_cast<uint32_t>(threadIdx.x);
    if (lane >= kShortGroup) {
        return;
    }
    // Even batch ranges keep the last group from doubling a few cores' work.
    const int64_t first = static_cast<int64_t>(blockIdx.x) * batches / blocks;
    const int64_t end = (static_cast<int64_t>(blockIdx.x) + 1) * batches / blocks;
    for (int64_t batch = first + lane; batch < end; batch += kShortGroup) {
        const int64_t base = 2 * batch * stride;
        auto previousUpper = LoadComplex(du + base);
        auto previousRhs = LoadComplex(x + base);
        DivideShortPair(LoadComplex(d + base), previousUpper, previousRhs);
        StoreComplex(upperRows + 2 * lane, previousUpper);
        StoreComplex(rhsRows + 2 * lane, previousRhs);

        auto input = LoadShortEquation(dl, d, du, x, base + 2);
        for (int32_t row = 1; row < m - 1; ++row) {
            const int64_t nextWord = base + 2 * (row + 1);
            // The next input row does not depend on the current recurrence.
            const auto nextInput = LoadShortEquation(dl, d, du, x, nextWord);
            const auto pivot = SubProduct(input.diagonal, input.lower, previousUpper);
            auto rhs = SubProduct(input.rhs, input.lower, previousRhs);
            auto upper = input.upper;
            DivideShortPair(pivot, upper, rhs);
            const uint32_t slot = 2 * (row * kShortGroup + lane);
            StoreComplex(upperRows + slot, upper);
            StoreComplex(rhsRows + slot, rhs);
            previousUpper = upper;
            previousRhs = rhs;
            input = nextInput;
        }

        const auto lastPivot = SubProduct(input.diagonal, input.lower, previousUpper);
        auto lastRhs = SubProduct(input.rhs, input.lower, previousRhs);
        auto lastUpper = zero;
        DivideShortPair(lastPivot, lastUpper, lastRhs);
        auto next = SubProduct(lastRhs, lastUpper, zero);
        StoreComplex(x + base + 2 * (m - 1), next);

        for (int32_t row = m - 2; row >= 0; --row) {
            const uint32_t slot = 2 * (row * kShortGroup + lane);
            next = SubProduct(LoadComplex(rhsRows + slot), LoadComplex(upperRows + slot), next);
            StoreComplex(x + base + 2 * row, next);
        }
    }
}
template <int32_t Rows, uint32_t Threads, bool FoldCr = false, bool Pair = false, bool ShortBatches = false>
__simt_vf__ __aicore__ __launch_bounds__(Pair ? 2 * Threads : Threads) inline void SolveInUb(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ float* x,
    int32_t m,
    int32_t batches,
    int32_t stride,
    uint32_t blocks
)
{
    if constexpr (ShortBatches) {
        __ubuf__ float upperRows[CGTSV2_SHORT_ROWS * kShortGroup * 2];
        __ubuf__ float rhsRows[CGTSV2_SHORT_ROWS * kShortGroup * 2];
        SolveShortBatches(dl, d, du, x, upperRows, rhsRows, m, batches, stride, blocks);
    } else {
        // Static SIMT storage preserves the separate UB slot for each active group.
        __ubuf__ float work[(Pair ? 2 : 1) * Rows * kRowWords];
        SolveSystems<false, Threads, Pair ? Rows : 0, Rows == CGTSV2_MEDIUM_ROWS || FoldCr, FoldCr>(
            dl, d, du, x, work, m, batches, stride, blocks
        );
    }
}

struct SegmentTask {
    int32_t begin;
    int32_t end;
    int64_t base;
    int64_t boundaryWord;
};

__simt_callee__ inline SegmentTask GetSegmentTask(
    int64_t task,
    int32_t rows,
    int32_t stride,
    uint32_t segments
)
{
    const auto count = static_cast<int32_t>(segments);
    if (count <= 0) {
        return {};
    }
    const auto segment = static_cast<int32_t>(task % count);
    return {
        segment * rows / count,
        (segment + 1) * rows / count,
        2 * (task / count) * stride,
        4 * task,
    };
}

__simt_callee__ inline void ScaleSegmentInterior(
    Complex pivot,
    Complex& scaledLower,
    Complex& scaledUpper,
    Complex& scaledRhs
)
{
    const float norm = fmaf(pivot.real, pivot.real, pivot.imag * pivot.imag);
    const bool inRange = (norm >= 0x1p-60f) & (norm <= 0x1p60f) &
        ValueInScaleRange(scaledLower) & ValueInScaleRange(scaledUpper) & ValueInScaleRange(scaledRhs);
    if (inRange) {
        const float inverseNorm = fdividef(1.0f, norm);
        const Complex inverse{pivot.real * inverseNorm, -pivot.imag * inverseNorm};
        scaledLower = Multiply(scaledLower, inverse);
        scaledUpper = Multiply(scaledUpper, inverse);
        scaledRhs = Multiply(scaledRhs, inverse);
    } else {
        scaledLower = Divide(scaledLower, pivot);
        scaledUpper = Divide(scaledUpper, pivot);
        scaledRhs = Divide(scaledRhs, pivot);
    }
}

__simt_callee__ inline void EliminateSegment(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ const float* x,
    __gm__ float* workspace,
    uint64_t planeWords,
    const SegmentTask& segment
)
{
    const int64_t first = segment.base + 2 * segment.begin;
    const int64_t last = segment.base + 2 * (segment.end - 1);
    auto leftDiagonal = LoadComplex(d + first);
    auto leftRhs = LoadComplex(x + first);
    auto link = LoadComplex(du + first);
    auto nextLower = LoadComplex(dl + first + 2);
    auto nextDiagonal = LoadComplex(d + first + 2);
    auto nextRhs = LoadComplex(x + first + 2);

    // The first row stays live while each interior row is eliminated from
    // both it and the next row. The last row becomes the second boundary.
    for (int64_t word = first + 2; word < last; word += 2) {
        auto scaledLower = nextLower;
        auto scaledUpper = LoadComplex(du + word);
        auto scaledRhs = nextRhs;
        const auto lower = LoadComplex(dl + word + 2);
        const auto inputDiagonal = LoadComplex(d + word + 2);
        const auto inputRhs = LoadComplex(x + word + 2);
        ScaleSegmentInterior(nextDiagonal, scaledLower, scaledUpper, scaledRhs);
        leftDiagonal = SubProduct(leftDiagonal, link, scaledLower);
        leftRhs = SubProduct(leftRhs, link, scaledRhs);
        link = IsZero(link) ? link : Multiply({-link.real, -link.imag}, scaledUpper);

        nextLower = IsZero(lower) ? lower : Multiply({-lower.real, -lower.imag}, scaledLower);
        nextDiagonal = SubProduct(inputDiagonal, lower, scaledUpper);
        nextRhs = SubProduct(inputRhs, lower, scaledRhs);
    }

    auto reducedLower = workspace + segment.boundaryWord;
    auto reducedDiagonal = reducedLower + planeWords;
    auto reducedUpper = reducedDiagonal + planeWords;
    auto reducedRhs = reducedUpper + planeWords;
    StoreComplex(reducedLower, LoadComplex(dl + first));
    StoreComplex(reducedLower + 2, nextLower);
    StoreComplex(reducedDiagonal, leftDiagonal);
    StoreComplex(reducedDiagonal + 2, nextDiagonal);
    StoreComplex(reducedUpper, link);
    StoreComplex(reducedUpper + 2, LoadComplex(du + last));
    StoreComplex(reducedRhs, leftRhs);
    StoreComplex(reducedRhs + 2, nextRhs);
}

__simt_vf__ __aicore__ __launch_bounds__(CGTSV2_SEGMENT_THREADS) inline void PrepareSegments(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ const float* x,
    __gm__ float* workspace,
    uint64_t planeWords,
    int32_t rows,
    int32_t batches,
    int32_t stride,
    uint32_t segments,
    uint32_t blocks
)
{
    const int64_t tasks = static_cast<int64_t>(batches) * segments;
    const int64_t first = tasks * blockIdx.x / blocks;
    const int64_t end = tasks * (static_cast<int64_t>(blockIdx.x) + 1) / blocks;
    for (int64_t task = first + threadIdx.x; task < end; task += CGTSV2_SEGMENT_THREADS) {
        const auto segment = GetSegmentTask(task, rows, stride, segments);
        EliminateSegment(dl, d, du, x, workspace, planeWords, segment);
    }
}

__simt_callee__ inline void ReconstructSegment(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ float* x,
    __gm__ const float* solved,
    __ubuf__ float* upperArray,
    __ubuf__ float* rhsArray,
    const SegmentTask& segment
)
{
    constexpr Complex zero{0.0f, 0.0f};
    constexpr uint32_t kRowStride = 2 * CGTSV2_SEGMENT_THREADS;
    const auto left = LoadComplex(solved + segment.boundaryWord);
    const auto right = LoadComplex(solved + segment.boundaryWord + 2);
    const int64_t first = segment.base + 2 * segment.begin;
    const int64_t last = segment.base + 2 * (segment.end - 1);
    StoreComplex(x + first, left);
    StoreComplex(x + last, right);

    if (first + 2 == last) {
        return;
    }
    Complex previousUpper = zero;
    Complex previousRhs = left;
    auto input = LoadShortEquation(dl, d, du, x, first + 2);
    for (int64_t word = first + 2; word < last; word += 2) {
        const auto nextInput = LoadShortEquation(dl, d, du, x, word + 2);
        const auto pivot = SubProduct(input.diagonal, input.lower, previousUpper);
        auto rhs = SubProduct(input.rhs, input.lower, previousRhs);
        auto upper = input.upper;
        if (word + 2 == last) {
            rhs = SubProduct(rhs, upper, right);
            upper = zero;
        }
        auto unused = zero;
        ScaleSegmentInterior(pivot, unused, upper, rhs);
        const auto slot = static_cast<uint32_t>((word - first) / 2 - 1) * kRowStride;
        StoreComplex(upperArray + slot, upper);
        StoreComplex(rhsArray + slot, rhs);
        previousUpper = upper;
        previousRhs = rhs;
        input = nextInput;
    }

    Complex next = zero;
    for (int64_t word = last - 2; word > first; word -= 2) {
        const auto slot = static_cast<uint32_t>((word - first) / 2 - 1) * kRowStride;
        next = SubProduct(LoadComplex(rhsArray + slot), LoadComplex(upperArray + slot), next);
        StoreComplex(x + word, next);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(CGTSV2_SEGMENT_THREADS) inline void SolveSegmentInteriors(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ float* x,
    __gm__ const float* solved,
    int32_t rows,
    int32_t batches,
    int32_t stride,
    uint32_t segments,
    uint32_t blocks
)
{
    __ubuf__ float upperArray[2 * CGTSV2_SEGMENT_ROWS * CGTSV2_SEGMENT_THREADS];
    __ubuf__ float rhsArray[2 * CGTSV2_SEGMENT_ROWS * CGTSV2_SEGMENT_THREADS];
    const uint32_t laneWord = 2 * threadIdx.x;
    const int64_t tasks = static_cast<int64_t>(batches) * segments;
    const int64_t first = tasks * blockIdx.x / blocks;
    const int64_t end = tasks * (static_cast<int64_t>(blockIdx.x) + 1) / blocks;
    for (int64_t task = first + threadIdx.x; task < end; task += CGTSV2_SEGMENT_THREADS) {
        const auto segment = GetSegmentTask(task, rows, stride, segments);
        ReconstructSegment(
            dl,
            d,
            du,
            x,
            solved,
            upperArray + laneWord,
            rhsArray + laneWord,
            segment
        );
    }
}

struct LocalSegmentInput {
    __ubuf__ float* cache;
    __gm__ const float* lower;
    __gm__ const float* diagonal;
    __gm__ const float* upper;
    __gm__ const float* rhs;
    int64_t base;
    int32_t rows;
};

template <bool Shared>
__simt_callee__ inline Equation ReadLocalEquation(const LocalSegmentInput& source, int32_t row)
{
    if constexpr (Shared) {
        constexpr Complex zero{0.0f, 0.0f};
        const int64_t word = source.base + 2 * row;
        return {
            row == 0 ? zero : LoadComplex(source.lower + word),
            LoadComplex(source.diagonal + word),
            row + 1 == source.rows ? zero : LoadComplex(source.upper + word),
            LoadComplex(source.rhs + word),
        };
    }
    return LoadEquation(source.cache + row * kRowWords);
}

template <bool Shared, bool CacheFactors>
__simt_callee__ inline void EliminateLocalSegment(
    const LocalSegmentInput& input,
    __ubuf__ float* boundary,
    int32_t begin,
    int32_t end
)
{
    constexpr Complex zero{0.0f, 0.0f};
    const auto first = ReadLocalEquation<Shared>(input, begin);
    auto leftDiagonal = Shared ? zero : first.diagonal;
    auto leftRhs = Shared ? zero : first.rhs;
    auto link = first.upper;
    auto current = ReadLocalEquation<Shared>(input, begin + 1);

    if constexpr (Shared) {
        if (begin + 2 == end) {
            current.diagonal = zero;
            current.rhs = zero;
        }
    }
    for (int32_t row = begin + 1; row < end - 1; ++row) {
        auto scaledLower = current.lower;
        auto scaledUpper = current.upper;
        auto scaledRhs = current.rhs;
        ScaleSegmentInterior(current.diagonal, scaledLower, scaledUpper, scaledRhs);
        if constexpr (CacheFactors) {
            // This normalized row keeps the left endpoint as a symbolic unknown.
            auto interior = input.cache + row * kRowWords;
            StoreComplex(interior, scaledLower);
            StoreComplex(interior + 4, scaledUpper);
            StoreComplex(interior + 6, scaledRhs);
        }
        leftDiagonal = SubProduct(leftDiagonal, link, scaledLower);
        leftRhs = SubProduct(leftRhs, link, scaledRhs);
        if (!IsZero(link)) {
            link = Multiply({-link.real, -link.imag}, scaledUpper);
        }
        const auto next = ReadLocalEquation<Shared>(input, row + 1);
        const auto lower = next.lower;
        const bool sharedEnd = Shared && row + 2 == end;
        current = {
            IsZero(lower) ? lower : Multiply({-lower.real, -lower.imag}, scaledLower),
            SubProduct(sharedEnd ? zero : next.diagonal, lower, scaledUpper),
            next.upper,
            SubProduct(sharedEnd ? zero : next.rhs, lower, scaledRhs),
        };
    }

    StoreEquation(boundary, {first.lower, leftDiagonal, link, leftRhs});
    StoreEquation(boundary + kRowWords, current);
}

template <bool Shared, bool CacheFactors>
__simt_callee__ inline void RestoreLocalSegment(
    __ubuf__ float* input,
    __ubuf__ const float* boundary,
    int32_t begin,
    int32_t end,
    bool ownsRight = true
)
{
    constexpr Complex zero{0.0f, 0.0f};
    const auto left = LoadComplex(boundary + 6);
    const auto right = LoadComplex(boundary + kRowWords + 6);
    StoreComplex(input + begin * kRowWords + 6, left);
    if (!Shared || ownsRight) {
        StoreComplex(input + (end - 1) * kRowWords + 6, right);
    }

    if constexpr (CacheFactors) {
        auto next = right;
        for (int32_t row = end - 2; row > begin; --row) {
            auto current = input + row * kRowWords;
            const auto rhs = SubProduct(LoadComplex(current + 6), LoadComplex(current), left);
            next = SubProduct(rhs, LoadComplex(current + 4), next);
            StoreComplex(current + 6, next);
        }
        return;
    }

    Complex previousUpper = zero;
    Complex previousRhs = left;
    for (int32_t row = begin + 1; row < end - 1; ++row) {
        auto current = input + row * kRowWords;
        const auto eq = LoadEquation(current);
        const auto pivot = SubProduct(eq.diagonal, eq.lower, previousUpper);
        auto rhs = SubProduct(eq.rhs, eq.lower, previousRhs);
        auto upper = eq.upper;
        if (row + 2 == end) {
            rhs = SubProduct(rhs, upper, right);
            upper = zero;
        }
        auto unused = zero;
        ScaleSegmentInterior(pivot, unused, upper, rhs);
        StoreComplex(current + 4, upper);
        StoreComplex(current + 6, rhs);
        previousUpper = upper;
        previousRhs = rhs;
    }

    Complex next = zero;
    for (int32_t row = end - 2; row > begin; --row) {
        auto current = input + row * kRowWords;
        next = SubProduct(LoadComplex(current + 6), LoadComplex(current + 4), next);
        StoreComplex(current + 6, next);
    }
}

__simt_callee__ inline void StoreNormalizedBoundary(__ubuf__ float* row, Equation eq)
{
    ScaleSegmentInterior(eq.diagonal, eq.lower, eq.upper, eq.rhs);
    StoreComplex(row, eq.lower);
    StoreComplex(row + 4, eq.upper);
    StoreComplex(row + 6, eq.rhs);
}

__simt_callee__ inline void ReduceNormalizedBoundary(
    __ubuf__ float* work,
    int32_t row,
    int32_t distance,
    int32_t rows
)
{
    constexpr Complex zero{0.0f, 0.0f};
    auto current = work + row * kRowWords;
    const auto lower = LoadComplex(current);
    const auto upper = LoadComplex(current + 4);
    Equation reduced{zero, {1.0f, 0.0f}, zero, LoadComplex(current + 6)};
    if (row >= distance && !IsZero(lower)) {
        const auto left = current - distance * kRowWords;
        reduced.lower = Multiply({-lower.real, -lower.imag}, LoadComplex(left));
        reduced.diagonal = SubProduct(reduced.diagonal, lower, LoadComplex(left + 4));
        reduced.rhs = SubProduct(reduced.rhs, lower, LoadComplex(left + 6));
    }
    if (row + distance < rows && !IsZero(upper)) {
        const auto right = current + distance * kRowWords;
        reduced.upper = Multiply({-upper.real, -upper.imag}, LoadComplex(right + 4));
        reduced.diagonal = SubProduct(reduced.diagonal, upper, LoadComplex(right));
        reduced.rhs = SubProduct(reduced.rhs, upper, LoadComplex(right + 6));
    }
    StoreNormalizedBoundary(current, reduced);
}

__simt_callee__ inline Complex ReadRestoredBoundary(
    __ubuf__ float* work,
    int32_t row,
    int32_t distance,
    int32_t rows
)
{
    auto current = work + row * kRowWords;
    auto rhs = SubProduct(
        LoadComplex(current + 6),
        LoadComplex(current),
        LoadComplex(current - distance * kRowWords + 6)
    );
    if (row + distance < rows) {
        rhs = SubProduct(rhs, LoadComplex(current + 4), LoadComplex(current + distance * kRowWords + 6));
    }
    return rhs;
}

__simt_callee__ inline void RestoreNormalizedBoundary(
    __ubuf__ float* work,
    int32_t row,
    int32_t distance,
    int32_t rows
)
{
    const auto value = ReadRestoredBoundary(work, row, distance, rows);
    StoreComplex(work + row * kRowWords + 6, value);
}

__simt_callee__ inline void WriteSharedSegment(
    __ubuf__ const float* input,
    Complex left,
    Complex right,
    __gm__ float* output,
    int32_t begin,
    int32_t end,
    bool ownsRight
)
{
    auto next = right;
    StoreComplex(output + 2 * begin, left);
    if (ownsRight) {
        StoreComplex(output + 2 * (end - 1), next);
    }
    for (int32_t row = end - 2; row > begin; --row) {
        auto current = input + row * kRowWords;
        const auto rhs = SubProduct(LoadComplex(current + 6), LoadComplex(current), left);
        next = SubProduct(rhs, LoadComplex(current + 4), next);
        StoreComplex(output + 2 * row, next);
    }
}

struct FusedSegmentGeometry {
    int32_t lane;
    int32_t segments;
    int32_t boundaryRows;
    int32_t begin;
    int32_t end;
    int64_t base;
    bool active;
};

template <int32_t FixedRows, bool Shared>
__simt_callee__ inline FusedSegmentGeometry GetFusedSegmentGeometry(
    int32_t m,
    int32_t batches,
    int32_t stride,
    uint32_t blocks,
    uint32_t group
)
{
    // Each group still covers every logical lane. Rotating the second
    // group places its first two logical warps on different schedulers.
    const uint32_t rawLane = threadIdx.x % kThreads;
    const uint32_t laneRotation = m > 384 ? group * (kThreads / 2) : 0;
    const auto lane = static_cast<int32_t>((rawLane + laneRotation) % kThreads);
    const int64_t first = static_cast<int64_t>(blockIdx.x) * batches / blocks;
    const int64_t endBatch = (static_cast<int64_t>(blockIdx.x) + 1) * batches / blocks;
    const int64_t batch = first + group;
    const bool active = batch < endBatch;
    const int64_t base = 2 * batch * stride;
    constexpr int32_t kShortSegment = 4;
    constexpr int32_t kLongSegment = 16;
    constexpr int32_t segmentLength = FixedRows == CGTSV2_MEDIUM_ROWS ? kLongSegment : CGTSV2_FUSED_SEGMENT_ROWS;
    // With shared endpoints, a 511-row system has 127 intervals and 128 equations
    // after condensation. The last interval absorbs the two remaining rows.
    constexpr int32_t kSharedSegments = 127;
    const int32_t segments = Shared ? kSharedSegments : (m + segmentLength - 1) / segmentLength;
    const int32_t boundaryRows = Shared ? segments + 1 : 2 * segments;
    const int32_t begin = Shared ? lane * kShortSegment : lane * m / segments;
    const int32_t end = Shared
        ? (lane + 1 == segments ? m : (lane + 1) * kShortSegment + 1)
        : (lane + 1) * m / segments;
    return {lane, segments, boundaryRows, begin, end, base, active};
}

template <bool Shared, bool CacheFactors>
__simt_callee__ inline void PrepareFusedSegments(
    const LocalSegmentInput& input,
    __ubuf__ float* groupBoundaries,
    const FusedSegmentGeometry& geometry
)
{
    constexpr auto kRowsPerWave = static_cast<int32_t>(kThreads);
    const int32_t lane = geometry.lane;
    const bool active = geometry.active;
    const int32_t segments = geometry.segments;
    const int32_t begin = geometry.begin;
    const int32_t end = geometry.end;
    if constexpr (!Shared) {
        for (int32_t row = lane; active && row < input.rows; row += kRowsPerWave) {
            StoreEquation(input.cache + row * kRowWords, ReadLocalEquation<true>(input, row));
        }
        asc_syncthreads();
    }

    if (active && lane < segments) {
        EliminateLocalSegment<Shared, CacheFactors>(
            input,
            groupBoundaries + 2 * lane * kRowWords,
            begin,
            end
        );
    }
    asc_syncthreads();
}

__simt_callee__ inline void AssembleSharedBoundaries(
    const LocalSegmentInput& input,
    __ubuf__ const float* groupBoundaries,
    __ubuf__ float* edgeData,
    const FusedSegmentGeometry& geometry
)
{
    constexpr Complex zero{0.0f, 0.0f};
    const int32_t lane = geometry.lane;
    const bool active = geometry.active;
    const int32_t segments = geometry.segments;
    const int32_t begin = geometry.begin;
    // Each compact equation receives the correction from each adjacent interval.
    constexpr Equation empty{zero, zero, zero, zero};
    if (active) {
        const auto left = lane == 0
            ? empty
            : LoadEquation(groupBoundaries + (2 * lane - 1) * kRowWords);
        const auto right = lane == segments
            ? empty
            : LoadEquation(groupBoundaries + 2 * lane * kRowWords);
        const int32_t row = lane == segments ? input.rows - 1 : begin;
        const auto word = input.base + 2 * row;
        const auto diagonal = LoadComplex(input.diagonal + word);
        const auto rhs = LoadComplex(input.rhs + word);
        const Equation reduced{
            left.lower,
            {
                diagonal.real + left.diagonal.real + right.diagonal.real,
                diagonal.imag + left.diagonal.imag + right.diagonal.imag,
            },
            right.upper,
            {
                rhs.real + left.rhs.real + right.rhs.real,
                rhs.imag + left.rhs.imag + right.rhs.imag,
            },
        };
        StoreNormalizedBoundary(edgeData + lane * kRowWords, reduced);
    }
    asc_syncthreads();
}

template <bool Shared>
__simt_callee__ inline void SolveFusedRoot(
    __ubuf__ float* edgeData,
    int32_t distance,
    int32_t boundaryRows,
    bool foldBoundary
)
{
    if constexpr (Shared) {
        ReduceNormalizedBoundary(edgeData, 0, distance, boundaryRows);
        RestoreNormalizedBoundary(edgeData, distance, distance, boundaryRows);
    } else {
        if (foldBoundary) {
            ReduceRow<true>(edgeData, 0, distance, boundaryRows);
        }
        const auto firstRow = LoadEquation(edgeData);
        StoreComplex(edgeData + 6, DivideForCr<true>(firstRow.rhs, firstRow.diagonal));
        if (foldBoundary) {
            RestoreRow<true>(edgeData, distance, distance, boundaryRows);
        }
    }
}

template <bool Shared>
__simt_callee__ inline void SolveFusedBoundaries(
    __ubuf__ float* edgeData,
    int32_t lane,
    int32_t boundaryRows,
    bool active,
    bool foldBoundary
)
{
    int32_t distance = 1;
    for (; distance < boundaryRows; distance *= 2) {
        if (foldBoundary && 2 * distance >= boundaryRows) {
            break;
        }
        const int32_t row = lane * (2 * distance);
        if (active && row < boundaryRows) {
            if constexpr (Shared) {
                ReduceNormalizedBoundary(edgeData, row, distance, boundaryRows);
            } else {
                ReduceRow<true>(edgeData, row, distance, boundaryRows);
            }
        }
        asc_syncthreads();
    }
    if (active && lane == 0) {
        SolveFusedRoot<Shared>(edgeData, distance, boundaryRows, foldBoundary);
    }
    asc_syncthreads();
    for (distance /= 2; distance > (foldBoundary ? 1 : 0); distance /= 2) {
        const int32_t row = distance + lane * (2 * distance);
        if (active && row < boundaryRows) {
            if constexpr (Shared) {
                RestoreNormalizedBoundary(edgeData, row, distance, boundaryRows);
            } else {
                RestoreRow<true>(edgeData, row, distance, boundaryRows);
            }
        }
        asc_syncthreads();
    }
}

template <bool Shared, bool CacheFactors>
__simt_callee__ inline void RestoreFusedSegments(
    const LocalSegmentInput& input,
    __ubuf__ float* edgeData,
    __gm__ float* x,
    const FusedSegmentGeometry& geometry,
    bool foldBoundary
)
{
    constexpr auto kRowsPerWave = static_cast<int32_t>(kThreads);
    const int32_t lane = geometry.lane;
    const bool active = geometry.active;
    const int32_t segments = geometry.segments;
    const int32_t boundaryRows = geometry.boundaryRows;
    const int32_t begin = geometry.begin;
    const int32_t end = geometry.end;
    if constexpr (Shared) {
        if (active && lane < segments) {
            // The even endpoints are solved. Recompute the adjacent odd endpoint
            // from those values in each consuming lane to avoid another barrier.
            const auto left = lane % 2 == 0
                ? LoadComplex(edgeData + lane * kRowWords + 6)
                : ReadRestoredBoundary(edgeData, lane, 1, boundaryRows);
            const auto right = lane % 2 == 0
                ? ReadRestoredBoundary(edgeData, lane + 1, 1, boundaryRows)
                : LoadComplex(edgeData + (lane + 1) * kRowWords + 6);
            WriteSharedSegment(input.cache, left, right, x + input.base, begin, end, lane + 1 == segments);
        }
    } else {
        if (active && lane < segments) {
            if (foldBoundary) {
                // The lane rebuilding a segment owns its odd boundary value.
                RestoreRow<true>(edgeData, 2 * lane + 1, 1, boundaryRows);
            }
            RestoreLocalSegment<false, CacheFactors>(
                input.cache,
                edgeData + 2 * lane * kRowWords,
                begin,
                end,
                lane + 1 == segments
            );
        }
        asc_syncthreads();
        for (int32_t row = lane; active && row < input.rows; row += kRowsPerWave) {
            StoreComplex(x + input.base + 2 * row, LoadComplex(input.cache + row * kRowWords + 6));
        }
    }
}

template <int32_t FixedRows = 0, bool Shared = false>
__simt_vf__ __aicore__ __launch_bounds__(2 * kThreads) inline void SolveFusedPairedMedium(
    __gm__ const float* dl,
    __gm__ const float* d,
    __gm__ const float* du,
    __gm__ float* x,
    int32_t requestedRows,
    int32_t batches,
    int32_t stride,
    uint32_t blocks
)
{
    constexpr auto kRowsPerWave = static_cast<int32_t>(kThreads);
    const int32_t m = FixedRows == 0 ? requestedRows : FixedRows;
    constexpr bool kCacheFactors = FixedRows != 0;
    constexpr int32_t kRowCapacity = Shared ? FixedRows : CGTSV2_MEDIUM_ROWS;
    constexpr int32_t kBoundaryCapacity = Shared ? 3 * kRowsPerWave : CGTSV2_FUSED_BOUNDARY_ROWS;
    __ubuf__ float rows[2 * kRowCapacity * kRowWords];
    __ubuf__ float boundaries[2 * kBoundaryCapacity * kRowWords];
    const uint32_t group = threadIdx.x / kThreads;
    const auto geometry = GetFusedSegmentGeometry<FixedRows, Shared>(m, batches, stride, blocks, group);
    auto rowData = rows + group * kRowCapacity * kRowWords;
    auto groupBoundaries = boundaries + group * kBoundaryCapacity * kRowWords;
    auto edgeData = groupBoundaries + (Shared ? 2 * kRowsPerWave * kRowWords : 0);

    // Each group owns a separate input and boundary matrix in UB.
    const LocalSegmentInput input{rowData, dl, d, du, x, geometry.base, m};
    PrepareFusedSegments<Shared, kCacheFactors>(input, groupBoundaries, geometry);
    if constexpr (Shared) {
        AssembleSharedBoundaries(input, groupBoundaries, edgeData, geometry);
    }

    const bool foldBoundary = m > 384;
    SolveFusedBoundaries<Shared>(edgeData, geometry.lane, geometry.boundaryRows, geometry.active, foldBoundary);
    RestoreFusedSegments<Shared, kCacheFactors>(input, edgeData, x, geometry, foldBoundary);
}

template <auto Solver, uint32_t Threads>
__aicore__ inline void CallBatchedSolver(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    const Cgtsv2StridedBatchTilingData& tiling
)
{
    asc_vf_call<Solver>(
        dim3{Threads},
        reinterpret_cast<__gm__ const float*>(dl),
        reinterpret_cast<__gm__ const float*>(d),
        reinterpret_cast<__gm__ const float*>(du),
        reinterpret_cast<__gm__ float*>(x),
        tiling.rows,
        tiling.batches,
        tiling.stride,
        tiling.blocks
    );
}
} // namespace

extern "C" __global__ __aicore__ void cgtsv2_medium_fused_pair_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CallBatchedSolver<SolveFusedPairedMedium<>, 2 * kThreads>(dl, d, du, x, tiling);
}

extern "C" __global__ __aicore__ void cgtsv2_medium_fused_1024_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CallBatchedSolver<SolveFusedPairedMedium<CGTSV2_MEDIUM_ROWS>, 2 * kThreads>(dl, d, du, x, tiling);
}

extern "C" __global__ __aicore__ void cgtsv2_medium_fused_511_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CallBatchedSolver<SolveFusedPairedMedium<511, true>, 2 * kThreads>(dl, d, du, x, tiling);
}

extern "C" __global__ __aicore__ void cgtsv2_segment_prepare_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    GM_ADDR workspace,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<PrepareSegments>(
        dim3{CGTSV2_SEGMENT_THREADS},
        reinterpret_cast<__gm__ const float*>(dl),
        reinterpret_cast<__gm__ const float*>(d),
        reinterpret_cast<__gm__ const float*>(du),
        reinterpret_cast<__gm__ const float*>(x),
        reinterpret_cast<__gm__ float*>(workspace),
        tiling.planeBytes / sizeof(float),
        tiling.rows,
        tiling.batches,
        tiling.stride,
        tiling.segments,
        tiling.segmentBlocks
    );
}

extern "C" __global__ __aicore__ void cgtsv2_segment_reconstruct_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    GM_ADDR solved,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<SolveSegmentInteriors>(
        dim3{CGTSV2_SEGMENT_THREADS},
        reinterpret_cast<__gm__ const float*>(dl),
        reinterpret_cast<__gm__ const float*>(d),
        reinterpret_cast<__gm__ const float*>(du),
        reinterpret_cast<__gm__ float*>(x),
        reinterpret_cast<__gm__ const float*>(solved),
        tiling.rows,
        tiling.batches,
        tiling.stride,
        tiling.segments,
        tiling.segmentBlocks
    );
}

extern "C" __global__ __aicore__ void cgtsv2_short_batch_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CallBatchedSolver<SolveInUb<CGTSV2_SHORT_ROWS, kShortThreads, false, false, true>, kShortThreads>(
        dl, d, du, x, tiling
    );
}

extern "C" __global__ __aicore__ void cgtsv2_strided_pair_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CallBatchedSolver<SolveInUb<CGTSV2_MEDIUM_ROWS, kMediumPairGroupThreads, false, true>, kPairThreads>(
        dl, d, du, x, tiling
    );
}

extern "C" __global__ __aicore__ void cgtsv2_short_pair_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CallBatchedSolver<SolveInUb<CGTSV2_SHORT_ROWS, kShortPairGroupThreads, false, true>, kShortPairThreads>(
        dl, d, du, x, tiling
    );
}

extern "C" __global__ __aicore__ void cgtsv2_strided_batch_kernel(
    GM_ADDR dl,
    GM_ADDR d,
    GM_ADDR du,
    GM_ADDR x,
    GM_ADDR workspace,
    Cgtsv2StridedBatchTilingData tiling
)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto lower = reinterpret_cast<__gm__ const float*>(dl);
    auto diagonal = reinterpret_cast<__gm__ const float*>(d);
    auto upper = reinterpret_cast<__gm__ const float*>(du);
    auto rhs = reinterpret_cast<__gm__ float*>(x);
    if (tiling.ubBytes != 0 && tiling.rows <= CGTSV2_SHORT_ROWS) {
        asc_vf_call<SolveInUb<CGTSV2_SHORT_ROWS, kThreads>>(
            dim3{kThreads}, lower, diagonal, upper, rhs, tiling.rows, tiling.batches, tiling.stride, tiling.blocks
        );
    } else if (tiling.ubBytes != 0 && tiling.rows > 384 && tiling.rows <= 512) {
        asc_vf_call<SolveInUb<512, kThreads, true>>(
            dim3{kThreads},
            lower,
            diagonal,
            upper,
            rhs,
            tiling.rows,
            tiling.batches,
            tiling.stride,
            tiling.blocks
        );
    } else if (tiling.ubBytes != 0 && tiling.rows <= CGTSV2_MEDIUM_ROWS) {
        asc_vf_call<SolveInUb<CGTSV2_MEDIUM_ROWS, kThreads>>(
            dim3{kThreads}, lower, diagonal, upper, rhs, tiling.rows, tiling.batches, tiling.stride, tiling.blocks
        );
    } else if (tiling.ubBytes != 0) {
        constexpr uint32_t kLongThreads = 512;
        asc_vf_call<SolveInUb<CGTSV2_LONG_ROWS, kLongThreads>>(
            dim3{kLongThreads}, lower, diagonal, upper, rhs, tiling.rows, tiling.batches, tiling.stride, tiling.blocks
        );
    } else {
        auto work = reinterpret_cast<__gm__ float*>(workspace);
        asc_vf_call<SolveInGm>(dim3{kThreads}, lower, diagonal, upper, rhs, work,
            tiling.rows, tiling.batches, tiling.stride, tiling.blocks, tiling.slotBytes / sizeof(float));
    }
}

namespace {
// The existing GM_ADDR launch signature takes mutable byte pointers.
// Adapt read-only coefficients here. The SIMT solvers still receive const inputs.
uint8_t* KernelInputAddress(const uint8_t* input)
{
    return const_cast<uint8_t*>(input);
}

aclsparseStatus_t EnqueueSegmentedSolve(
    const uint8_t* lower,
    const uint8_t* diagonal,
    const uint8_t* upper,
    uint8_t* rhs,
    uint8_t* workspace,
    const Cgtsv2StridedBatchTilingData& tiling,
    aclrtStream stream
)
{
    auto* lowerAddress = KernelInputAddress(lower);
    auto* diagonalAddress = KernelInputAddress(diagonal);
    auto* upperAddress = KernelInputAddress(upper);
    auto* reducedLower = workspace;
    auto* reducedDiagonal = reducedLower + tiling.planeBytes;
    auto* reducedUpper = reducedDiagonal + tiling.planeBytes;
    auto* reducedRhs = reducedUpper + tiling.planeBytes;
    Cgtsv2StridedBatchTilingData reduced{};
    reduced.rows = static_cast<int32_t>(2 * tiling.segments);
    reduced.batches = tiling.batches;
    reduced.stride = reduced.rows;
    reduced.blocks = tiling.blocks;
    const auto reducedCapacity = reduced.rows <= CGTSV2_SHORT_ROWS ? CGTSV2_SHORT_ROWS : CGTSV2_MEDIUM_ROWS;
    reduced.ubBytes = static_cast<uint32_t>(reducedCapacity * CGTSV2_EQUATION_BYTES);

    cgtsv2_segment_prepare_kernel<<<tiling.segmentBlocks, nullptr, stream>>>(
        lowerAddress, diagonalAddress, upperAddress, rhs, reducedLower, tiling
    );
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseCgtsv2StridedBatch", "Segment preparation enqueue failed");
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    cgtsv2_strided_batch_kernel<<<reduced.blocks, nullptr, stream>>>(
        reducedLower, reducedDiagonal, reducedUpper, reducedRhs, nullptr, reduced
    );
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) {
        OP_LOGE("aclsparseCgtsv2StridedBatch", "Boundary solve enqueue failed");
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    cgtsv2_segment_reconstruct_kernel<<<tiling.segmentBlocks, nullptr, stream>>>(
        lowerAddress, diagonalAddress, upperAddress, rhs, reducedRhs, tiling
    );
    return ACL_SPARSE_STATUS_SUCCESS;
}

void EnqueueDirectSolve(
    const uint8_t* lower,
    const uint8_t* diagonal,
    const uint8_t* upper,
    uint8_t* rhs,
    void* workspace,
    const Cgtsv2StridedBatchTilingData& tiling,
    aclrtStream stream
)
{
    auto* lowerAddress = KernelInputAddress(lower);
    auto* diagonalAddress = KernelInputAddress(diagonal);
    auto* upperAddress = KernelInputAddress(upper);
    if (tiling.pairSystems && tiling.rows <= CGTSV2_SHORT_ROWS) {
        cgtsv2_short_pair_kernel<<<tiling.blocks, nullptr, stream>>>(
            lowerAddress,
            diagonalAddress,
            upperAddress,
            rhs,
            tiling
        );
    } else if (tiling.fusedPairSystems && tiling.rows == CGTSV2_MEDIUM_ROWS) {
        cgtsv2_medium_fused_1024_kernel<<<tiling.blocks, nullptr, stream>>>(lowerAddress, diagonalAddress, upperAddress, rhs, tiling);
    } else if (tiling.fusedPairSystems && tiling.rows == 511) {
        cgtsv2_medium_fused_511_kernel<<<tiling.blocks, nullptr, stream>>>(lowerAddress, diagonalAddress, upperAddress, rhs, tiling);
    } else if (tiling.fusedPairSystems) {
        cgtsv2_medium_fused_pair_kernel<<<tiling.blocks, nullptr, stream>>>(
            lowerAddress,
            diagonalAddress,
            upperAddress,
            rhs,
            tiling
        );
    } else if (tiling.pairSystems) {
        cgtsv2_strided_pair_kernel<<<tiling.blocks, nullptr, stream>>>(
            lowerAddress,
            diagonalAddress,
            upperAddress,
            rhs,
            tiling
        );
    } else if (tiling.ubBytes != 0 && tiling.rows <= CGTSV2_SHORT_ROWS && tiling.batches >= kShortBatchThreshold) {
        cgtsv2_short_batch_kernel<<<tiling.blocks, nullptr, stream>>>(lowerAddress, diagonalAddress, upperAddress, rhs, tiling);
    } else {
        cgtsv2_strided_batch_kernel<<<tiling.blocks, nullptr, stream>>>(
            lowerAddress,
            diagonalAddress,
            upperAddress,
            rhs,
            reinterpret_cast<uint8_t*>(workspace),
            tiling
        );
    }
}
} // namespace

aclsparseStatus_t LaunchCgtsv2StridedBatch(
    const aclsparseComplex64* dl,
    const aclsparseComplex64* d,
    const aclsparseComplex64* du,
    aclsparseComplex64* x,
    void* workspace,
    const Cgtsv2StridedBatchTilingData& tiling,
    aclrtStream stream
)
{
    static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    const auto* lower = reinterpret_cast<const uint8_t*>(dl);
    const auto* diagonal = reinterpret_cast<const uint8_t*>(d);
    const auto* upper = reinterpret_cast<const uint8_t*>(du);
    auto* rhs = reinterpret_cast<uint8_t*>(x);
    if (tiling.segments != 0) {
        auto* workspaceBytes = static_cast<uint8_t*>(workspace);
        const auto status = EnqueueSegmentedSolve(lower, diagonal, upper, rhs, workspaceBytes, tiling, stream);
        if (status != ACL_SPARSE_STATUS_SUCCESS) {
            return status;
        }
    } else {
        EnqueueDirectSolve(lower, diagonal, upper, rhs, workspace, tiling, stream);
    }
    const aclError error = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    if (error != ACL_SUCCESS) {
        OP_LOGE("aclsparseCgtsv2StridedBatch", "Kernel enqueue failed: %d", error);
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}
