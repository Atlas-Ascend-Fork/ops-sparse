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
 * \file ccsrgeam2_compute_kernel.cpp
 * \brief aclsparseCcsrgeam2 数值归并与 checked-tiles kernel 实现（仅 arch35 可用）。
 */

#include "ccsrgeam2_kernel_common.h"

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2MergePartitionedRow(
    Csrgeam2RowIter iter, int32_t out, int32_t outEnd, uint32_t lane,
    __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const int32_t size = outEnd - out;
    const int32_t sizeA = iter.endA - iter.beginA;
    const int32_t sizeB = iter.endB - iter.beginB;
    const auto slice = Csrgeam2Partition(iter, colA, colB, baseA, baseB, lane, false);
    int32_t offset = 0;
    if (size == sizeA || size == sizeB) {
        offset = size == sizeA ? slice.beginA - iter.beginA : slice.beginB - iter.beginB;
    } else if (size - sizeA == sizeB) {
        offset = (slice.beginA - iter.beginA) + (slice.beginB - iter.beginB);
    } else {
        const int32_t count = Csrgeam2CountRow(slice, colA, colB, baseA, baseB);
        offset = Csrgeam2WarpScan(count, lane) - count;
    }
    Ccsrgeam2MergeRow(slice.beginA, slice.endA, slice.beginB, slice.endB, out + offset,
                      colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta);
}

template <bool FixedRowTiles, bool ProbePairedSuffix>
__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2TryContiguousDisjoint(
    Csrgeam2RowIter row, int32_t out, int32_t outputLength, uint32_t lane,
    __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const int32_t firstA = colA[row.beginA] - baseA;
    const int32_t firstB = colB[row.beginB] - baseB;
    const int32_t lastA = colA[row.endA - 1] - baseA;
    const int32_t lastB = colB[row.endB - 1] - baseB;
    const int32_t first = firstA < firstB ? firstA : firstB;
    const int32_t last = lastA > lastB ? lastA : lastB;
    if (last - first != outputLength - 1) {
        return false;
    }
    if constexpr (FixedRowTiles && ProbePairedSuffix) {
        const int32_t lenA = row.endA - row.beginA;
        if (lenA == 4 * kCsrgeam2WarpSize && row.endB - row.beginB == lenA &&
            Ccsrgeam2WriteFourDisjointTiles(row.beginA, row.beginB, out, first, lane,
                colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta)) {
            return true;
        }
    }
    Ccsrgeam2WriteDisjointSpan(row.beginA, row.endA, out, first, baseA, baseC, lane, colA, valA, colC, valC, alpha);
    Ccsrgeam2WriteDisjointSpan(row.beginB, row.endB, out, first, baseB, baseC, lane, colB, valB, colC, valC, beta);
    return true;
}

template <bool ProbePairedSuffix, bool PackedSparse, bool FixedRowTiles>
__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2TryFastWarpRow(
    Csrgeam2RowIter row, int32_t out, int32_t outputLength, uint32_t lane,
    __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta, bool &shortPair)
{
    const int32_t lenA = row.endA - row.beginA;
    const int32_t lenB = row.endB - row.beginB;
    if (lenA == lenB && lenA == outputLength) {
        for (uint32_t i = lane; i < static_cast<uint32_t>(lenA); i += kCsrgeam2WarpSize) {
            const auto va = Ccsrgeam2Scale(alpha, valA, row.beginA + i);
            const auto vb = Ccsrgeam2Scale(beta, valB, row.beginB + i);
            Ccsrgeam2WriteValue(colC, valC, out + i, (colA[row.beginA + i] - baseA) + baseC,
                                {va.real + vb.real, va.imag + vb.imag});
        }
        return true;
    }
    if constexpr (PackedSparse) {
        if (lenA == kCsrgeam2WarpSize && lenB == lenA && outputLength == 2 * lenA &&
            Ccsrgeam2TryPackedWarp(row.beginA, row.beginB, outputLength, out, lane,
                colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta)) {
            return true;
        }
    }
    if (ProbePairedSuffix && lenA == lenB && lenA >= int32_t(2 * kCsrgeam2WarpSize) &&
        Ccsrgeam2TryPairedSuffix(row.beginA, row.beginB, lenA, outputLength, out, lane,
            colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta)) {
        return true;
    }
    const bool disjoint = outputLength - lenA == lenB;
    shortPair = !disjoint && lenA == lenB && static_cast<uint32_t>(lenA) <= kCsrgeam2WarpSize;
    if (shortPair && Ccsrgeam2TryShortRow(row.beginA, row.beginB, lenA, out, lane,
            colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta)) {
        return true;
    }
    if (lenA != 0 && lenB != 0 && disjoint) {
        return Ccsrgeam2TryContiguousDisjoint<FixedRowTiles, ProbePairedSuffix>(
            row, out, outputLength, lane, colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta);
    }
    return false;
}

template <bool ProbePairedSuffix, bool PackedSparse, bool FixedRowTiles>
__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2ComputeWarpRows(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *rowB, __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ const int32_t *rowC, __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta,
    int32_t start, int32_t end, uint32_t lanes, uint32_t lane)
{
    const uint32_t warps = lanes / kCsrgeam2WarpSize;
    for (int64_t r = int64_t(start) + threadIdx.x / kCsrgeam2WarpSize; r < end; r += warps) {
        int32_t out = rowC[r] - baseC;
        const int32_t outEnd = rowC[r + 1] - baseC;
        if (out == outEnd) {
            continue;
        }
        auto row = Csrgeam2LoadRow(rowA, rowB, 0, static_cast<int32_t>(r), baseA, baseB);
        bool shortPair = false;
        if (Ccsrgeam2TryFastWarpRow<ProbePairedSuffix, PackedSparse, FixedRowTiles>(
                row, out, outEnd - out, lane, colA, valA, colB, valB, colC, valC,
                baseA, baseB, baseC, alpha, beta, shortPair)) {
            continue;
        }
        const bool single = (row.endA == row.beginA) || (row.endB == row.beginB);
        if (single || ((row.endA - row.beginA == row.endB - row.beginB) && !shortPair)) {
            const uint32_t done = Ccsrgeam2WritePairedPrefix(row, out, single, lane,
                colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta);
            if (out == outEnd) {
                continue;
            }
            row.beginA += done;
            row.beginB += done;
        }
        Ccsrgeam2MergePartitionedRow(row, out, outEnd, lane, colA, valA, colB, valB, colC, valC,
                                     baseA, baseB, baseC, alpha, beta);
    }
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2ComputeLaneRows(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *rowB, __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ const int32_t *rowC, __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta,
    int32_t start, int32_t end, uint32_t lanes, uint32_t lane, uint32_t warpStart)
{
    for (int64_t first = int64_t(start) + warpStart; first < end; first += lanes) {
        const int64_t row = first + lane;
        int32_t a = 0;
        int32_t ae = 0;
        int32_t b = 0;
        int32_t be = 0;
        int32_t out = 0;
        int32_t outEnd = 0;
        bool split = false;
        if (row < end) {
            a = rowA[row] - baseA;
            ae = rowA[row + 1] - baseA;
            b = rowB[row] - baseB;
            be = rowB[row + 1] - baseB;
            out = rowC[row] - baseC;
            outEnd = rowC[row + 1] - baseC;
            split = (ae - a) + (be - b) >= 64;
            if (!split) {
                Ccsrgeam2MergeRow(a, ae, b, be, out, colA, valA, colB, valB, colC, valC,
                                  baseA, baseB, baseC, alpha, beta);
            }
        }
        uint32_t pending = asc_ballot(split ? 1 : 0);
        while (pending != 0) {
            const int32_t owner = __builtin_ctz(pending);
            const Csrgeam2RowIter iter{0, asc_shfl(a, owner), asc_shfl(ae, owner),
                                       asc_shfl(b, owner), asc_shfl(be, owner)};
            Ccsrgeam2MergePartitionedRow(iter, asc_shfl(out, owner), asc_shfl(outEnd, owner), lane,
                                         colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta);
            pending &= pending - 1;
        }
    }
}

template <bool ProbePairedSuffix, bool PackedSparse = false, bool FixedRowTiles = false>
__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2WideThreadsPerBlock) inline void Ccsrgeam2ComputeRows(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *rowB, __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ const int32_t *rowC, __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC, float ar, float ai, float br, float bi,
    int32_t start, int32_t end, uint32_t lanes, uint32_t cooperative)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const Ccsrgeam2Coefficient alpha{ar, ai};
    const Ccsrgeam2Coefficient beta{br, bi};
    if (ProbePairedSuffix || cooperative != 0) {
        Ccsrgeam2ComputeWarpRows<ProbePairedSuffix, PackedSparse, FixedRowTiles>(
            rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
            baseA, baseB, baseC, alpha, beta, start, end, lanes, lane);
        return;
    }
    Ccsrgeam2ComputeLaneRows(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                             baseA, baseB, baseC, alpha, beta, start, end, lanes, lane, threadIdx.x - lane);
}

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2WideThreadsPerBlock) inline void Ccsrgeam2ScaleEntries(
    __gm__ const int32_t *__restrict__ inCols, __gm__ const float *__restrict__ inVals,
    __gm__ int32_t *__restrict__ outCols, __gm__ float *__restrict__ outVals,
    uint32_t begin, uint32_t end, uint32_t lanes, int32_t baseDelta, float real, float imag)
{
    Ccsrgeam2ScaleEntriesLoop(inCols, inVals, outCols, outVals, begin, end, lanes, baseDelta, real, imag);
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void Ccsrgeam2ScaleEntriesPacked(
    __gm__ const int32_t *__restrict__ inCols, __gm__ const float *__restrict__ inVals,
    __gm__ int32_t *__restrict__ outCols, __gm__ float *__restrict__ outVals,
    uint32_t begin4, uint32_t end4, int32_t baseDelta, float real, float imag)
{
    using Int4 = int32_t __attribute__((vector_size(16)));
    using Float4 = float __attribute__((vector_size(16)));
    const Int4 bias{baseDelta, baseDelta, baseDelta, baseDelta};
    const auto *ic = reinterpret_cast<__gm__ const Int4 *>(inCols);
    auto *oc = reinterpret_cast<__gm__ Int4 *>(outCols);
    for (uint32_t g = begin4 + threadIdx.x; g < end4; g += 256) {
        oc[g] = ic[g] + bias;
    }
    const auto *iv = reinterpret_cast<__gm__ const Float4 *>(inVals);
    auto *ov = reinterpret_cast<__gm__ Float4 *>(outVals);
    const uint32_t vBegin = begin4 << 1;
    const uint32_t vEnd = end4 << 1;
    for (uint32_t g = vBegin + threadIdx.x; g < vEnd; g += 256) {
        const Float4 v = iv[g];
        ov[g] = Float4{real * v[0] - imag * v[1], real * v[1] + imag * v[0],
                       real * v[2] - imag * v[3], real * v[3] + imag * v[2]};
    }
}

template <bool ProbePairedSuffix, bool PackedSparse = false, bool FixedRowTiles = false>
__aicore__ inline void Ccsrgeam2LaunchRows(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta, int32_t start, int32_t end, uint32_t lanes)
{
    asc_vf_call<Ccsrgeam2ComputeRows<ProbePairedSuffix, PackedSparse, FixedRowTiles>>(dim3{lanes},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const float *)valA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ const int32_t *)rowC, (__gm__ int32_t *)colC, (__gm__ float *)valC,
        t.baseA, t.baseB, t.baseC, alpha.real, alpha.imag, beta.real, beta.imag, start, end, lanes, t.cooperative);
}

__aicore__ inline void Ccsrgeam2LaunchSingleOperandCompute(
    GM_ADDR colA, GM_ADDR valA, GM_ADDR colB, GM_ADDR valB, GM_ADDR colC, GM_ADDR valC,
    const Ccsrgeam2TilingData &t, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const bool useA = t.nnzB == 0;
    const uint32_t count = static_cast<uint32_t>(useA ? t.nnzA : t.nnzB);
    const GM_ADDR srcCol = useA ? colA : colB;
    const GM_ADDR srcVal = useA ? valA : valB;
    const auto scalar = useA ? alpha : beta;
    const int32_t delta = t.baseC - (useA ? t.baseA : t.baseB);
    const uintptr_t align16 = reinterpret_cast<uintptr_t>(srcCol) | reinterpret_cast<uintptr_t>(srcVal) |
                              reinterpret_cast<uintptr_t>(colC) | reinterpret_cast<uintptr_t>(valC);
    if (!(count & 3u) && !(align16 & 15u) && count >= 1024) {
        const uint32_t total4 = count >> 2;
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0u) {
            return;
        }
        const uint32_t block = AscendC::GetBlockIdx();
        const uint32_t span4 = (total4 + blocks - 1) / blocks;
        const uint32_t b4 = block * span4 < total4 ? block * span4 : total4;
        const uint32_t e4 = b4 + span4 < total4 ? b4 + span4 : total4;
        if (b4 < e4) {
            asc_vf_call<Ccsrgeam2ScaleEntriesPacked>(dim3{256},
                (__gm__ const int32_t *)srcCol, (__gm__ const float *)srcVal,
                (__gm__ int32_t *)colC, (__gm__ float *)valC, b4, e4, delta, scalar.real, scalar.imag);
        }
        return;
    }
    const uint32_t begin = static_cast<uint32_t>(AscendC::GetBlockIdx()) * t.itemsPerBlock;
    const uint32_t limit = begin + t.itemsPerBlock;
    const uint32_t end = limit < count ? limit : count;
    const uint32_t rounded = (t.itemsPerBlock + kCsrgeam2WarpSize - 1) & ~(kCsrgeam2WarpSize - 1);
    const uint32_t lanes = rounded < kCsrgeam2WideThreadsPerBlock ? rounded : kCsrgeam2WideThreadsPerBlock;
    asc_vf_call<Ccsrgeam2ScaleEntries>(dim3{lanes},
        (__gm__ const int32_t *)srcCol, (__gm__ const float *)srcVal,
        (__gm__ int32_t *)colC, (__gm__ float *)valC, begin, end, lanes, delta, scalar.real, scalar.imag);
}

extern "C" __global__ __aicore__ void ccsrgeam2_compute_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    if ((t.nnzA == 0) != (t.nnzB == 0)) {
        Ccsrgeam2LaunchSingleOperandCompute(colA, valA, colB, valB, colC, valC, t, alpha, beta);
        return;
    }
    Csrgeam2DispatcherBase dispatcher;
    dispatcher.m_ = t.m;
    dispatcher.rowsPerBlock_ = t.itemsPerBlock;
    int32_t start = 0;
    int32_t end = 0;
    uint32_t lanes = 0;
    dispatcher.ComputeRowRangeAndThreads(start, end, lanes);
    if (t.cooperative) {
        const int64_t oneWarpPerRow = static_cast<int64_t>(t.m) * kCsrgeam2WarpSize;
        const bool fullWarps = t.nnzA == oneWarpPerRow && t.nnzB == oneWarpPerRow &&
                               t.itemsPerBlock >= kCsrgeam2WideThreadsPerBlock / kCsrgeam2WarpSize;
        lanes = t.itemsPerBlock <= 128 ? (fullWarps ? 256u : 512u) : kCsrgeam2WideThreadsPerBlock;
    } else if (end - start >= 256) {
        lanes = 512;
    }
    Ccsrgeam2LaunchRows<false>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                               t, alpha, beta, start, end, lanes);
}

struct Ccsrgeam2RowLaunchState {
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    int32_t start = 0;
    int32_t end = 0;
    uint32_t lanes = 0;
};

__aicore__ inline Ccsrgeam2RowLaunchState Ccsrgeam2PrepareRowLaunch(const Ccsrgeam2TilingData &t)
{
    Ccsrgeam2RowLaunchState state;
    Ccsrgeam2ReadScalars(t, state.alpha, state.beta);
    Csrgeam2DispatcherBase dispatcher;
    dispatcher.m_ = t.m;
    dispatcher.rowsPerBlock_ = t.itemsPerBlock;
    dispatcher.ComputeRowRangeAndThreads(state.start, state.end, state.lanes);
    return state;
}

extern "C" __global__ __aicore__ void ccsrgeam2_compute_compact_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const auto s = Ccsrgeam2PrepareRowLaunch(t);
    Ccsrgeam2LaunchRows<false, true>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                                     t, s.alpha, s.beta, s.start, s.end, 512u);
}

extern "C" __global__ __aicore__ void ccsrgeam2_compute_wide_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const auto s = Ccsrgeam2PrepareRowLaunch(t);
    const uint32_t wideLanes = t.itemsPerBlock <= 128 ? 512u : kCsrgeam2WideThreadsPerBlock;
    Ccsrgeam2LaunchRows<true>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                              t, s.alpha, s.beta, s.start, s.end, wideLanes);
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2ShortRows(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *rowB, __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ const int32_t *rowC, __gm__ int32_t *colC, __gm__ float *valC, int32_t start, int32_t end,
    int32_t baseA, int32_t baseB, int32_t baseC, float ar, float ai, float br, float bi)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    for (int64_t r = int64_t(start) + threadIdx.x / kCsrgeam2WarpSize; r < end; r += 512 / kCsrgeam2WarpSize) {
        const auto row = Csrgeam2LoadRow(rowA, rowB, 0, static_cast<int32_t>(r), baseA, baseB);
        const int32_t length = row.endA - row.beginA;
        const int32_t out = rowC[r] - baseC;
        if (length == row.endB - row.beginB && static_cast<uint32_t>(length) <= kCsrgeam2WarpSize &&
            Ccsrgeam2TryShortRow(row.beginA, row.beginB, length, out, lane, colA, valA, colB, valB, colC, valC,
                                 baseA, baseB, baseC, {ar, ai}, {br, bi})) {
            continue;
        }
        if (lane == 0) {
            Ccsrgeam2MergeRow(row.beginA, row.endA, row.beginB, row.endB, out, colA, valA, colB, valB, colC, valC,
                              baseA, baseB, baseC, {ar, ai}, {br, bi});
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2AddMatchingEntries(
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const float *valB,
    __gm__ int32_t *colC, __gm__ float *valC, uint32_t begin, uint32_t end, int32_t baseDelta,
    float ar, float ai, float br, float bi)
{
    for (uint32_t i = begin + threadIdx.x; i < end; i += 512) {
        const auto a = Ccsrgeam2Scale({ar, ai}, valA, i);
        const auto b = Ccsrgeam2Scale({br, bi}, valB, i);
        Ccsrgeam2WriteValue(colC, valC, i, colA[i] + baseDelta, {a.real + b.real, a.imag + b.imag});
    }
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2CheckTileBlock(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, __gm__ uint32_t *flags,
    int32_t m, int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC,
    uint32_t outputLimit, uint32_t block, uint32_t rowsPerBlock)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t first = block * rowsPerBlock;
    const uint32_t end = first + rowsPerBlock < uint32_t(m) ? first + rowsPerBlock : uint32_t(m);
    const int64_t total = int64_t(rowC[m]) - baseC;
    bool bad = rowA[0] != baseA || rowB[0] != baseB || rowC[0] != baseC ||
               int64_t(rowA[m]) - baseA != nnzA || int64_t(rowB[m]) - baseB != nnzB ||
               total < 0 || total > outputLimit;
    constexpr uint32_t warps = 512 / kCsrgeam2WarpSize;
    for (uint32_t r = first + warp; !bad && r < end; r += warps) {
        const int32_t count = Csrgeam2CheckedRowCount(rowA, colA, rowB, colB, r, n, nnzA, nnzB, baseA, baseB, lane);
        const int32_t begin = rowC[r];
        bad = count < 0 || begin < baseC || int64_t(rowC[r + 1]) - begin != count;
    }
    __ubuf__ uint32_t warpFlags[warps];
    if (lane == 0) {
        warpFlags[warp] = bad;
    }
    asc_syncthreads();
    if (threadIdx.x == 0) {
        uint32_t any = 0;
        for (uint32_t i = 0; i < warps; ++i) {
            any |= warpFlags[i];
        }
        flags[block] = any;
    }
    asc_threadfence();
}

__aicore__ inline bool Ccsrgeam2TilesValid(GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB,
    GM_ADDR rowC, const Ccsrgeam2TilingData &t, const Ccsrgeam2CheckedTiles &check)
{
    auto *flags = reinterpret_cast<__gm__ uint32_t *>(check.workspace);
    const uint32_t blocks = AscendC::GetBlockNum();
    asc_vf_call<Ccsrgeam2CheckTileBlock>(dim3{512}, (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB, (__gm__ const int32_t *)rowC, flags,
        t.m, check.n, t.nnzA, t.nnzB, t.baseA, t.baseB, t.baseC, check.disjointOutputLimit,
        static_cast<uint32_t>(AscendC::GetBlockIdx()), t.itemsPerBlock);
    Ccsrgeam2SyncAllOrPipe(blocks);
    Ccsrgeam2InvalidateFlagLines(flags, blocks);
    for (uint32_t i = 0; i < blocks; ++i) {
        if (flags[i]) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void Ccsrgeam2RunShortTiles(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    const int32_t total = (reinterpret_cast<__gm__ const int32_t *>(rowC))[t.m] - t.baseC;
    if (t.nnzA == total && t.nnzB == total) {
        const uint32_t entries = static_cast<uint32_t>(total);
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0u) {
            return;
        }
        const uint32_t span = (entries + blocks - 1) / blocks;
        const uint32_t begin = AscendC::GetBlockIdx() * span;
        const uint32_t end = begin + span < entries ? begin + span : entries;
        asc_vf_call<Ccsrgeam2AddMatchingEntries>(dim3{512},
            (__gm__ const int32_t *)colA, (__gm__ const float *)valA, (__gm__ const float *)valB,
            (__gm__ int32_t *)colC, (__gm__ float *)valC, begin, end, t.baseC - t.baseA,
            alpha.real, alpha.imag, beta.real, beta.imag);
        return;
    }
    Csrgeam2DispatcherBase dispatcher;
    dispatcher.m_ = t.m;
    dispatcher.rowsPerBlock_ = t.itemsPerBlock;
    int32_t start = 0;
    int32_t end = 0;
    uint32_t lanes = 0;
    dispatcher.ComputeRowRangeAndThreads(start, end, lanes);
    asc_vf_call<Ccsrgeam2ShortRows>(dim3{512},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const float *)valA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ const int32_t *)rowC, (__gm__ int32_t *)colC, (__gm__ float *)valC, start, end,
        t.baseA, t.baseB, t.baseC, alpha.real, alpha.imag, beta.real, beta.imag);
}

extern "C" __global__ __aicore__ void ccsrgeam2_compute_short_tiles_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Ccsrgeam2RunShortTiles(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t);
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_short_tiles_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (Ccsrgeam2TilesValid(rowA, colA, rowB, colB, rowC, t, check)) {
        Ccsrgeam2RunShortTiles(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t);
    }
}

__aicore__ inline void Ccsrgeam2RunFixedTiles(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    const auto s = Ccsrgeam2PrepareRowLaunch(t);
    const uint32_t lanes = t.itemsPerBlock <= 128 ? 512u : kCsrgeam2WideThreadsPerBlock;
    Ccsrgeam2LaunchRows<true, false, true>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                                           t, s.alpha, s.beta, s.start, s.end, lanes);
}

extern "C" __global__ __aicore__ void ccsrgeam2_compute_fixed_tiles_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Ccsrgeam2RunFixedTiles(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t);
}

constexpr uint32_t kCcsrgeam2WideWidth = 4 * kCsrgeam2WarpSize;
constexpr uint32_t kCcsrgeam2WideThreads = 512;
constexpr uint32_t kCcsrgeam2LiteralPair = UINT32_MAX;

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2ProveWideRow(
    __gm__ const int32_t *colA, __gm__ const int32_t *colB, uint32_t baseA, uint32_t baseB,
    uint32_t n, uint32_t lane, bool disjoint, uint32_t &plan)
{
    const uint32_t a0 = uint32_t(colA[0]) - baseA;
    const uint32_t b0 = uint32_t(colB[0]) - baseB;
    const uint32_t first = a0 < b0 ? a0 : b0;
    const uint32_t last = a0 < b0 ? b0 : a0;
    constexpr uint32_t span = 2 * (kCcsrgeam2WideWidth - 1);
    if (last - first == uint32_t(disjoint) && n > span && last < n - span) {
        uint32_t mismatch = 0;
#pragma unroll
        for (uint32_t tile = 0; tile < 4; ++tile) {
            const uint32_t i = lane + tile * kCsrgeam2WarpSize;
            mismatch |= (uint32_t(colA[i]) - baseA) ^ (a0 + 2 * i);
            mismatch |= (uint32_t(colB[i]) - baseB) ^ (b0 + 2 * i);
        }
        if (!asc_ballot(mismatch != 0)) {
            plan = 2 * first + uint32_t(b0 < a0);
            return true;
        }
    }
    bool bad = false;
    for (uint32_t i = lane; i < kCcsrgeam2WideWidth; i += kCsrgeam2WarpSize) {
        const uint32_t a = uint32_t(colA[i]) - baseA;
        const uint32_t b = uint32_t(colB[i]) - baseB;
        const uint32_t low = a < b ? a : b;
        const uint32_t high = a < b ? b : a;
        bad |= high >= n || (a != b) != disjoint;
        if (i) {
            const uint32_t prevA = uint32_t(colA[i - 1]) - baseA;
            const uint32_t prevB = uint32_t(colB[i - 1]) - baseB;
            bad |= low <= prevA || low <= prevB;
        }
    }
    plan = kCcsrgeam2LiteralPair;
    return !asc_ballot(bad);
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2ProveHalfWideRow(
    __gm__ const int32_t *colA, __gm__ const int32_t *colB, uint32_t baseA, uint32_t baseB,
    uint32_t n, uint32_t lane, uint32_t &plan)
{
    constexpr uint32_t width = kCcsrgeam2WideWidth;
    constexpr uint32_t common = width / 2;
    const uint32_t first = uint32_t(colA[0]) - baseA;
    if (n >= 2 * width && first <= n - 2 * width) {
        const uint32_t mid = first + 2 * common;
        const uint32_t other = uint32_t(colB[common]) - baseB;
        const bool reverse = other < mid;
        const uint32_t delta = reverse ? UINT32_MAX : 1;
        uint32_t mismatch = 0;
#pragma unroll
        for (uint32_t tile = 0; tile < width / kCsrgeam2WarpSize; ++tile) {
            const uint32_t i = tile * kCsrgeam2WarpSize + lane;
            const uint32_t expected = first + 2 * i;
            mismatch |= (uint32_t(colA[i]) - baseA) ^ expected;
            mismatch |= (uint32_t(colB[i]) - baseB) ^ (expected + (i < common ? 0 : delta));
        }
        if (!asc_ballot(mismatch != 0)) {
            plan = 2 * first + uint32_t(reverse);
            return true;
        }
    }
    const Csrgeam2RowIter row{0, 0, int32_t(width), 0, int32_t(width)};
    plan = kCcsrgeam2LiteralPair;
    return Csrgeam2CountPairedRow<true>(row, colA, colB, baseA, baseB, lane, n) == 2 * width - common;
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2WideThreads) inline void Ccsrgeam2PlanWideBlock(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, __ubuf__ uint32_t *plans,
    __ubuf__ uint32_t *misses, __gm__ uint32_t *flags, uint32_t blocks, uint32_t block, uint32_t first, uint32_t end,
    uint32_t m, uint32_t n, uint32_t baseA, uint32_t baseB, uint32_t baseC, uint32_t limit, uint32_t outputWidth)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = threadIdx.x / kCsrgeam2WarpSize;
    constexpr uint32_t warps = kCcsrgeam2WideThreads / kCsrgeam2WarpSize;
    bool retry = uint64_t(m) * outputWidth > limit;
    for (uint32_t r = first + warp; !retry && r < end; r += warps) {
        const uint32_t input = r * kCcsrgeam2WideWidth;
        const uint32_t out = r * outputWidth;
        retry = uint32_t(rowA[r]) != input + baseA || uint32_t(rowB[r]) != input + baseB ||
                uint32_t(rowA[r + 1]) != input + kCcsrgeam2WideWidth + baseA ||
                uint32_t(rowB[r + 1]) != input + kCcsrgeam2WideWidth + baseB ||
                uint32_t(rowC[r]) != out + baseC || uint32_t(rowC[r + 1]) != out + outputWidth + baseC;
        if (!retry) {
            uint32_t plan = 0;
            if (outputWidth == kCcsrgeam2WideWidth + kCcsrgeam2WideWidth / 2) {
                retry = !Ccsrgeam2ProveHalfWideRow(colA + input, colB + input, baseA, baseB, n, lane, plan);
            } else {
                retry = !Ccsrgeam2ProveWideRow(colA + input, colB + input, baseA, baseB, n, lane,
                                               outputWidth != kCcsrgeam2WideWidth, plan);
            }
            if (lane == 0) {
                plans[r - first] = plan;
            }
        }
    }
    if (lane == 0) {
        misses[warp] = retry;
    }
    asc_syncthreads();
    if (threadIdx.x == 0) {
        uint32_t any = 0;
        for (uint32_t w = 0; w < warps; ++w) {
            any |= misses[w];
        }
        flags[block] = 0;
        flags[blocks + block] = any;
    }
    asc_threadfence();
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2StoreWidePair(
    __gm__ int32_t *colC, __gm__ float *valC, uint32_t dst, bool packed,
    uint32_t col0, uint32_t col1, Ccsrgeam2Coefficient left, Ccsrgeam2Coefficient right)
{
    if (packed) {
        const Ccsrgeam2PackedCols cols = {int32_t(col0), int32_t(col1)};
        const Ccsrgeam2PackedValues vals = {left.real, left.imag, right.real, right.imag};
        reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC + dst)[0] = cols;
        reinterpret_cast<__gm__ Ccsrgeam2PackedValues *>(valC + 2LL * dst)[0] = vals;
        return;
    }
    Ccsrgeam2WriteValue(colC, valC, dst, col0, left);
    Ccsrgeam2WriteValue(colC, valC, dst + 1, col1, right);
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2WriteWideLiteral(
    uint32_t i, uint32_t common, bool packed, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    __gm__ const int32_t *colA, __gm__ const int32_t *colB, __gm__ int32_t *colC, __gm__ float *valC,
    Ccsrgeam2Coefficient a, Ccsrgeam2Coefficient b)
{
    const uint32_t ca = uint32_t(colA[i]) - baseA;
    const uint32_t cb = uint32_t(colB[i]) - baseB;
    const bool reverse = cb < ca;
    const uint32_t low = reverse ? cb : ca;
    const uint32_t high = reverse ? ca : cb;
    if (common == kCcsrgeam2WideWidth) {
        Ccsrgeam2WriteValue(colC, valC, i, low + baseC, {a.real + b.real, a.imag + b.imag});
        return;
    }
    const auto left = reverse ? b : a;
    const auto right = reverse ? a : b;
    Ccsrgeam2StoreWidePair(colC, valC, 2 * i, packed, low + baseC, high + baseC, left, right);
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2WideThreads) inline void Ccsrgeam2WriteWideBlock(
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB,
    __gm__ const float *valB, __gm__ int32_t *colC, __gm__ float *valC, __ubuf__ const uint32_t *plans,
    uint32_t first, uint32_t end, uint32_t baseA, uint32_t baseB, uint32_t baseC, uint32_t outputWidth,
    float ar, float ai, float br, float bi)
{
    constexpr uint32_t width = kCcsrgeam2WideWidth;
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t common = 2 * width - outputWidth;
    const bool packed = !(reinterpret_cast<uintptr_t>(colC) & 7U) && !(reinterpret_cast<uintptr_t>(valC) & 15U);
    for (uint32_t r = first + warp; r < end; r += kCcsrgeam2WideThreads / kCsrgeam2WarpSize) {
        const uint32_t plan = plans[r - first];
        if (plan == kCcsrgeam2LiteralPair && common == width / 2) {
            const int32_t p = int32_t(r * width);
            const int32_t q = int32_t((r + 1) * width);
            int32_t dst = int32_t(r * outputWidth);
            Ccsrgeam2WritePairedPrefix({int32_t(r), p, q, p, q}, dst, false, lane,
                colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, {ar, ai}, {br, bi});
            continue;
        }
        const bool reverse = (plan & 1) != 0;
        for (uint32_t j = lane; j < width; j += kCsrgeam2WarpSize) {
            const uint32_t i = r * width + j;
            const auto a = Ccsrgeam2Scale({ar, ai}, valA, i);
            const auto b = Ccsrgeam2Scale({br, bi}, valB, i);
            if (plan == kCcsrgeam2LiteralPair) {
                Ccsrgeam2WriteWideLiteral(i, common, packed, baseA, baseB, baseC, colA, colB, colC, valC, a, b);
                continue;
            }
            const uint32_t low = (plan >> 1) + 2 * j;
            if (j < common) {
                Ccsrgeam2WriteValue(colC, valC, r * outputWidth + j, low + baseC, {a.real + b.real, a.imag + b.imag});
                continue;
            }
            const uint32_t outLow = low + baseC - uint32_t(common && reverse);
            const uint32_t dst = r * outputWidth + 2 * j - common;
            Ccsrgeam2StoreWidePair(colC, valC, dst, packed, outLow, outLow + 1, reverse ? b : a, reverse ? a : b);
        }
    }
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_fixed_tiles_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    AscendC::GlobalTensor<int32_t> endpoint;
    endpoint.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(rowC) + t.m);
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(endpoint);
    const int64_t total = int64_t(endpoint.GetValue(0)) - t.baseC;
    const bool half = total == t.nnzA + int64_t(t.nnzA) / 2;
    if (t.m >= 32768 && (half || total == t.nnzA || total == 2LL * t.nnzA)) {
        const uint32_t block = AscendC::GetBlockIdx();
        const uint32_t blocks = AscendC::GetBlockNum();
        const uint32_t first = block * t.itemsPerBlock;
        const uint32_t end = first + t.itemsPerBlock < uint32_t(t.m) ? first + t.itemsPerBlock : uint32_t(t.m);
        const uint32_t outputWidth = half ? (kCcsrgeam2WideWidth + kCcsrgeam2WideWidth / 2)
                                          : (total == t.nnzA ? kCcsrgeam2WideWidth : 2 * kCcsrgeam2WideWidth);
        __ubuf__ uint32_t plans[2 * kCsrgeam2WideThreadsPerBlock];
        __ubuf__ uint32_t misses[kCcsrgeam2WideThreads / kCsrgeam2WarpSize];
        auto *flags = reinterpret_cast<__gm__ uint32_t *>(check.workspace);
        asc_vf_call<Ccsrgeam2PlanWideBlock>(dim3{kCcsrgeam2WideThreads}, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, plans, misses, flags, blocks, block, first, end, t.m, check.n,
            t.baseA, t.baseB, t.baseC, check.disjointOutputLimit, outputWidth);
        Ccsrgeam2SyncAllOrPipe(blocks);
        AscendC::GlobalTensor<uint32_t> status;
        status.SetGlobalBuffer(flags + blocks);
        AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(status);
        bool retry = false;
        for (uint32_t i = 0; i < blocks; ++i) {
            retry |= flags[blocks + i] != 0;
        }
        if (!retry) {
            Ccsrgeam2Coefficient alpha{};
            Ccsrgeam2Coefficient beta{};
            Ccsrgeam2ReadScalars(t, alpha, beta);
            asc_vf_call<Ccsrgeam2WriteWideBlock>(dim3{kCcsrgeam2WideThreads}, (__gm__ const int32_t *)colA,
                (__gm__ const float *)valA, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
                (__gm__ int32_t *)colC, (__gm__ float *)valC, plans, first, end, t.baseA, t.baseB, t.baseC,
                outputWidth, alpha.real, alpha.imag, beta.real, beta.imag);
            return;
        }
    }
    if (Ccsrgeam2TilesValid(rowA, colA, rowB, colB, rowC, t, check)) {
        Ccsrgeam2RunFixedTiles(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2WideThreads) inline void Ccsrgeam2PlanWorkspaceRows(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, __gm__ uint32_t *work, uint32_t blocks,
    uint32_t block, uint32_t first, uint32_t end, uint32_t m, uint32_t n, uint32_t baseA, uint32_t baseB,
    uint32_t baseC, uint32_t limit, uint32_t outputWidth)
{
    constexpr uint32_t width = kCcsrgeam2WideWidth;
    constexpr uint32_t warps = kCcsrgeam2WideThreads / kCsrgeam2WarpSize;
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = threadIdx.x / kCsrgeam2WarpSize;
    bool retry = uint64_t(m) * outputWidth > limit;
    for (uint32_t r = first + warp; !retry && r < end; r += warps) {
        const uint32_t p = r * width;
        const uint32_t out = r * outputWidth;
        retry = uint32_t(rowA[r]) != p + baseA || uint32_t(rowA[r + 1]) != p + width + baseA ||
                uint32_t(rowB[r]) != p + baseB || uint32_t(rowB[r + 1]) != p + width + baseB ||
                uint32_t(rowC[r]) != out + baseC || uint32_t(rowC[r + 1]) != out + outputWidth + baseC;
        if (!retry) {
            uint32_t plan = 0;
            if (outputWidth == width + width / 2) {
                retry = !Ccsrgeam2ProveHalfWideRow(colA + p, colB + p, baseA, baseB, n, lane, plan);
            } else {
                retry = !Ccsrgeam2ProveWideRow(colA + p, colB + p, baseA, baseB, n, lane, outputWidth != width, plan);
            }
            if (!retry && !lane && r >= 2 * blocks) {
                work[r] = plan;
            }
        }
    }
    __ubuf__ uint32_t misses[warps];
    if (!lane) {
        misses[warp] = retry;
    }
    asc_syncthreads();
    if (!threadIdx.x) {
        uint32_t any = 0;
        for (uint32_t i = 0; i < warps; ++i) {
            any |= misses[i];
        }
        work[block] = 0;
        work[blocks + block] = any;
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2WideThreads) inline void Ccsrgeam2WriteWorkspaceRows(
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB,
    __gm__ const float *valB, __gm__ int32_t *colC, __gm__ float *valC, __gm__ const uint32_t *work,
    uint32_t blocks, uint32_t first, uint32_t end, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    uint32_t outputWidth, float ar, float ai, float br, float bi)
{
    constexpr uint32_t width = kCcsrgeam2WideWidth;
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t common = 2 * width - outputWidth;
    const bool packed = !(reinterpret_cast<uintptr_t>(colC) & 7U) && !(reinterpret_cast<uintptr_t>(valC) & 15U);
    for (uint32_t r = first + warp; r < end; r += kCcsrgeam2WideThreads / kCsrgeam2WarpSize) {
        const uint32_t plan = r < 2 * blocks ? kCcsrgeam2LiteralPair : work[r];
        if (plan == kCcsrgeam2LiteralPair) {
            const int32_t p = int32_t(r * width);
            const int32_t q = int32_t((r + 1) * width);
            int32_t dst = int32_t(r * outputWidth);
            Ccsrgeam2WritePairedPrefix({int32_t(r), p, q, p, q}, dst, false, lane,
                colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, {ar, ai}, {br, bi});
            continue;
        }
        const bool reverse = (plan & 1) != 0;
        for (uint32_t j = lane; j < width; j += kCsrgeam2WarpSize) {
            const uint32_t pos = r * width + j;
            const uint32_t coord = (plan >> 1) + 2 * j;
            const auto a = Ccsrgeam2Scale({ar, ai}, valA, pos);
            const auto b = Ccsrgeam2Scale({br, bi}, valB, pos);
            if (j < common) {
                Ccsrgeam2WriteValue(colC, valC, r * outputWidth + j, coord + baseC,
                                    {a.real + b.real, a.imag + b.imag});
                continue;
            }
            const uint32_t low = coord + baseC - uint32_t(common && reverse);
            const uint32_t dst = r * outputWidth + 2 * j - common;
            Ccsrgeam2StoreWidePair(colC, valC, dst, packed, low, low + 1, reverse ? b : a, reverse ? a : b);
        }
    }
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_workspace_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t first = block * t.itemsPerBlock;
    const uint32_t end = first + t.itemsPerBlock < uint32_t(t.m) ? first + t.itemsPerBlock : uint32_t(t.m);
    AscendC::GlobalTensor<int32_t> endpoint;
    endpoint.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(rowC) + t.m);
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(endpoint);
    const int64_t total = int64_t(endpoint.GetValue(0)) - t.baseC;
    const bool half = total == t.nnzA + int64_t(t.nnzA) / 2;
    bool proven = false;
    auto *work = reinterpret_cast<__gm__ uint32_t *>(check.workspace);
    uint32_t outputWidth = kCcsrgeam2WideWidth;
    if (half || total == t.nnzA || total == 2LL * t.nnzA) {
        outputWidth = half ? (outputWidth + kCcsrgeam2WideWidth / 2)
                           : (total == t.nnzA ? outputWidth : 2 * outputWidth);
        asc_vf_call<Ccsrgeam2PlanWorkspaceRows>(dim3{kCcsrgeam2WideThreads}, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, work, blocks, block, first, end, t.m, check.n,
            t.baseA, t.baseB, t.baseC, check.disjointOutputLimit, outputWidth);
        Ccsrgeam2SyncAllOrPipe(blocks);
        AscendC::GlobalTensor<uint32_t> status;
        status.SetGlobalBuffer(work + blocks);
        AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(status);
        proven = true;
        for (uint32_t b = 0; b < blocks; ++b) {
            proven &= work[blocks + b] == 0;
        }
    }
    if (!proven && !Ccsrgeam2TilesValid(rowA, colA, rowB, colB, rowC, t, check)) {
        return;
    }
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    if (proven) {
        asc_vf_call<Ccsrgeam2WriteWorkspaceRows>(dim3{kCcsrgeam2WideThreads}, (__gm__ const int32_t *)colA,
            (__gm__ const float *)valA, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
            (__gm__ int32_t *)colC, (__gm__ float *)valC, work, blocks, first, end, t.baseA, t.baseB,
            t.baseC, outputWidth, alpha.real, alpha.imag, beta.real, beta.imag);
    } else {
        Ccsrgeam2LaunchRows<true>(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC,
                                  t, alpha, beta, int32_t(first), int32_t(end), kCsrgeam2WideThreadsPerBlock);
    }
}

constexpr uint32_t kCcsrgeam2OverlapThreads = 512;
constexpr int32_t kCcsrgeam2OverlapWidth = kCsrgeam2WarpSize;
constexpr int32_t kCcsrgeam2OverlapHalf = kCcsrgeam2OverlapWidth / 2;
constexpr int32_t kCcsrgeam2OverlapSpan = kCcsrgeam2OverlapWidth + kCcsrgeam2OverlapHalf;
constexpr uint16_t kCcsrgeam2ReadPairedColumns = UINT16_MAX;

__simt_callee__ __attribute__((always_inline)) inline uint16_t Ccsrgeam2CheckOverlapPairs(
    int32_t a, int32_t b, int32_t lane, int32_t n)
{
    const uint32_t origin = uint32_t(asc_shfl(a, 0));
    const uint32_t expected = origin + 2u * uint32_t(lane);
    const uint32_t expectedB = expected + uint32_t(lane >= kCcsrgeam2OverlapHalf);
    const uint32_t mismatch = (uint32_t(a) ^ expected) | (uint32_t(b) ^ expectedB);
    const bool encodable = origin < UINT16_MAX - 1u && uint64_t(origin) + 63u < uint32_t(n);
    if (!asc_ballot(mismatch | uint32_t(!encodable))) {
        return uint16_t(origin + 1u);
    }
    const bool bounded = uint32_t(a) < uint32_t(n) && uint32_t(b) < uint32_t(n);
    const int32_t previousHigh = asc_shfl_up(a > b ? a : b, 1);
    const int32_t low = a < b ? a : b;
    const bool wrong = !bounded || ((lane < kCcsrgeam2OverlapHalf) != (a == b)) || (lane && low <= previousHigh);
    return asc_ballot(wrong) ? 0 : kCcsrgeam2ReadPairedColumns;
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2OverlapThreads) inline void Ccsrgeam2PlanOverlap(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, __gm__ uint32_t *flags, __gm__ uint16_t *plans,
    int32_t m, int32_t n, uint32_t outputLimit, uint32_t block, uint32_t rowsPerBlock)
{
    constexpr int32_t width = kCcsrgeam2OverlapWidth;
    constexpr int32_t span = kCcsrgeam2OverlapSpan;
    constexpr int32_t warps = kCcsrgeam2OverlapThreads / width;
    const int32_t lane = threadIdx.x % width;
    const int32_t warp = threadIdx.x / width;
    const int32_t blockStart = int32_t(block * rowsPerBlock);
    const uint32_t start = blockStart < m ? uint32_t(blockStart) : uint32_t(m);
    const uint32_t count = rowsPerBlock < uint32_t(m) - start ? rowsPerBlock : uint32_t(m) - start;
    const int32_t first = int32_t(start + count * uint32_t(warp) / warps);
    const int32_t last = int32_t(start + count * uint32_t(warp + 1) / warps);
    const int32_t edge = first + lane;
    uint32_t difference = 0;
    if (first < last && edge <= last) {
        difference = uint32_t(rowA[edge] ^ (edge * width)) | uint32_t(rowB[edge] ^ (edge * width)) |
                     uint32_t(rowC[edge] ^ (edge * span));
    }
    bool retry = asc_ballot(difference) != 0 || (first < last && uint32_t(last * span) > outputLimit);
    uint16_t saved = 0;
    for (int32_t r = first; !retry && r < last; ++r) {
        const uint32_t index = uint32_t(r) * width + uint32_t(lane);
        const uint16_t code = Ccsrgeam2CheckOverlapPairs(colA[index], colB[index], lane, n);
        retry = !code;
        if (r == first + lane) {
            saved = code;
        }
    }
    if (first + lane < last) {
        plans[first + lane] = saved;
    }
    __ubuf__ uint32_t invalid[warps];
    if (!lane) {
        invalid[warp] = retry ? kCcsrgeam2NeedsGeneralValidation : 0;
    }
    asc_syncthreads();
    if (!threadIdx.x) {
        uint32_t any = 0;
        for (uint32_t w = 0; w < warps; ++w) {
            any |= invalid[w];
        }
        flags[block] = any;
    }
    asc_threadfence();
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2WriteOverlapLane(
    int32_t r, int32_t lane, uint32_t code,
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB,
    __gm__ const float *valB, __gm__ int32_t *colC, __gm__ float *valC,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    constexpr int32_t width = kCcsrgeam2OverlapWidth;
    constexpr int32_t half = kCcsrgeam2OverlapHalf;
    const uint32_t pos = uint32_t(r) * width + uint32_t(lane);
    const uint32_t out = uint32_t(r) * kCcsrgeam2OverlapSpan;
    int32_t lowCol = 0;
    int32_t highCol = 0;
    bool reverse = false;
    if (code == kCcsrgeam2ReadPairedColumns) {
        const int32_t a = colA[pos];
        const int32_t b = colB[pos];
        reverse = b < a;
        lowCol = reverse ? b : a;
        highCol = reverse ? a : b;
    } else {
        lowCol = int32_t(code - 1u + 2u * uint32_t(lane));
        highCol = lowCol + 1;
    }
    const auto va = Ccsrgeam2ScaleAligned(alpha, valA, pos);
    const auto vb = Ccsrgeam2ScaleAligned(beta, valB, pos);
    if (lane < half) {
        colC[out + uint32_t(lane)] = lowCol;
        reinterpret_cast<__gm__ Ccsrgeam2PackedValue *>(valC)[out + lane] = va + vb;
        return;
    }
    const uint32_t pair = uint32_t(r) * (kCcsrgeam2OverlapSpan / 2) + uint32_t(lane - half / 2);
    const auto low = reverse ? vb : va;
    const auto high = reverse ? va : vb;
    reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC)[pair] = {lowCol, highCol};
    reinterpret_cast<__gm__ Ccsrgeam2PackedValues *>(valC)[pair] = {low[0], low[1], high[0], high[1]};
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2OverlapThreads) inline void Ccsrgeam2WriteOverlap(
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB,
    __gm__ const float *valB, __gm__ int32_t *colC, __gm__ float *valC, __gm__ const uint32_t *flags,
    __gm__ const uint16_t *plans, uint32_t blocks, int32_t start, int32_t end, float ar, float ai, float br, float bi)
{
    constexpr int32_t width = kCcsrgeam2OverlapWidth;
    static_assert(kCsrgeam2MaxValidationBlocks <= 2 * width, "two warp loads cover all block flags");
    const int32_t lane = threadIdx.x % width;
    __ubuf__ uint32_t invalid[1];
    if (threadIdx.x < width) {
        const bool bad = (uint32_t(lane) < blocks && flags[lane]) ||
                         (uint32_t(lane + width) < blocks && flags[lane + width]);
        const uint32_t mask = asc_ballot(bad);
        if (!lane) {
            invalid[0] = mask;
        }
    }
    asc_syncthreads();
    if (invalid[0] || start >= end) {
        return;
    }
    constexpr uint32_t warps = kCcsrgeam2OverlapThreads / width;
    const uint32_t warp = threadIdx.x / width;
    const uint32_t count = uint32_t(end - start);
    const int32_t first = start + int32_t(count * warp / warps);
    const int32_t last = start + int32_t(count * (warp + 1) / warps);
    const uint32_t own = first + lane < last ? plans[first + lane] : 0u;
    const Ccsrgeam2Coefficient alpha{ar, ai};
    const Ccsrgeam2Coefficient beta{br, bi};
    for (int32_t r = first; r < last; ++r) {
        Ccsrgeam2WriteOverlapLane(r, lane, uint32_t(asc_shfl(own, r - first)),
                                  colA, valA, colB, valB, colC, valC, alpha, beta);
    }
}

extern "C" __schedmode__(1) __global__ __aicore__ void ccsrgeam2_checked_overlap_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t, Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    AscendC::GlobalTensor<int32_t> rows;
    rows.SetGlobalBuffer((__gm__ int32_t *)rowC);
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(rows[t.m]);
    if (uint32_t(rows.GetValue(t.m)) != uint32_t(t.m) * kCcsrgeam2OverlapSpan) {
        if (Ccsrgeam2TilesValid(rowA, colA, rowB, colB, rowC, t, check)) {
            Ccsrgeam2RunShortTiles(rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t);
        }
        return;
    }
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    auto *flags = reinterpret_cast<__gm__ uint32_t *>(check.workspace);
    auto *plans = reinterpret_cast<__gm__ uint16_t *>(flags + blocks);
    asc_vf_call<Ccsrgeam2PlanOverlap>(dim3{kCcsrgeam2OverlapThreads}, (__gm__ const int32_t *)rowA,
        (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
        (__gm__ const int32_t *)rowC, flags, plans, t.m, check.n, check.disjointOutputLimit, block, t.itemsPerBlock);
    Ccsrgeam2SyncAllOrPipe(blocks);
    Ccsrgeam2InvalidateFlagLines(flags, blocks);
    Ccsrgeam2Coefficient alpha{};
    Ccsrgeam2Coefficient beta{};
    Ccsrgeam2ReadScalars(t, alpha, beta);
    const int32_t start = int32_t(block * t.itemsPerBlock);
    const int32_t end = start + int32_t(t.itemsPerBlock) < t.m ? start + int32_t(t.itemsPerBlock) : t.m;
    asc_vf_call<Ccsrgeam2WriteOverlap>(dim3{kCcsrgeam2OverlapThreads}, (__gm__ const int32_t *)colA,
        (__gm__ const float *)valA, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ int32_t *)colC, (__gm__ float *)valC, flags, plans, blocks, start, end,
        alpha.real, alpha.imag, beta.real, beta.imag);
}

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2WarpSize) inline void Ccsrgeam2ProveTwoEntryRows(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, __gm__ uint32_t *flags, uint32_t block,
    uint32_t start, uint32_t end, uint32_t n, uint32_t baseA, uint32_t baseB, uint32_t baseC, uint32_t limit)
{
    const uint32_t lane = threadIdx.x;
    bool valid = true;
    for (uint32_t row = start + lane; row < end; row += kCsrgeam2WarpSize) {
        const uint32_t offset = 2 * row;
        const uint32_t a0 = uint32_t(colA[offset]) - baseA;
        const uint32_t a1 = uint32_t(colA[offset + 1]) - baseA;
        const uint32_t b0 = uint32_t(colB[offset]) - baseB;
        const uint32_t b1 = uint32_t(colB[offset + 1]) - baseB;
        const uint32_t begin = uint32_t(rowC[row]) - baseC;
        const uint32_t finish = uint32_t(rowC[row + 1]) - baseC;
        const uint32_t matches = uint32_t(a0 == b0 || a0 == b1) + uint32_t(a1 == b0 || a1 == b1);
        valid &= uint32_t(rowA[row]) == offset + baseA && uint32_t(rowA[row + 1]) == offset + 2 + baseA &&
                 uint32_t(rowB[row]) == offset + baseB && uint32_t(rowB[row + 1]) == offset + 2 + baseB &&
                 a0 < a1 && a1 < n && b0 < b1 && b1 < n &&
                 (row || begin == 0) && begin <= finish && finish <= limit && finish - begin == 4 - matches;
    }
    const uint32_t failed = asc_ballot(!valid);
    if (!lane) {
        flags[block] = failed ? kCcsrgeam2NeedsGeneralValidation : 0;
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_prove_two_entry_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, Ccsrgeam2TilingData t,
    Ccsrgeam2CheckedTiles check)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t start = block * t.itemsPerBlock;
    const uint32_t end = start + t.itemsPerBlock < uint32_t(t.m) ? start + t.itemsPerBlock : uint32_t(t.m);
    asc_vf_call<Ccsrgeam2ProveTwoEntryRows>(dim3{kCsrgeam2WarpSize}, (__gm__ const int32_t *)rowA,
        (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
        (__gm__ const int32_t *)rowC, reinterpret_cast<__gm__ uint32_t *>(check.workspace), block,
        start, end, uint32_t(check.n), uint32_t(t.baseA), uint32_t(t.baseB), uint32_t(t.baseC),
        check.disjointOutputLimit);
}

static bool SupportsCheckedOverlapTile(GM_ADDR valA, GM_ADDR valB, GM_ADDR colC, GM_ADDR valC,
    const Ccsrgeam2TilingData &t, uint32_t blocks)
{
    const uintptr_t align8 = reinterpret_cast<uintptr_t>(valA) | reinterpret_cast<uintptr_t>(valB) |
                             reinterpret_cast<uintptr_t>(colC);
    const uint64_t planBytes = uint64_t(blocks) * sizeof(uint32_t) + uint64_t(t.m) * sizeof(uint16_t);
    return !(t.baseA | t.baseB | t.baseC) && !(align8 & 7u) && !(reinterpret_cast<uintptr_t>(valC) & 15u) &&
           t.nnzA == t.nnzB && t.m > 0 && t.m <= INT32_MAX / kCcsrgeam2OverlapSpan &&
           t.itemsPerBlock && t.itemsPerBlock <= 496 && blocks && blocks <= kCsrgeam2MaxValidationBlocks &&
           planBytes <= (uint64_t(t.m) + 1) * sizeof(uint32_t);
}

extern "C" bool ccsrgeam2_checked_tiles_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t,
    const Ccsrgeam2CheckedTiles &check, uint32_t blocks, void *stream)
{
    if (t.itemsPerBlock > 2 * kCsrgeam2WideThreadsPerBlock) {
        ccsrgeam2_checked_workspace_kernel<<<blocks, nullptr, stream>>>(
            rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
        return false;
    }
    if (t.nnzA == int64_t(t.m) * 2) {
        ccsrgeam2_prove_two_entry_kernel<<<blocks, nullptr, stream>>>(rowA, colA, rowB, colB, rowC, t, check);
        return true;
    }
    if (t.nnzA == int64_t(t.m) * kCsrgeam2WarpSize) {
        if (SupportsCheckedOverlapTile(valA, valB, colC, valC, t, blocks)) {
            ccsrgeam2_checked_overlap_kernel<<<blocks, nullptr, stream>>>(
                rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
            return false;
        }
        ccsrgeam2_checked_short_tiles_kernel<<<blocks, nullptr, stream>>>(
            rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
    } else {
        ccsrgeam2_checked_fixed_tiles_kernel<<<blocks, nullptr, stream>>>(
            rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, t, check);
    }
    return false;
}

using Ccsrgeam2PairValues = float __attribute__((vector_size(8)));
using Ccsrgeam2PairResult = float __attribute__((vector_size(16)));
using Ccsrgeam2PairColumns = int32_t __attribute__((vector_size(8)));
constexpr uint32_t kCcsrgeam2FlatPairThreads = 512;

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2FlatPairThreads) inline void Ccsrgeam2WriteDisjointPairs(
    __gm__ const int32_t *colA, __gm__ const Ccsrgeam2PairValues *valA, __gm__ const int32_t *colB,
    __gm__ const Ccsrgeam2PairValues *valB, __gm__ Ccsrgeam2PairColumns *colC, __gm__ Ccsrgeam2PairResult *valC,
    uint32_t first, uint32_t end, int32_t baseA, int32_t baseB, int32_t baseC, float ar, float ai, float br, float bi)
{
    for (uint32_t i = first + threadIdx.x; i < end; i += kCcsrgeam2FlatPairThreads) {
        const int32_t a = colA[i] - baseA;
        const int32_t b = colB[i] - baseB;
        const bool ab = a < b;
        const auto x = valA[i];
        const auto y = valB[i];
        const float xr = ar * x[0] - ai * x[1];
        const float xi = ar * x[1] + ai * x[0];
        const float yr = br * y[0] - bi * y[1];
        const float yi = br * y[1] + bi * y[0];
        colC[i] = Ccsrgeam2PairColumns{(ab ? a : b) + baseC, (ab ? b : a) + baseC};
        valC[i] = Ccsrgeam2PairResult{ab ? xr : yr, ab ? xi : yi, ab ? yr : xr, ab ? yi : xi};
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_write_disjoint_pairs_kernel(GM_ADDR colA, GM_ADDR valA,
    GM_ADDR colB, GM_ADDR valB, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t span = (uint32_t(t.nnzA) + blocks - 1) / blocks;
    const uint32_t first = block * span;
    const uint32_t end = first + span < uint32_t(t.nnzA) ? first + span : uint32_t(t.nnzA);
    Ccsrgeam2Coefficient a{};
    Ccsrgeam2Coefficient b{};
    Ccsrgeam2ReadScalars(t, a, b);
    asc_vf_call<Ccsrgeam2WriteDisjointPairs>(dim3{kCcsrgeam2FlatPairThreads},
        (__gm__ const int32_t *)colA, (__gm__ const Ccsrgeam2PairValues *)valA,
        (__gm__ const int32_t *)colB, (__gm__ const Ccsrgeam2PairValues *)valB,
        (__gm__ Ccsrgeam2PairColumns *)colC, (__gm__ Ccsrgeam2PairResult *)valC,
        first, end, t.baseA, t.baseB, t.baseC, a.real, a.imag, b.real, b.imag);
}

extern "C" void ccsrgeam2_write_disjoint_pairs_kernel_do(GM_ADDR colA, GM_ADDR valA, GM_ADDR colB,
    GM_ADDR valB, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &t, uint32_t blocks, void *stream)
{
    ccsrgeam2_write_disjoint_pairs_kernel<<<blocks, nullptr, stream>>>(colA, valA, colB, valB, colC, valC, t);
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void Ccsrgeam2ComputeLean(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ int32_t *__restrict__ colC,
    __gm__ float *__restrict__ valC, int32_t baseA, int32_t baseB, int32_t baseC,
    float ar, float ai, float br, float bi, int32_t start, int32_t end)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % kCsrgeam2WarpSize;
    const uint32_t warp = tid / kCsrgeam2WarpSize;
    const Ccsrgeam2Coefficient alpha{ar, ai};
    const Ccsrgeam2Coefficient beta{br, bi};
    for (int32_t baseR = start + int32_t(warp * kCsrgeam2WarpSize); baseR < end; baseR += 256) {
        const int32_t r = baseR + int32_t(lane);
        int32_t pA = 0;
        int32_t qA = 0;
        int32_t pB = 0;
        int32_t qB = 0;
        int32_t out = 0;
        bool heavy = false;
        if (r < end) {
            pA = rowA[r] - baseA;
            qA = rowA[r + 1] - baseA;
            pB = rowB[r] - baseB;
            qB = rowB[r + 1] - baseB;
            out = rowC[r] - baseC;
            const int32_t la = qA - pA;
            const int32_t lb = qB - pB;
            if (la + lb >= 32) {
                heavy = true;
            } else if (la == 1 && lb == 0) {
                Ccsrgeam2WriteValue(colC, valC, out, colA[pA] - baseA + baseC, Ccsrgeam2Scale(alpha, valA, pA));
            } else if (la == 0 && lb == 1) {
                Ccsrgeam2WriteValue(colC, valC, out, colB[pB] - baseB + baseC, Ccsrgeam2Scale(beta, valB, pB));
            } else if (la || lb) {
                Ccsrgeam2MergeRow(pA, qA, pB, qB, out, colA, valA, colB, valB, colC, valC,
                                  baseA, baseB, baseC, alpha, beta);
            }
        }
        uint32_t pending = asc_ballot(heavy);
        while (pending) {
            const uint32_t owner = __builtin_ctz(pending);
            pending &= pending - 1;
            const Csrgeam2RowIter row{
                0, asc_shfl(pA, owner), asc_shfl(qA, owner), asc_shfl(pB, owner), asc_shfl(qB, owner)};
            const int32_t rowOut = asc_shfl(out, owner);
            const auto slice = Csrgeam2Partition(row, colA, colB, baseA, baseB, lane, false);
            const int32_t cnt = Csrgeam2CountRow(slice, colA, colB, baseA, baseB);
            const int32_t scan = Csrgeam2WarpScan(cnt, lane);
            Ccsrgeam2MergeRow(slice.beginA, slice.endA, slice.beginB, slice.endB, rowOut + scan - cnt,
                              colA, valA, colB, valB, colC, valC, baseA, baseB, baseC, alpha, beta);
        }
    }
}

__aicore__ inline Ccsrgeam2RowLaunchState Ccsrgeam2PrepareSimpleRange(const Ccsrgeam2TilingData &t)
{
    Ccsrgeam2RowLaunchState state;
    Ccsrgeam2ReadScalars(t, state.alpha, state.beta);
    state.start = int32_t(AscendC::GetBlockIdx() * t.itemsPerBlock);
    state.end = state.start + int32_t(t.itemsPerBlock) < t.m ? state.start + int32_t(t.itemsPerBlock) : t.m;
    return state;
}

extern "C" __global__ __aicore__ void ccsrgeam2_compute_lean_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const auto s = Ccsrgeam2PrepareSimpleRange(t);
    if (s.start >= s.end) {
        return;
    }
    asc_vf_call<Ccsrgeam2ComputeLean>(dim3{256},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const float *)valA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ const int32_t *)rowC, (__gm__ int32_t *)colC, (__gm__ float *)valC,
        t.baseA, t.baseB, t.baseC, s.alpha.real, s.alpha.imag, s.beta.real, s.beta.imag, s.start, s.end);
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void Ccsrgeam2ComputeTiny(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ int32_t *__restrict__ colC,
    __gm__ float *__restrict__ valC, int32_t baseA, int32_t baseB, int32_t baseC,
    float ar, float ai, float br, float bi, int32_t start, int32_t end, uint32_t threads)
{
    const Ccsrgeam2Coefficient alpha{ar, ai};
    const Ccsrgeam2Coefficient beta{br, bi};
    for (int32_t r = start + int32_t(threadIdx.x); r < end; r += int32_t(threads)) {
        const int32_t pA = rowA[r] - baseA;
        const int32_t qA = rowA[r + 1] - baseA;
        const int32_t pB = rowB[r] - baseB;
        const int32_t qB = rowB[r + 1] - baseB;
        if (pA == qA && pB == qB) {
            continue;
        }
        const int32_t out = rowC[r] - baseC;
        if (qA - pA == 1 && pB == qB) {
            Ccsrgeam2WriteValue(colC, valC, out, colA[pA] - baseA + baseC, Ccsrgeam2Scale(alpha, valA, pA));
        } else if (pA == qA && qB - pB == 1) {
            Ccsrgeam2WriteValue(colC, valC, out, colB[pB] - baseB + baseC, Ccsrgeam2Scale(beta, valB, pB));
        } else {
            Ccsrgeam2MergeRow(pA, qA, pB, qB, out, colA, valA, colB, valB, colC, valC,
                              baseA, baseB, baseC, alpha, beta);
        }
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_compute_tiny_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const auto s = Ccsrgeam2PrepareSimpleRange(t);
    if (s.start >= s.end) {
        return;
    }
    const uint32_t count = uint32_t(s.end - s.start);
    const uint32_t threads = count <= 32 ? 32u : (count <= 64 ? 64u : (count <= 128 ? 128u : 256u));
    asc_vf_call<Ccsrgeam2ComputeTiny>(dim3{threads},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const float *)valA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ const int32_t *)rowC, (__gm__ int32_t *)colC, (__gm__ float *)valC,
        t.baseA, t.baseB, t.baseC, s.alpha.real, s.alpha.imag, s.beta.real, s.beta.imag, s.start, s.end, threads);
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2ProbeSub8Slot(
    uint32_t slot, uint32_t wB, uint32_t baseLane, bool aValid, int32_t aCol, int32_t bCol,
    bool &matched, uint32_t &lessA, int32_t &matchIdx, uint32_t &lessUnmB)
{
    if (wB <= slot) {
        matched = true;
        lessA = 0;
        return;
    }
    const int32_t bj = asc_shfl(bCol, baseLane + slot);
    matched = ((asc_ballot(aValid && aCol == bj) >> baseLane) & 0xFFu) != 0u;
    lessA = uint32_t(__builtin_popcount((asc_ballot(aValid && aCol < bj) >> baseLane) & 0xFFu));
    if (aCol == bj) {
        matchIdx = int32_t(slot);
    } else if (!matched && bj < aCol) {
        ++lessUnmB;
    }
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2EmitSub8BallotB(
    uint32_t k, uint32_t wB, int32_t c0, int32_t bCol, int32_t baseC, Ccsrgeam2PackedValue vb,
    const bool (&m)[4], const uint32_t (&lA)[4], __gm__ int32_t *__restrict__ colC,
    __gm__ Ccsrgeam2PackedValue *__restrict__ outVals)
{
    if (k >= wB || m[k]) {
        return;
    }
    uint32_t unmBefore = 0;
    for (uint32_t j = 0; j < k; ++j) {
        unmBefore += m[j] ? 0u : 1u;
    }
    const int32_t dst = c0 + int32_t(lA[k] + unmBefore);
    colC[dst] = bCol + baseC;
    outVals[dst] = vb;
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2ComputeSub8Ballot(
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ int32_t *__restrict__ colC,
    __gm__ float *__restrict__ valC, int32_t baseA, int32_t baseB, int32_t baseC,
    uint64_t alphaPtr, uint64_t betaPtr, float ar, float ai, float br, float bi,
    uint32_t m, uint32_t wA, uint32_t wB, uint32_t block)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = lane >> 3;
    const uint32_t k = lane & 7u;
    const uint32_t baseLane = sub << 3;
    const uint32_t r = block * 64u + (tid >> 5) * 4u + sub;
    const bool active = r < m;
    Ccsrgeam2PackedValue sa{ar, ai};
    Ccsrgeam2PackedValue sb{br, bi};
    if (alphaPtr) {
        sa = *reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(alphaPtr);
        sb = *reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(betaPtr);
    }
    const bool aValid = active && k < wA;
    const bool bValid = active && k < wB;
    const int32_t c0 = active ? (rowC[r] - baseC) : 0;
    const int32_t aCol = aValid ? (colA[r * wA + k] - baseA) : INT32_MAX;
    const int32_t bCol = bValid ? (colB[r * wB + k] - baseB) : INT32_MAX;
    const auto *inValsA = reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(valA);
    const auto *inValsB = reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(valB);
    auto *outVals = reinterpret_cast<__gm__ Ccsrgeam2PackedValue *>(valC);
    const Ccsrgeam2PackedValue ra = aValid ? inValsA[r * wA + k] : Ccsrgeam2PackedValue{0.0f, 0.0f};
    const Ccsrgeam2PackedValue rb = bValid ? inValsB[r * wB + k] : Ccsrgeam2PackedValue{0.0f, 0.0f};
    bool matched[4]{true, true, true, true};
    uint32_t lessA[4]{0, 0, 0, 0};
    int32_t matchIdx = -1;
    uint32_t lessUnmB = 0;
#pragma unroll
    for (uint32_t slot = 0; slot < 4; ++slot) {
        Ccsrgeam2ProbeSub8Slot(slot, wB, baseLane, aValid, aCol, bCol, matched[slot], lessA[slot], matchIdx, lessUnmB);
    }
    Ccsrgeam2PackedValue va{sa[0] * ra[0] - sa[1] * ra[1], sa[0] * ra[1] + sa[1] * ra[0]};
    const Ccsrgeam2PackedValue vb{sb[0] * rb[0] - sb[1] * rb[1], sb[0] * rb[1] + sb[1] * rb[0]};
    const uint32_t srcLane = matchIdx >= 0 ? (baseLane + uint32_t(matchIdx)) : lane;
    const float mbR = asc_shfl(vb[0], srcLane);
    const float mbI = asc_shfl(vb[1], srcLane);
    if (aValid) {
        if (matchIdx >= 0) {
            va[0] += mbR;
            va[1] += mbI;
        }
        const int32_t dst = c0 + int32_t(k + lessUnmB);
        colC[dst] = aCol + baseC;
        outVals[dst] = va;
    }
    if (bValid) {
        Ccsrgeam2EmitSub8BallotB(k, wB, c0, bCol, baseC, vb, matched, lessA, colC, outVals);
    }
}

template <int32_t Limit>
__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2ScanSub8B(
    int32_t lb, int32_t aCol, int32_t bCol, uint32_t baseLane, uint32_t unmMask,
    int32_t &lessUnmB, int32_t &matchIdx)
{
#pragma unroll
    for (int32_t j = 0; j < Limit; ++j) {
        const int32_t bj = asc_shfl(bCol, baseLane + uint32_t(j));
        if (j < lb) {
            if (bj < aCol && (unmMask & (1u << uint32_t(j)))) {
                ++lessUnmB;
            } else if (bj == aCol) {
                matchIdx = j;
            }
        }
    }
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2ComputeSub8Row(
    uint32_t k, uint32_t lane, uint32_t baseLane, int32_t a0, int32_t la, int32_t b0, int32_t lb, int32_t c0,
    __gm__ const int32_t *__restrict__ colA, __gm__ const Ccsrgeam2PackedValue *__restrict__ inValsA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const Ccsrgeam2PackedValue *__restrict__ inValsB,
    __gm__ int32_t *__restrict__ colC, __gm__ Ccsrgeam2PackedValue *__restrict__ outVals,
    int32_t baseA, int32_t baseB, int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const int32_t aCol = (int32_t(k) < la) ? (colA[a0 + int32_t(k)] - baseA) : INT32_MAX;
    const int32_t bCol = (int32_t(k) < lb) ? (colB[b0 + int32_t(k)] - baseB) : INT32_MAX;
    const Ccsrgeam2PackedValue ra = int32_t(k) < la ? inValsA[a0 + int32_t(k)] : Ccsrgeam2PackedValue{0.0f, 0.0f};
    const Ccsrgeam2PackedValue rb = int32_t(k) < lb ? inValsB[b0 + int32_t(k)] : Ccsrgeam2PackedValue{0.0f, 0.0f};
    int32_t lessA = 0;
    bool bMatched = false;
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
        const int32_t aj = asc_shfl(aCol, baseLane + uint32_t(j));
        if (j < la) {
            if (aj < bCol) {
                ++lessA;
            } else if (aj == bCol) {
                bMatched = true;
            }
        }
    }
    const uint32_t unmMask = (asc_ballot(int32_t(k) < lb && !bMatched) >> baseLane) & 0xFFu;
    int32_t lessUnmB = 0;
    int32_t matchIdx = -1;
    if (!asc_ballot(lb > 4)) {
        Ccsrgeam2ScanSub8B<4>(lb, aCol, bCol, baseLane, unmMask, lessUnmB, matchIdx);
    } else {
        Ccsrgeam2ScanSub8B<8>(lb, aCol, bCol, baseLane, unmMask, lessUnmB, matchIdx);
    }
    Ccsrgeam2PackedValue va{alpha.real * ra[0] - alpha.imag * ra[1], alpha.real * ra[1] + alpha.imag * ra[0]};
    const Ccsrgeam2PackedValue vb{beta.real * rb[0] - beta.imag * rb[1], beta.real * rb[1] + beta.imag * rb[0]};
    const uint32_t srcLane = matchIdx >= 0 ? (baseLane + uint32_t(matchIdx)) : lane;
    const float mbR = asc_shfl(vb[0], srcLane);
    const float mbI = asc_shfl(vb[1], srcLane);
    if (int32_t(k) < la) {
        if (matchIdx >= 0) {
            va[0] += mbR;
            va[1] += mbI;
        }
        const int32_t dst = c0 + int32_t(k) + lessUnmB;
        colC[dst] = aCol + baseC;
        outVals[dst] = va;
    }
    if (int32_t(k) < lb && !bMatched) {
        const int32_t dst = c0 + lessA + __builtin_popcount(unmMask & ((1u << k) - 1u));
        colC[dst] = bCol + baseC;
        outVals[dst] = vb;
    }
}

template <bool Uniform>
__simt_vf__ __aicore__ __launch_bounds__(512) inline void Ccsrgeam2ComputeSub8(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ int32_t *__restrict__ colC,
    __gm__ float *__restrict__ valC, int32_t baseA, int32_t baseB, int32_t baseC,
    uint64_t alphaPtr, uint64_t betaPtr, float ar, float ai, float br, float bi,
    int32_t start, int32_t end, int32_t wA, int32_t wB)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % kCsrgeam2WarpSize;
    const uint32_t sub = lane >> 3;
    const uint32_t k = lane & 7u;
    const uint32_t baseLane = sub << 3;
    const uint32_t warp = tid >> 5;
    auto *outVals = reinterpret_cast<__gm__ Ccsrgeam2PackedValue *>(valC);
    const auto *inValsA = reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(valA);
    const auto *inValsB = reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(valB);
    Ccsrgeam2PackedValue sa{ar, ai};
    Ccsrgeam2PackedValue sb{br, bi};
    if (alphaPtr) {
        sa = *reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(alphaPtr);
        sb = *reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(betaPtr);
    }
    const Ccsrgeam2Coefficient alpha{sa[0], sa[1]};
    const Ccsrgeam2Coefficient beta{sb[0], sb[1]};
    for (int32_t baseR = start + int32_t(warp * 4u); baseR < end; baseR += 64) {
        const int32_t r = baseR + int32_t(sub);
        int32_t a0 = 0;
        int32_t la = 0;
        int32_t b0 = 0;
        int32_t lb = 0;
        int32_t c0 = 0;
        if (r < end) {
            if constexpr (Uniform) {
                a0 = r * wA;
                la = wA;
                b0 = r * wB;
                lb = wB;
            } else {
                a0 = rowA[r] - baseA;
                la = (rowA[r + 1] - baseA) - a0;
                b0 = rowB[r] - baseB;
                lb = (rowB[r + 1] - baseB) - b0;
            }
            c0 = rowC[r] - baseC;
        }
        Ccsrgeam2ComputeSub8Row(k, lane, baseLane, a0, la, b0, lb, c0, colA, inValsA, colB, inValsB,
                                colC, outVals, baseA, baseB, baseC, alpha, beta);
    }
}

extern "C" __global__ __aicore__ void ccsrgeam2_compute_sub8_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, Ccsrgeam2TilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t wA = (t.m > 0 && t.nnzA % t.m == 0) ? t.nnzA / t.m : 0;
    const int32_t wB = (t.m > 0 && t.nnzB % t.m == 0) ? t.nnzB / t.m : 0;
    if (wA >= 1 && wA <= 8 && wB >= 1 && wB <= 4 && t.itemsPerBlock <= 64u) {
        asc_vf_call<Ccsrgeam2ComputeSub8Ballot>(dim3{512},
            (__gm__ const int32_t *)colA, (__gm__ const float *)valA,
            (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
            (__gm__ const int32_t *)rowC, (__gm__ int32_t *)colC, (__gm__ float *)valC,
            t.baseA, t.baseB, t.baseC, t.alphaPtr, t.betaPtr, t.alpha.real, t.alpha.imag,
            t.beta.real, t.beta.imag, uint32_t(t.m), uint32_t(wA), uint32_t(wB), AscendC::GetBlockIdx());
        return;
    }
    const int32_t start = int32_t(AscendC::GetBlockIdx() * t.itemsPerBlock);
    const int32_t end = start + int32_t(t.itemsPerBlock) < t.m ? start + int32_t(t.itemsPerBlock) : t.m;
    if (start >= end) {
        return;
    }
    asc_vf_call<Ccsrgeam2ComputeSub8<false>>(dim3{512},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const float *)valA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB, (__gm__ const float *)valB,
        (__gm__ const int32_t *)rowC, (__gm__ int32_t *)colC, (__gm__ float *)valC,
        t.baseA, t.baseB, t.baseC, t.alphaPtr, t.betaPtr, t.alpha.real, t.alpha.imag,
        t.beta.real, t.beta.imag, start, end, 0, 0);
}

extern "C" void ccsrgeam2_compute_sub8_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &tiling,
    uint32_t blocks, void *stream)
{
    ccsrgeam2_compute_sub8_kernel<<<blocks, nullptr, stream>>>(
        rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, tiling);
}

static bool IsSmallMediumCompute(const Ccsrgeam2TilingData &t)
{
    return t.nnzA > 0 && t.nnzB > 0 && t.m > 0 && t.m <= 4096 && int64_t(t.nnzA) + t.nnzB <= 16384;
}

static bool IsCompactCompute(const Ccsrgeam2TilingData &t)
{
    return t.cooperative && t.itemsPerBlock <= 128 && t.nnzA > 0 &&
           t.nnzA == t.nnzB && t.nnzA < int64_t(t.m) * kCsrgeam2WarpSize;
}

extern "C" void ccsrgeam2_compute_kernel_do(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR valA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR valB,
    GM_ADDR rowC, GM_ADDR colC, GM_ADDR valC, const Ccsrgeam2TilingData &tiling,
    uint32_t numBlocks, void *stream)
{
    if (IsSmallMediumCompute(tiling)) {
        if (tiling.cooperative) {
            ccsrgeam2_compute_lean_kernel<<<numBlocks, nullptr, stream>>>(
                rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, tiling);
        } else {
            ccsrgeam2_compute_tiny_kernel<<<numBlocks, nullptr, stream>>>(
                rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, tiling);
        }
        return;
    }
    const int64_t oneTile = int64_t(tiling.m) * kCsrgeam2WarpSize;
    if (tiling.cooperative && tiling.nnzA == tiling.nnzB && tiling.nnzA == oneTile && tiling.itemsPerBlock <= 128) {
        ccsrgeam2_compute_short_tiles_kernel<<<numBlocks, nullptr, stream>>>(
            rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, tiling);
        return;
    }
    if (tiling.cooperative && tiling.nnzA == tiling.nnzB && tiling.nnzA == 4 * oneTile &&
        tiling.itemsPerBlock <= 2 * kCsrgeam2WideThreadsPerBlock) {
        ccsrgeam2_compute_fixed_tiles_kernel<<<numBlocks, nullptr, stream>>>(
            rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, tiling);
        return;
    }
    const int64_t wide = int64_t(tiling.m) * (2 * kCsrgeam2WarpSize);
    if (tiling.cooperative && tiling.nnzA >= wide && tiling.nnzB >= wide) {
        ccsrgeam2_compute_wide_kernel<<<numBlocks, nullptr, stream>>>(
            rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, tiling);
        return;
    }
    if (IsCompactCompute(tiling)) {
        ccsrgeam2_compute_compact_kernel<<<numBlocks, nullptr, stream>>>(
            rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, tiling);
        return;
    }
    ccsrgeam2_compute_kernel<<<numBlocks, nullptr, stream>>>(
        rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, tiling);
}
