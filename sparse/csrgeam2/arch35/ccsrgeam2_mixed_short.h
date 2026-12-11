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

#ifndef CCSRGEAM2_MIXED_SHORT_H_
#define CCSRGEAM2_MIXED_SHORT_H_

#include <cstdint>

constexpr uint32_t kCcsrgeam2MixedThreads = 512;

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2CommitMixedFlag(
    bool bad, uint32_t tid, uint32_t lane, __ubuf__ uint32_t *__restrict__ errors,
    __gm__ uint32_t *__restrict__ flags, uint32_t block)
{
    constexpr uint32_t width = kCsrgeam2WarpSize;
    const uint32_t mask = asc_ballot(bad);
    if (!lane) {
        errors[tid / width] = mask;
    }
    asc_syncthreads();
    if (!tid) {
        uint32_t any = 0;
        for (uint32_t w = 0; w < kCcsrgeam2MixedThreads / width; ++w) {
            any |= errors[w];
        }
        flags[block] = any ? 1u : 0u;
    }
    asc_threadfence();
}

template<bool disjoint>
__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2StageMixedEntry(
    uint32_t local, uint32_t pos, uint32_t lane, uint32_t n, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __ubuf__ uint32_t *__restrict__ outCols, __ubuf__ float *__restrict__ outValues,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const uint32_t x = uint32_t(colA[pos]) - baseA;
    const uint32_t y = uint32_t(colB[pos]) - baseB;
    const uint32_t low = (disjoint && y < x) ? y : x;
    const uint32_t high = (disjoint && y > x) ? y : x;
    const uint32_t previous = asc_shfl_up(high, 1);
    const bool bad = x >= n || y >= n || (disjoint ? x == y : x != y) || (lane != 0 && previous >= low);
    const auto va = Ccsrgeam2ScaleAligned(alpha, valA, pos);
    const auto vb = Ccsrgeam2ScaleAligned(beta, valB, pos);
    if (disjoint) {
        const Ccsrgeam2PackedCols cols = {int32_t(low + baseC), int32_t(high + baseC)};
        const auto vl = x < y ? va : vb;
        const auto vh = x < y ? vb : va;
        const Ccsrgeam2PackedValues vals = {vl[0], vl[1], vh[0], vh[1]};
        reinterpret_cast<__ubuf__ Ccsrgeam2PackedCols *>(outCols)[local] = cols;
        reinterpret_cast<__ubuf__ Ccsrgeam2PackedValues *>(outValues)[local] = vals;
    } else {
        outCols[local] = x + baseC;
        reinterpret_cast<__ubuf__ Ccsrgeam2PackedValue *>(outValues)[local] = va + vb;
    }
    return bad;
}

// Every full warp owns one physical 32-entry row. Derive positions from bounded launch
// geometry even if an input row offset is corrupt; only private UB is written here.
// Host guarantees n < INT32_MAX so unsigned (col - base) < n is exact for all int32_t.
template<bool disjoint>
__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2MixedThreads) inline void Ccsrgeam2StageMixed(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ flags,
    __ubuf__ uint32_t *__restrict__ outCols, __ubuf__ float *__restrict__ outValues,
    __ubuf__ uint32_t *__restrict__ errors,
    uint32_t first, uint32_t end, uint32_t m, uint32_t n, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    uint32_t outputLimit, uint32_t block, float ar, float ai, float br, float bi)
{
    constexpr uint32_t width = kCsrgeam2WarpSize;
    constexpr uint32_t outWidth = disjoint ? 2 * width : width;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % width;
    const uint32_t r = first + tid;
    bool bad = m * outWidth > outputLimit;
    if (r <= end) {
        bad |= uint32_t(rowA[r]) != r * width + baseA || uint32_t(rowB[r]) != r * width + baseB ||
               uint32_t(rowC[r]) != r * outWidth + baseC;
    }
    const Ccsrgeam2Coefficient alpha{ar, ai};
    const Ccsrgeam2Coefficient beta{br, bi};
    for (uint32_t local = tid; local < (end - first) * width; local += kCcsrgeam2MixedThreads) {
        bad |= Ccsrgeam2StageMixedEntry<disjoint>(local, first * width + local, lane, n, baseA, baseB, baseC,
            colA, valA, colB, valB, outCols, outValues, alpha, beta);
    }
    Ccsrgeam2CommitMixedFlag(bad, tid, lane, errors, flags, block);
}

// Fast 2-VF strict validator + 128-bit paired writer for w=32 disjoint matrices that exceed UB staging capacity.
__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2MixedThreads) inline void Ccsrgeam2CheckDisjointW32(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ flags,
    __ubuf__ uint32_t *__restrict__ errors,
    uint32_t first, uint32_t end, uint32_t m, uint32_t n, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    uint32_t outputLimit, uint32_t block)
{
    constexpr uint32_t width = kCsrgeam2WarpSize, outWidth = 2 * width;
    const uint32_t tid = threadIdx.x, lane = tid % width, r = first + tid;
    bool bad = m * outWidth > outputLimit || rowA[0] != int32_t(baseA) ||
               rowB[0] != int32_t(baseB) || rowC[0] != int32_t(baseC);
    if (r <= end) {
        bad |= uint32_t(rowA[r]) != r * width + baseA || uint32_t(rowB[r]) != r * width + baseB ||
               uint32_t(rowC[r]) != r * outWidth + baseC;
    }
    for (uint32_t local = tid; local < (end - first) * width; local += kCcsrgeam2MixedThreads) {
        const uint32_t pos = first * width + local;
        const uint32_t x = uint32_t(colA[pos]) - baseA, y = uint32_t(colB[pos]) - baseB;
        const uint32_t low = y < x ? y : x, high = y > x ? y : x;
        const uint32_t previous = asc_shfl_up(high, 1);
        bad |= x >= n || y >= n || x == y || (lane && previous >= low);
    }
    const uint32_t mask = asc_ballot(bad);
    if (!lane) errors[tid / width] = mask;
    asc_syncthreads();
    if (!tid) {
        uint32_t any = 0;
        for (uint32_t w = 0; w < kCcsrgeam2MixedThreads / width; ++w) any |= errors[w];
        flags[block] = any ? 1u : 0u;
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2MixedThreads) inline void Ccsrgeam2WriteDisjointW32(
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ int32_t *__restrict__ colC, __gm__ float *__restrict__ valC,
    uint32_t first, uint32_t end, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    float ar, float ai, float br, float bi)
{
    constexpr uint32_t width = kCsrgeam2WarpSize;
    const uint32_t tid = threadIdx.x;
    for (uint32_t local = tid; local < (end - first) * width; local += kCcsrgeam2MixedThreads) {
        const uint32_t pos = first * width + local;
        const uint32_t x = uint32_t(colA[pos]) - baseA, y = uint32_t(colB[pos]) - baseB;
        const bool swap = y < x;
        const uint32_t low = swap ? y : x, high = swap ? x : y;
        const auto va = Ccsrgeam2ScaleAligned({ar, ai}, valA, int32_t(pos));
        const auto vb = Ccsrgeam2ScaleAligned({br, bi}, valB, int32_t(pos));
        const auto vl = swap ? vb : va, vh = swap ? va : vb;
        const Ccsrgeam2PackedCols cols = {int32_t(low + baseC), int32_t(high + baseC)};
        const Ccsrgeam2PackedValues vals = {vl[0], vl[1], vh[0], vh[1]};
        reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC)[pos] = cols;
        reinterpret_cast<__gm__ Ccsrgeam2PackedValues *>(valC)[pos] = vals;
    }
}

// Fast 2-VF strict validator + 128-bit paired writer for uniform w=8 matrices
// (mode 0=identical, 1=overlap50, 2=disjoint).
template<uint32_t Mode>
__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2CheckW8Entry(
    uint32_t lane8, uint32_t x, uint32_t y, uint32_t n)
{
    const uint32_t low = (Mode != 0 && y < x) ? y : x;
    const uint32_t high = (Mode != 0 && y > x) ? y : x;
    const uint32_t prev = asc_shfl_up(high, 1);
    if constexpr (Mode == 2) {
        return x >= n || y >= n || x == y || (lane8 != 0 && prev >= low);
    } else if constexpr (Mode == 0) {
        return x >= n || y >= n || x != y || (lane8 != 0 && prev >= x);
    } else {
        return high >= n || ((lane8 < 4) != (x == y)) || (lane8 != 0 && prev >= low);
    }
}

template<uint32_t Mode>
__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2MixedThreads) inline void Ccsrgeam2CheckW8(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ flags,
    __ubuf__ uint32_t *__restrict__ errors,
    uint32_t first, uint32_t end, uint32_t m, uint32_t n, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    uint32_t outputLimit, uint32_t block)
{
    constexpr uint32_t width = 8;
    constexpr uint32_t outWidth = Mode == 2 ? 16 : (Mode == 1 ? 12 : 8);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % kCsrgeam2WarpSize;
    bool bad = uint64_t(m) * outWidth > outputLimit || rowA[0] != int32_t(baseA) ||
               rowB[0] != int32_t(baseB) || rowC[0] != int32_t(baseC);
    for (uint32_t r = first + tid; r <= end; r += kCcsrgeam2MixedThreads) {
        bad |= uint32_t(rowA[r]) != r * width + baseA || uint32_t(rowB[r]) != r * width + baseB ||
               uint32_t(rowC[r]) != r * outWidth + baseC;
    }
    for (uint32_t local = tid; local < (end - first) * width; local += kCcsrgeam2MixedThreads) {
        const uint32_t pos = first * width + local;
        const uint32_t x = uint32_t(colA[pos]) - baseA;
        const uint32_t y = uint32_t(colB[pos]) - baseB;
        bad |= Ccsrgeam2CheckW8Entry<Mode>(local & 7u, x, y, n);
    }
    Ccsrgeam2CommitMixedFlag(bad, tid, lane, errors, flags, block);
}

template<uint32_t Mode>
__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2MixedThreads) inline void Ccsrgeam2WriteW8(
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ int32_t *__restrict__ colC, __gm__ float *__restrict__ valC,
    uint32_t first, uint32_t end, uint32_t baseA, uint32_t baseB, uint32_t baseC,
    float ar, float ai, float br, float bi)
{
    constexpr uint32_t width = 8;
    const uint32_t tid = threadIdx.x;
    for (uint32_t local = tid; local < (end - first) * width; local += kCcsrgeam2MixedThreads) {
        const uint32_t pos = first * width + local;
        const uint32_t x = uint32_t(colA[pos]) - baseA, y = uint32_t(colB[pos]) - baseB;
        const auto va = Ccsrgeam2ScaleAligned({ar, ai}, valA, int32_t(pos));
        const auto vb = Ccsrgeam2ScaleAligned({br, bi}, valB, int32_t(pos));
        if constexpr (Mode == 2) {
            const bool swap = y < x;
            const uint32_t low = swap ? y : x, high = swap ? x : y;
            const auto vl = swap ? vb : va, vh = swap ? va : vb;
            const Ccsrgeam2PackedCols cols = {int32_t(low + baseC), int32_t(high + baseC)};
            const Ccsrgeam2PackedValues vals = {vl[0], vl[1], vh[0], vh[1]};
            reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC)[pos] = cols;
            reinterpret_cast<__gm__ Ccsrgeam2PackedValues *>(valC)[pos] = vals;
        } else if constexpr (Mode == 0) {
            colC[pos] = int32_t(x + baseC);
            reinterpret_cast<__gm__ Ccsrgeam2PackedValue *>(valC)[pos] = va + vb;
        } else {
            const uint32_t row = pos >> 3, lane8 = pos & 7u;
            if (lane8 < 4) {
                const uint32_t out = row * 12 + lane8;
                colC[out] = int32_t(x + baseC);
                reinterpret_cast<__gm__ Ccsrgeam2PackedValue *>(valC)[out] = va + vb;
            } else {
                const bool swap = y < x;
                const uint32_t low = swap ? y : x, high = swap ? x : y;
                const auto vl = swap ? vb : va, vh = swap ? va : vb;
                const uint32_t pair = row * 6 + lane8 - 2;
                const Ccsrgeam2PackedCols cols = {int32_t(low + baseC), int32_t(high + baseC)};
                const Ccsrgeam2PackedValues vals = {vl[0], vl[1], vh[0], vh[1]};
                reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC)[pair] = cols;
                reinterpret_cast<__gm__ Ccsrgeam2PackedValues *>(valC)[pair] = vals;
            }
        }
    }
}

#endif  // CCSRGEAM2_MIXED_SHORT_H_
