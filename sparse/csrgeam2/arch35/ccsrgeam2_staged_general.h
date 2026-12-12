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

#ifndef CCSRGEAM2_STAGED_GENERAL_H_
#define CCSRGEAM2_STAGED_GENERAL_H_

#include <cstdint>
#include "csrgeam2_tiling_data.h"
#include "csrgeam2_validate.h"
#include "ccsrgeam2_row.h"

constexpr uint32_t kCcsrgeam2GeneralThreads = 512;

struct Ccsrgeam2StageGeneralParams {
    enum : uint32_t {
        First, End, Rows, Columns, NnzA, NnzB, BaseA, BaseB, BaseC, OutputLimit, Block,
        AlphaReal, AlphaImag, BetaReal, BetaImag, Count
    };
    static constexpr uint32_t kUbAlignment = 32;
    static constexpr uint32_t kWordsPerUbBlock = kUbAlignment / sizeof(uint32_t);
    static constexpr uint32_t kStorageWords = (Count + kWordsPerUbBlock - 1) / kWordsPerUbBlock * kWordsPerUbBlock;
};

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2StoreStaged(
    __ubuf__ int32_t *__restrict__ stagedCols, __ubuf__ float *__restrict__ stagedVals,
    uint32_t slot, int32_t col, Ccsrgeam2Coefficient value)
{
    stagedCols[slot] = col;
    stagedVals[2 * slot] = value.real;
    stagedVals[2 * slot + 1] = value.imag;
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2AdvanceCheckedCol(
    __gm__ const int32_t *__restrict__ cols, uint32_t pos, uint32_t end,
    int32_t base, int32_t n, int32_t &col, int32_t &prev)
{
    if (pos >= end) {
        col = INT32_MAX;
        return true;
    }
    const int64_t v = int64_t(cols[pos]) - base;
    if (v <= prev || v >= n) {
        return false;
    }
    col = int32_t(v);
    prev = col;
    return true;
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2CheckedMergeToUb(
    Csrgeam2CheckedRange a, Csrgeam2CheckedRange b, uint32_t oc0, uint32_t oc1, uint32_t outStart,
    int32_t n, int32_t baseA, int32_t baseB, int32_t baseC,
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __ubuf__ int32_t *__restrict__ stagedCols, __ubuf__ float *__restrict__ stagedVals,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    uint32_t pa = a.begin;
    uint32_t pb = b.begin;
    uint32_t dst = oc0;
    int32_t prevA = -1;
    int32_t prevB = -1;
    int32_t ca = INT32_MAX;
    int32_t cb = INT32_MAX;
    if (!Ccsrgeam2AdvanceCheckedCol(colA, pa, a.end, baseA, n, ca, prevA) ||
        !Ccsrgeam2AdvanceCheckedCol(colB, pb, b.end, baseB, n, cb, prevB)) {
        return false;
    }
    while (pa < a.end || pb < b.end) {
        if (dst >= oc1) {
            return false;
        }
        const uint32_t slot = dst - outStart;
        if (ca < cb) {
            Ccsrgeam2StoreStaged(stagedCols, stagedVals, slot, ca + baseC,
                                 Ccsrgeam2Scale(alpha, valA, int32_t(pa)));
            if (!Ccsrgeam2AdvanceCheckedCol(colA, ++pa, a.end, baseA, n, ca, prevA)) {
                return false;
            }
        } else if (cb < ca) {
            Ccsrgeam2StoreStaged(stagedCols, stagedVals, slot, cb + baseC,
                                 Ccsrgeam2Scale(beta, valB, int32_t(pb)));
            if (!Ccsrgeam2AdvanceCheckedCol(colB, ++pb, b.end, baseB, n, cb, prevB)) {
                return false;
            }
        } else {
            const auto va = Ccsrgeam2Scale(alpha, valA, int32_t(pa));
            const auto vb = Ccsrgeam2Scale(beta, valB, int32_t(pb));
            Ccsrgeam2StoreStaged(stagedCols, stagedVals, slot, ca + baseC,
                                 {va.real + vb.real, va.imag + vb.imag});
            if (!Ccsrgeam2AdvanceCheckedCol(colA, ++pa, a.end, baseA, n, ca, prevA) ||
                !Ccsrgeam2AdvanceCheckedCol(colB, ++pb, b.end, baseB, n, cb, prevB)) {
                return false;
            }
        }
        ++dst;
    }
    return dst == oc1;
}

__simt_callee__ __attribute__((always_inline)) inline void Ccsrgeam2MergeSliceToUb(
    int32_t pa, int32_t qa, int32_t pb, int32_t qb, uint32_t dst,
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __ubuf__ int32_t *__restrict__ stagedCols, __ubuf__ float *__restrict__ stagedVals,
    int32_t baseA, int32_t baseB, int32_t baseC,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    while (pa < qa && pb < qb) {
        const int32_t ca = colA[pa] - baseA;
        const int32_t cb = colB[pb] - baseB;
        if (ca < cb) {
            Ccsrgeam2StoreStaged(stagedCols, stagedVals, dst, ca + baseC,
                                 Ccsrgeam2Scale(alpha, valA, int32_t(pa++)));
        } else if (cb < ca) {
            Ccsrgeam2StoreStaged(stagedCols, stagedVals, dst, cb + baseC,
                                 Ccsrgeam2Scale(beta, valB, int32_t(pb++)));
        } else {
            const auto va = Ccsrgeam2Scale(alpha, valA, int32_t(pa++));
            const auto vb = Ccsrgeam2Scale(beta, valB, int32_t(pb++));
            Ccsrgeam2StoreStaged(stagedCols, stagedVals, dst, ca + baseC,
                                 {va.real + vb.real, va.imag + vb.imag});
        }
        ++dst;
    }
    while (pa < qa) {
        Ccsrgeam2StoreStaged(stagedCols, stagedVals, dst++, colA[pa] - baseA + baseC,
                             Ccsrgeam2Scale(alpha, valA, int32_t(pa)));
        ++pa;
    }
    while (pb < qb) {
        Ccsrgeam2StoreStaged(stagedCols, stagedVals, dst++, colB[pb] - baseB + baseC,
                             Ccsrgeam2Scale(beta, valB, int32_t(pb)));
        ++pb;
    }
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2StageSingleElement(
    uint32_t pos, uint32_t oc0, uint32_t oc1, uint32_t outStart, int32_t n, int32_t baseIn, int32_t baseC,
    __gm__ const int32_t *__restrict__ cols, __gm__ const float *__restrict__ vals,
    __ubuf__ int32_t *__restrict__ stagedCols, __ubuf__ float *__restrict__ stagedVals,
    Ccsrgeam2Coefficient scalar)
{
    const int64_t col = int64_t(cols[pos]) - baseIn;
    if (oc1 - oc0 != 1 || col < 0 || col >= n) {
        return false;
    }
    Ccsrgeam2StoreStaged(stagedCols, stagedVals, oc0 - outStart, int32_t(col) + baseC,
                         Ccsrgeam2Scale(scalar, vals, int32_t(pos)));
    return true;
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2StageLightRow(
    Csrgeam2CheckedRange a, Csrgeam2CheckedRange b, uint32_t oc0, uint32_t oc1, uint32_t outStart,
    int32_t n, int32_t baseA, int32_t baseB, int32_t baseC, bool allowHeavy,
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __ubuf__ int32_t *__restrict__ stagedCols, __ubuf__ float *__restrict__ stagedVals,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta, bool &heavy)
{
    const uint32_t la = a.end - a.begin;
    const uint32_t lb = b.end - b.begin;
    if (la + lb >= 32) {
        heavy = allowHeavy;
        return allowHeavy;
    }
    if (la == 0 && lb == 0) {
        return oc1 == oc0;
    }
    if (la == 1 && lb == 0) {
        return Ccsrgeam2StageSingleElement(a.begin, oc0, oc1, outStart, n, baseA, baseC,
                                           colA, valA, stagedCols, stagedVals, alpha);
    }
    if (la == 0 && lb == 1) {
        return Ccsrgeam2StageSingleElement(b.begin, oc0, oc1, outStart, n, baseB, baseC,
                                           colB, valB, stagedCols, stagedVals, beta);
    }
    return Ccsrgeam2CheckedMergeToUb(a, b, oc0, oc1, outStart, n, baseA, baseB, baseC,
        colA, valA, colB, valB, stagedCols, stagedVals, alpha, beta);
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2StageRowEntry(
    uint32_t r, uint32_t outStart, uint32_t outEnd, int32_t n, int32_t nnzA, int32_t nnzB,
    int32_t baseA, int32_t baseB, int32_t baseC, bool allowHeavy,
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __ubuf__ int32_t *__restrict__ stagedCols,
    __ubuf__ float *__restrict__ stagedVals, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta,
    Csrgeam2CheckedRange &a, Csrgeam2CheckedRange &b, uint32_t &oc0, uint32_t &oc1, bool &heavy)
{
    if (!Csrgeam2ReadRange(rowA, r, baseA, nnzA, a) || !Csrgeam2ReadRange(rowB, r, baseB, nnzB, b)) {
        return false;
    }
    const int64_t c0 = int64_t(rowC[r]) - baseC;
    const int64_t c1 = int64_t(rowC[r + 1]) - baseC;
    if (c0 < int64_t(outStart) || c1 < c0 || c1 > int64_t(outEnd)) {
        return false;
    }
    oc0 = uint32_t(c0);
    oc1 = uint32_t(c1);
    return Ccsrgeam2StageLightRow(a, b, oc0, oc1, outStart, n, baseA, baseB, baseC, allowHeavy,
        colA, valA, colB, valB, stagedCols, stagedVals, alpha, beta, heavy);
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2StageHeavyRows(
    uint32_t pending, uint32_t lane, uint32_t outStart, int32_t n, int32_t baseA, int32_t baseB, int32_t baseC,
    Csrgeam2CheckedRange a, Csrgeam2CheckedRange b, uint32_t oc0, uint32_t oc1,
    __gm__ const int32_t *__restrict__ colA, __gm__ const float *__restrict__ valA,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __ubuf__ int32_t *__restrict__ stagedCols, __ubuf__ float *__restrict__ stagedVals,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    bool valid = true;
    while (pending) {
        const uint32_t owner = __builtin_ctz(pending);
        pending &= pending - 1;
        const uint32_t a0 = asc_shfl(a.begin, owner);
        const uint32_t a1 = asc_shfl(a.end, owner);
        const uint32_t b0 = asc_shfl(b.begin, owner);
        const uint32_t b1 = asc_shfl(b.end, owner);
        const uint32_t c0 = asc_shfl(oc0, owner);
        const uint32_t c1 = asc_shfl(oc1, owner);
        if (!Csrgeam2WarpColumnsOrdered(colA, {a0, a1}, baseA, n, lane) ||
            !Csrgeam2WarpColumnsOrdered(colB, {b0, b1}, baseB, n, lane)) {
            valid = false;
            continue;
        }
        const Csrgeam2RowIter row{0, int32_t(a0), int32_t(a1), int32_t(b0), int32_t(b1)};
        const auto slice = Csrgeam2Partition(row, colA, colB, baseA, baseB, lane, false);
        const int32_t cnt = Csrgeam2CountRow(slice, colA, colB, baseA, baseB);
        const int32_t scan = Csrgeam2WarpScan(cnt, lane);
        const int32_t total = asc_shfl(scan, kCsrgeam2WarpSize - 1);
        if (uint32_t(total) != c1 - c0) {
            valid = false;
            continue;
        }
        Ccsrgeam2MergeSliceToUb(slice.beginA, slice.endA, slice.beginB, slice.endB,
            (c0 - outStart) + uint32_t(scan - cnt),
            colA, valA, colB, valB, stagedCols, stagedVals, baseA, baseB, baseC, alpha, beta);
    }
    return valid;
}

__simt_callee__ __attribute__((always_inline)) inline uint32_t Ccsrgeam2ReduceWarpErr(
    bool valid, uint32_t lane, uint32_t warp, uint32_t warps, __ubuf__ uint32_t *__restrict__ warpErr)
{
    const uint32_t mask = asc_ballot(!valid);
    if (!lane) {
        warpErr[warp] = mask;
    }
    asc_syncthreads();
    uint32_t any = 0;
    if (!threadIdx.x) {
        for (uint32_t w = 0; w < warps; ++w) {
            any |= warpErr[w];
        }
    }
    return any;
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2CheckGeneralCapacity(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ rowC, uint32_t first, uint32_t end, int32_t m,
    int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC, uint32_t outputLimit,
    uint32_t &outStart, uint32_t &outEnd, bool &rangeOk)
{
    const bool endpointsOk = rowA[0] == baseA && int64_t(rowA[m]) - baseA == nnzA &&
                             rowB[0] == baseB && int64_t(rowB[m]) - baseB == nnzB &&
                             rowC[0] == baseC;
    const int64_t cStart64 = first < end ? int64_t(rowC[first]) - baseC : 0;
    const int64_t cEnd64 = first < end ? int64_t(rowC[end]) - baseC : 0;
    const int64_t cTotal64 = int64_t(rowC[m]) - baseC;
    rangeOk = endpointsOk && cTotal64 >= 0 && cTotal64 <= int64_t(outputLimit) &&
              cStart64 >= 0 && cEnd64 >= cStart64 && cEnd64 <= cTotal64;
    if (!rangeOk || (cEnd64 - cStart64 > int64_t(kCcsrgeam2GeneralStageCap))) {
        return false;
    }
    outStart = uint32_t(cStart64);
    outEnd = uint32_t(cEnd64);
    return true;
}

__simt_callee__ __attribute__((always_inline)) inline bool Ccsrgeam2StageGeneralRows(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __ubuf__ int32_t *__restrict__ stagedCols,
    __ubuf__ float *__restrict__ stagedVals, uint32_t first, uint32_t end, uint32_t outStart,
    uint32_t outEnd, int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC,
    uint32_t lane, uint32_t warp, __ubuf__ const uint32_t *__restrict__ params)
{
    using Params = Ccsrgeam2StageGeneralParams;
    constexpr uint32_t width = kCsrgeam2WarpSize;
    const Ccsrgeam2Coefficient alpha{__builtin_bit_cast(float, params[Params::AlphaReal]),
        __builtin_bit_cast(float, params[Params::AlphaImag])};
    const Ccsrgeam2Coefficient beta{__builtin_bit_cast(float, params[Params::BetaReal]),
        __builtin_bit_cast(float, params[Params::BetaImag])};
    bool valid = true;
    for (uint32_t baseR = first + warp * width; baseR < end; baseR += kCcsrgeam2GeneralThreads) {
        const uint32_t r = baseR + lane;
        Csrgeam2CheckedRange a{};
        Csrgeam2CheckedRange b{};
        uint32_t oc0 = 0;
        uint32_t oc1 = 0;
        bool heavy = false;
        if (r < end) {
            valid &= Ccsrgeam2StageRowEntry(r, outStart, outEnd, n, nnzA, nnzB, baseA, baseB, baseC, true,
                rowA, colA, valA, rowB, colB, valB, rowC, stagedCols, stagedVals, alpha, beta,
                a, b, oc0, oc1, heavy);
        }
        const uint32_t pending = asc_ballot(heavy);
        if (pending) {
            valid &= Ccsrgeam2StageHeavyRows(pending, lane, outStart, n, baseA, baseB, baseC, a, b, oc0, oc1,
                colA, valA, colB, valB, stagedCols, stagedVals, alpha, beta);
        }
    }
    return valid;
}

__simt_vf__ __aicore__ __launch_bounds__(kCcsrgeam2GeneralThreads) inline void Ccsrgeam2StageGeneral(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ flags,
    __ubuf__ int32_t *__restrict__ stagedCols, __ubuf__ float *__restrict__ stagedVals,
    __ubuf__ uint32_t *__restrict__ outMeta, __ubuf__ uint32_t *__restrict__ warpErr,
    __ubuf__ const uint32_t *__restrict__ params)
{
    using Params = Ccsrgeam2StageGeneralParams;
    constexpr uint32_t width = kCsrgeam2WarpSize;
    constexpr uint32_t warps = kCcsrgeam2GeneralThreads / width;
    const uint32_t first = params[Params::First];
    const uint32_t end = params[Params::End];
    const int32_t n = static_cast<int32_t>(params[Params::Columns]);
    const int32_t nnzA = static_cast<int32_t>(params[Params::NnzA]);
    const int32_t nnzB = static_cast<int32_t>(params[Params::NnzB]);
    const int32_t baseA = static_cast<int32_t>(params[Params::BaseA]);
    const int32_t baseB = static_cast<int32_t>(params[Params::BaseB]);
    const int32_t baseC = static_cast<int32_t>(params[Params::BaseC]);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % width;
    const uint32_t warp = tid / width;
    uint32_t outStart = 0;
    uint32_t outEnd = 0;
    bool rangeOk = false;
    const bool capacityOk = Ccsrgeam2CheckGeneralCapacity(rowA, rowB, rowC, first, end,
        static_cast<int32_t>(params[Params::Rows]), nnzA, nnzB, baseA, baseB, baseC, params[Params::OutputLimit],
        outStart, outEnd, rangeOk);
    if (!tid) {
        outMeta[0] = capacityOk ? outStart : 0u;
        outMeta[1] = capacityOk ? (outEnd - outStart) : 0u;
    }
    if (!capacityOk) {
        if (!tid) {
            flags[params[Params::Block]] = !rangeOk ? 1u : kCcsrgeam2NeedsGeneralValidation;
            asc_threadfence();
        }
        return;
    }
    const bool valid = Ccsrgeam2StageGeneralRows(rowA, colA, valA, rowB, colB, valB, rowC, stagedCols,
        stagedVals, first, end, outStart, outEnd, n, nnzA, nnzB, baseA, baseB, baseC, lane, warp, params);
    const uint32_t any = Ccsrgeam2ReduceWarpErr(valid, lane, warp, warps, warpErr);
    if (!tid) {
        flags[params[Params::Block]] = any ? 1u : 0u;
    }
    asc_threadfence();
}

// Single-block AIV_ONLY fused strict validator + UB-staged compute for small matrices
// (nnzA + nnzB <= kCcsrgeam2SmallStageCap). Eliminates MIX_AIV_1_0 and cross-core SyncAll latency.
__simt_vf__ __aicore__ __launch_bounds__(256) inline void Ccsrgeam2StageSmall(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const float *__restrict__ valA, __gm__ const int32_t *__restrict__ rowB,
    __gm__ const int32_t *__restrict__ colB, __gm__ const float *__restrict__ valB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ flags,
    __ubuf__ int32_t *__restrict__ stagedCols, __ubuf__ float *__restrict__ stagedVals,
    __ubuf__ uint32_t *__restrict__ outMeta, __ubuf__ uint32_t *__restrict__ warpErr,
    int32_t m, int32_t n, int32_t nnzA, int32_t nnzB,
    int32_t baseA, int32_t baseB, int32_t baseC, uint32_t outputLimit,
    float ar, float ai, float br, float bi)
{
    constexpr uint32_t width = kCsrgeam2WarpSize;
    constexpr uint32_t warps = 256u / width;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % width;
    const uint32_t warp = tid / width;
    const bool endpointsOk = rowA[0] == baseA && int64_t(rowA[m]) - baseA == nnzA &&
                             rowB[0] == baseB && int64_t(rowB[m]) - baseB == nnzB &&
                             rowC[0] == baseC;
    const int64_t cTotal64 = int64_t(rowC[m]) - baseC;
    const bool rangeOk = endpointsOk && cTotal64 >= 0 && cTotal64 <= int64_t(outputLimit) &&
                         cTotal64 <= int64_t(nnzA) + nnzB && cTotal64 <= int64_t(kCcsrgeam2SmallStageCap);
    if (!rangeOk) {
        if (!tid) {
            outMeta[0] = 0u;
            outMeta[1] = 0u;
            flags[0] = kCcsrgeam2NeedsGeneralValidation;
            asc_threadfence();
        }
        return;
    }
    const uint32_t outEnd = uint32_t(cTotal64);
    const Ccsrgeam2Coefficient alpha{ar, ai};
    const Ccsrgeam2Coefficient beta{br, bi};
    bool valid = true;
    const uint32_t um = uint32_t(m);
    for (uint32_t baseR = warp * width; baseR < um; baseR += 256u) {
        const uint32_t r = baseR + lane;
        Csrgeam2CheckedRange a{};
        Csrgeam2CheckedRange b{};
        uint32_t oc0 = 0;
        uint32_t oc1 = 0;
        bool heavy = false;
        if (r < um) {
            valid &= Ccsrgeam2StageRowEntry(r, 0u, outEnd, n, nnzA, nnzB, baseA, baseB, baseC, false,
                rowA, colA, valA, rowB, colB, valB, rowC, stagedCols, stagedVals, alpha, beta,
                a, b, oc0, oc1, heavy);
        }
    }
    const uint32_t any = Ccsrgeam2ReduceWarpErr(valid, lane, warp, warps, warpErr);
    if (!tid) {
        outMeta[0] = any ? 0u : 1u;
        outMeta[1] = any ? 0u : outEnd;
        flags[0] = any ? kCcsrgeam2NeedsGeneralValidation : 0u;
    }
    asc_threadfence();
}

#endif  // CCSRGEAM2_STAGED_GENERAL_H_
