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
 * \file ccsrgeam2_validate_kernel.cpp
 * \brief csrgeam2 设备侧 CSR 结构校验 kernel 实现（仅 arch35 可用）。
 */

#include "ccsrgeam2_kernel_common.h"

__simt_callee__ __attribute__((always_inline)) inline void Csrgeam2ResolveHeavyValidate(
    uint32_t pending, uint32_t r, uint32_t lane, bool countUnion,
    Csrgeam2CheckedRange a, Csrgeam2CheckedRange b,
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA,
    __gm__ const int32_t *rowB, __gm__ const int32_t *colB, __gm__ const int32_t *rowC,
    int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC,
    uint32_t &count)
{
    while (pending) {
        const uint32_t owner = __builtin_ctz(pending);
        pending &= pending - 1;
        const uint32_t hr = asc_shfl(r, owner);
        if (!countUnion) {
            const uint32_t a0 = asc_shfl(a.begin, owner);
            const uint32_t a1 = asc_shfl(a.end, owner);
            const uint32_t b0 = asc_shfl(b.begin, owner);
            const uint32_t b1 = asc_shfl(b.end, owner);
            const bool ok = Csrgeam2WarpColumnsOrdered(colA, {a0, a1}, baseA, n, lane) &&
                            Csrgeam2WarpColumnsOrdered(colB, {b0, b1}, baseB, n, lane);
            if (lane == owner) {
                count = ok ? 0u : kCsrgeam2InvalidCsr;
            }
            continue;
        }
        const int32_t hc = Csrgeam2CheckedRowCount(rowA, colA, rowB, colB, hr, n, nnzA, nnzB, baseA, baseB, lane);
        if (lane == owner) {
            if (hc < 0 || !Csrgeam2RowCMatch(rowC, hr, baseC, int64_t(hc))) {
                count = kCsrgeam2InvalidCsr;
            } else {
                count = uint32_t(hc);
            }
        }
    }
}

__simt_callee__ __attribute__((always_inline)) inline void Csrgeam2CommitWarpPartial(
    uint32_t partial, uint32_t lane, uint32_t limit, uint32_t warp, __gm__ uint32_t *partials)
{
    const uint32_t reduced = Csrgeam2WarpReduceCheckedCount(partial, lane, limit);
    if (!lane) {
        partials[warp] = reduced;
    }
}

template <bool FlatColumns>
__simt_callee__ __attribute__((always_inline)) inline uint32_t Csrgeam2ValidateInitPartial(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC,
    uint32_t warp, uint32_t lane, uint32_t gridWarps, Csrgeam2ValidationTilingData t)
{
    uint32_t partial = (warp == 0 && lane == 0 && !Csrgeam2ValidEndpoints(rowA, rowB, rowC, t))
        ? kCsrgeam2InvalidCsr : 0u;
    if constexpr (FlatColumns) {
        const uint32_t worker = warp * kCsrgeam2WarpSize + lane;
        const uint32_t workers = gridWarps * kCsrgeam2WarpSize;
        if (!Csrgeam2FlatColumnsOrdered(rowA, colA, t.m, t.n, t.nnzA, t.baseA, worker, workers) ||
            !Csrgeam2FlatColumnsOrdered(rowB, colB, t.m, t.n, t.nnzB, t.baseB, worker, workers)) {
            partial = kCsrgeam2InvalidCsr;
        }
    }
    return partial;
}

template <bool FlatColumns>
__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2ValidationThreads) inline void Csrgeam2ValidateCsr(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, __gm__ uint32_t *partials,
    int32_t m, int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC,
    uint32_t countUnion, uint32_t blocks, uint32_t warpsPerBlock, uint32_t block)
{
    const Csrgeam2ValidationTilingData t{m, n, nnzA, nnzB, baseA, baseB, baseC, countUnion, blocks, warpsPerBlock};
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = block * warpsPerBlock + threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t gridWarps = blocks * warpsPerBlock;
    const uint32_t limit = static_cast<uint32_t>(INT32_MAX - t.baseC);
    uint32_t partial = Csrgeam2ValidateInitPartial<FlatColumns>(rowA, colA, rowB, colB, rowC, warp, lane, gridWarps, t);
    for (uint64_t baseR = uint64_t(warp) * kCsrgeam2WarpSize;
         baseR < static_cast<uint32_t>(t.m);
         baseR += uint64_t(gridWarps) * kCsrgeam2WarpSize) {
        if (asc_ballot(partial == kCsrgeam2InvalidCsr)) {
            break;
        }
        const uint64_t r = baseR + lane;
        const bool active = r < static_cast<uint32_t>(t.m);
        uint32_t count = 0;
        bool heavy = false;
        Csrgeam2CheckedRange a{};
        Csrgeam2CheckedRange b{};
        if (active) {
            if constexpr (FlatColumns) {
                count = Csrgeam2ValidateRow<true>(rowA, colA, rowB, colB, rowC, static_cast<uint32_t>(r), t);
            } else {
                count = Csrgeam2ValidateLightRow(rowA, colA, rowB, colB, rowC, uint32_t(r), n, nnzA, nnzB,
                                                 baseA, baseB, baseC, t.countUnion != 0, true, a, b, heavy);
            }
        }
        const uint32_t pending = asc_ballot(heavy);
        if (pending) {
            Csrgeam2ResolveHeavyValidate(pending, uint32_t(r), lane, t.countUnion != 0, a, b,
                                         rowA, colA, rowB, colB, rowC, n, nnzA, nnzB, baseA, baseB, baseC, count);
        }
        if (active) {
            partial = Csrgeam2CheckedCountAdd(partial, count, limit);
        }
    }
    Csrgeam2CommitWarpPartial(partial, lane, limit, warp, partials);
}

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2ValidationThreads) inline void Csrgeam2ValidateWarpRows(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, __gm__ uint32_t *partials,
    int32_t m, int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC,
    uint32_t blocks, uint32_t warpsPerBlock, uint32_t block)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = block * warpsPerBlock + threadIdx.x / kCsrgeam2WarpSize;
    uint32_t total = 0;
    if (warp == 0 && (rowA[0] != baseA || rowB[0] != baseB || rowC[0] != baseC ||
        int64_t(rowA[m]) - baseA != nnzA || int64_t(rowB[m]) - baseB != nnzB)) {
        total = kCsrgeam2InvalidCsr;
    }
    for (uint64_t r = warp; r < uint32_t(m) && total != kCsrgeam2InvalidCsr; r += blocks * warpsPerBlock) {
        const int32_t count = Csrgeam2CheckedRowCount(rowA, colA, rowB, colB, r, n, nnzA, nnzB, baseA, baseB, lane);
        const int32_t begin = rowC[r];
        const int32_t end = rowC[r + 1];
        if (count < 0 || begin < baseC || int64_t(end) - begin != count) {
            total = kCsrgeam2InvalidCsr;
            break;
        }
        total = Csrgeam2CheckedCountAdd(total, uint32_t(count), INT32_MAX - baseC);
    }
    if (lane == 0) {
        partials[warp] = total;
    }
}

template <bool FlatColumns>
__aicore__ inline void Csrgeam2LaunchValidation(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR partials,
    Csrgeam2ValidationTilingData tiling)
{
    asc_vf_call<Csrgeam2ValidateCsr<FlatColumns>>(dim3{tiling.warpsPerBlock * kCsrgeam2WarpSize},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB,
        (__gm__ const int32_t *)colB, (__gm__ const int32_t *)rowC, (__gm__ uint32_t *)partials,
        tiling.m, tiling.n, tiling.nnzA, tiling.nnzB, tiling.baseA, tiling.baseB, tiling.baseC,
        tiling.countUnion, tiling.numBlocks, tiling.warpsPerBlock,
        static_cast<uint32_t>(AscendC::GetBlockIdx()));
}

template <bool Wide>
__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2ValidationThreads) inline void Csrgeam2ValidateSingle(
    __gm__ const int32_t *rows, __gm__ const int32_t *emptyRows, __gm__ const int32_t *cols,
    __gm__ const int32_t *outRows, __gm__ uint32_t *partials, uint32_t m, int32_t n, int32_t nnz,
    int32_t base, int32_t emptyBase, int32_t outBase, uint32_t gridWarps, uint32_t firstWarp)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = firstWarp + threadIdx.x / kCsrgeam2WarpSize;
    const bool valid = Csrgeam2SingleLaneValid<Wide>(rows, emptyRows, cols, outRows, m, n, nnz, base,
                                                     emptyBase, outBase, warp, lane, gridWarps);
    const uint32_t invalid = asc_ballot(!valid);
    if (lane == 0) {
        partials[warp] = invalid ? kCsrgeam2InvalidCsr : (warp == 0 ? uint32_t(nnz) : 0U);
    }
}

extern "C" __global__ __aicore__ void csrgeam2_validate_single_kernel(GM_ADDR rowA, GM_ADDR colA,
    GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR partials, Csrgeam2ValidationTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const bool useA = t.nnzB == 0;
    const int32_t count = useA ? t.nnzA : t.nnzB;
    const auto *rows = (__gm__ const int32_t *)(useA ? rowA : rowB);
    const auto *empty = (__gm__ const int32_t *)(useA ? rowB : rowA);
    const auto *cols = (__gm__ const int32_t *)(useA ? colA : colB);
    const auto *out = (__gm__ const int32_t *)rowC;
    auto *flags = (__gm__ uint32_t *)partials;
    const int32_t base = useA ? t.baseA : t.baseB;
    const int32_t emptyBase = useA ? t.baseB : t.baseA;
    const uint32_t warps = t.numBlocks * t.warpsPerBlock;
    const uint32_t first = static_cast<uint32_t>(AscendC::GetBlockIdx()) * t.warpsPerBlock;
    const dim3 threads{t.warpsPerBlock * kCsrgeam2WarpSize};
    if (count >= int64_t(t.m) * kCsrgeam2SingleWarpEntriesPerRow) {
        asc_vf_call<Csrgeam2ValidateSingle<true>>(threads, rows, empty, cols, out, flags, uint32_t(t.m), t.n,
            count, base, emptyBase, t.baseC, warps, first);
    } else {
        asc_vf_call<Csrgeam2ValidateSingle<false>>(threads, rows, empty, cols, out, flags, uint32_t(t.m), t.n,
            count, base, emptyBase, t.baseC, warps, first);
    }
}

extern "C" __global__ __aicore__ void csrgeam2_validate_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR partials,
    Csrgeam2ValidationTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tiling.warpRows) {
        asc_vf_call<Csrgeam2ValidateWarpRows>(dim3{tiling.warpsPerBlock * kCsrgeam2WarpSize},
            (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB,
            (__gm__ const int32_t *)colB, (__gm__ const int32_t *)rowC, (__gm__ uint32_t *)partials,
            tiling.m, tiling.n, tiling.nnzA, tiling.nnzB, tiling.baseA, tiling.baseB, tiling.baseC,
            tiling.numBlocks, tiling.warpsPerBlock, static_cast<uint32_t>(AscendC::GetBlockIdx()));
        return;
    }
    const int32_t smaller = tiling.nnzA < tiling.nnzB ? tiling.nnzA : tiling.nnzB;
    const int32_t larger = tiling.nnzA > tiling.nnzB ? tiling.nnzA : tiling.nnzB;
    const bool comparable = int64_t(larger) <= 4LL * smaller;
    const bool sparseRows = int64_t(tiling.nnzA) + tiling.nnzB <= 2LL * tiling.m;
    const bool possibleFullRow = tiling.n >= int32_t(2 * kCsrgeam2WarpSize) && larger >= tiling.n;
    if (comparable && sparseRows && possibleFullRow) {
        Csrgeam2LaunchValidation<true>(rowA, colA, rowB, colB, rowC, partials, tiling);
    } else {
        Csrgeam2LaunchValidation<false>(rowA, colA, rowB, colB, rowC, partials, tiling);
    }
}

template <uint32_t Width>
__simt_callee__ __attribute__((always_inline)) inline bool Csrgeam2CheckDisjointRowsRegular(
    __gm__ const int32_t *rowA, __gm__ const int32_t *rowB, __gm__ const int32_t *rowC,
    uint32_t first, uint32_t last, uint32_t lane, Csrgeam2ValidationTilingData t)
{
    bool regular = true;
    for (uint32_t r = first + lane; r <= last; r += kCsrgeam2WarpSize) {
        const uint32_t start = uint32_t(rowA[r]) - uint32_t(t.baseA);
        regular &= start <= uint32_t(t.nnzA) && !(start & (Width - 1)) &&
                   uint32_t(rowB[r]) - uint32_t(t.baseB) == start &&
                   uint32_t(rowC[r]) - uint32_t(t.baseC) == 2 * start;
        if (r < last) {
            const uint32_t end = uint32_t(rowA[r + 1]) - uint32_t(t.baseA);
            regular &= end == start || end == start + Width;
        }
    }
    return !asc_ballot(!regular);
}

template <uint32_t Width>
__simt_callee__ __attribute__((always_inline)) inline bool Csrgeam2CheckDisjointColsOrdered(
    __gm__ const int32_t *colA, __gm__ const int32_t *colB,
    uint32_t begin, uint32_t end, uint32_t lane, Csrgeam2ValidationTilingData t)
{
    using Int4 = int32_t __attribute__((vector_size(16)));
    const auto *aa = reinterpret_cast<__gm__ const Int4 *>(colA);
    const auto *bb = reinterpret_cast<__gm__ const Int4 *>(colB);
    bool ordered = true;
    for (uint32_t i = begin; i < end; i += kCsrgeam2WarpSize) {
        const bool active = i + lane < end;
        Int4 a{};
        Int4 b{};
        if (active) {
            a = aa[i + lane];
            b = bb[i + lane];
        }
        uint32_t low[4];
        uint32_t high[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t x = uint32_t(a[j]) - uint32_t(t.baseA);
            const uint32_t y = uint32_t(b[j]) - uint32_t(t.baseB);
            low[j] = x < y ? x : y;
            high[j] = x > y ? x : y;
            if (active) {
                ordered &= high[j] < uint32_t(t.n) && x != y;
            }
        }
        const uint32_t left = asc_shfl_up(high[3], 1);
        const bool rowStart = (lane & (Width / 4 - 1)) == 0;
        if (active) {
            ordered &= (rowStart || left < low[0]) && high[0] < low[1] && high[1] < low[2] && high[2] < low[3];
        }
    }
    return !asc_ballot(!ordered);
}

template <uint32_t Width>
__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2ValidationThreads) inline void Csrgeam2CheckDisjointPairs(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, __gm__ uint32_t *partials,
    Csrgeam2ValidationTilingData t, uint32_t block)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = block * t.warpsPerBlock + threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t warps = t.numBlocks * t.warpsPerBlock;
    const uint32_t span = (uint32_t(t.m) + warps - 1) / warps;
    const uint32_t first = warp * span;
    if (first >= uint32_t(t.m)) {
        if (!lane) {
            partials[warp] = kCsrgeam2DisjointPairProof;
        }
        return;
    }
    const uint32_t last = first + span < uint32_t(t.m) ? first + span : uint32_t(t.m);
    if (warp == 0 && !Csrgeam2ValidEndpoints(rowA, rowB, rowC, t)) {
        if (!lane) {
            partials[warp] = kCsrgeam2InvalidCsr;
        }
        return;
    }
    if (Csrgeam2CheckDisjointRowsRegular<Width>(rowA, rowB, rowC, first, last, lane, t)) {
        const uint32_t begin = (uint32_t(rowA[first]) - uint32_t(t.baseA)) / 4;
        const uint32_t end = (uint32_t(rowA[last]) - uint32_t(t.baseA)) / 4;
        if (Csrgeam2CheckDisjointColsOrdered<Width>(colA, colB, begin, end, lane, t)) {
            if (!lane) {
                partials[warp] = kCsrgeam2DisjointPairProof | (8 * (end - begin));
            }
            return;
        }
    }
    const uint32_t limit = static_cast<uint32_t>(INT32_MAX - t.baseC);
    uint32_t count = 0;
    for (uint32_t r = first + lane; r < last; r += kCsrgeam2WarpSize) {
        count = Csrgeam2CheckedCountAdd(count, Csrgeam2ValidateRow(rowA, colA, rowB, colB, rowC, r, t), limit);
    }
    count = Csrgeam2WarpReduceCheckedCount(count, lane, limit);
    if (!lane) {
        partials[warp] = count;
    }
}

extern "C" __global__ __aicore__ void csrgeam2_check_disjoint_pairs_kernel(GM_ADDR rowA, GM_ADDR colA,
    GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR partials, Csrgeam2ValidationTilingData t, uint32_t width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const dim3 threads{t.warpsPerBlock * kCsrgeam2WarpSize};
    const uint32_t block = AscendC::GetBlockIdx();
    if (width == 8) {
        asc_vf_call<Csrgeam2CheckDisjointPairs<8>>(threads, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, (__gm__ uint32_t *)partials, t, block);
    } else if (width == 32) {
        asc_vf_call<Csrgeam2CheckDisjointPairs<32>>(threads, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, (__gm__ uint32_t *)partials, t, block);
    } else {
        asc_vf_call<Csrgeam2CheckDisjointPairs<128>>(threads, (__gm__ const int32_t *)rowA,
            (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
            (__gm__ const int32_t *)rowC, (__gm__ uint32_t *)partials, t, block);
    }
}

template <bool AllowHeavy>
__simt_vf__ __aicore__ __launch_bounds__(256) inline void Csrgeam2ValidateCompact(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ partials,
    int32_t m, int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC,
    uint32_t blocks, uint32_t warpsPerBlock, uint32_t block)
{
    const Csrgeam2ValidationTilingData t{m, n, nnzA, nnzB, baseA, baseB, baseC, 1u, blocks, warpsPerBlock, 0u};
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warp = block * warpsPerBlock + threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t gridWarps = blocks * warpsPerBlock;
    const uint32_t limit = static_cast<uint32_t>(INT32_MAX - baseC);
    uint32_t partial = 0;
    if (warp == 0 && lane == 0 && !Csrgeam2ValidEndpoints(rowA, rowB, rowC, t)) {
        partial = kCsrgeam2InvalidCsr;
    }
    for (uint32_t baseR = warp * kCsrgeam2WarpSize; baseR < uint32_t(m); baseR += gridWarps * kCsrgeam2WarpSize) {
        if (asc_ballot(partial == kCsrgeam2InvalidCsr)) {
            break;
        }
        const uint32_t r = baseR + lane;
        const bool active = r < uint32_t(m);
        uint32_t count = 0;
        bool heavy = false;
        Csrgeam2CheckedRange a{};
        Csrgeam2CheckedRange b{};
        if (active) {
            count = Csrgeam2ValidateLightRow(rowA, colA, rowB, colB, rowC, r, n, nnzA, nnzB,
                                             baseA, baseB, baseC, true, AllowHeavy, a, b, heavy);
        }
        if constexpr (AllowHeavy) {
            const uint32_t pending = asc_ballot(heavy);
            if (pending) {
                Csrgeam2ResolveHeavyValidate(pending, r, lane, true, a, b, rowA, colA, rowB, colB, rowC,
                                             n, nnzA, nnzB, baseA, baseB, baseC, count);
            }
        }
        if (active) {
            partial = Csrgeam2CheckedCountAdd(partial, count, limit);
        }
    }
    Csrgeam2CommitWarpPartial(partial, lane, limit, warp, partials);
}

template <bool AllowHeavy>
__aicore__ inline void Csrgeam2LaunchCompactValidation(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR partials,
    Csrgeam2ValidationTilingData t)
{
    asc_vf_call<Csrgeam2ValidateCompact<AllowHeavy>>(dim3{t.warpsPerBlock * kCsrgeam2WarpSize},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
        (__gm__ const int32_t *)rowC, (__gm__ uint32_t *)partials,
        t.m, t.n, t.nnzA, t.nnzB, t.baseA, t.baseB, t.baseC,
        t.numBlocks, t.warpsPerBlock, static_cast<uint32_t>(AscendC::GetBlockIdx()));
}

extern "C" __global__ __aicore__ void csrgeam2_validate_lean_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR partials,
    Csrgeam2ValidationTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Csrgeam2LaunchCompactValidation<true>(rowA, colA, rowB, colB, rowC, partials, t);
}

extern "C" __global__ __aicore__ void csrgeam2_validate_tiny_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR partials,
    Csrgeam2ValidationTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Csrgeam2LaunchCompactValidation<false>(rowA, colA, rowB, colB, rowC, partials, t);
}

__simt_callee__ __attribute__((always_inline)) inline uint32_t Csrgeam2Sub8UnionCount(
    bool active, uint32_t k, uint32_t baseLane, uint32_t la, uint32_t lb,
    int32_t aCol, int32_t bCol, bool smallB)
{
    if (smallB) {
        bool aMatched = false;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const int32_t bj = asc_shfl(bCol, baseLane + j);
            if (active && k < la && j < lb && bj == aCol) {
                aMatched = true;
            }
        }
        const uint32_t mMask = (asc_ballot(active && k < la && aMatched) >> baseLane) & 0xFFu;
        return la + lb - uint32_t(__builtin_popcount(mMask));
    }
    bool bMatched = false;
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        const int32_t aj = asc_shfl(aCol, baseLane + j);
        if (active && k < lb && j < la && aj == bCol) {
            bMatched = true;
        }
    }
    const uint32_t unmMask = (asc_ballot(active && k < lb && !bMatched) >> baseLane) & 0xFFu;
    return la + uint32_t(__builtin_popcount(unmMask));
}

__simt_callee__ __attribute__((always_inline)) inline bool Csrgeam2Sub8LaneBad(
    bool active, uint32_t k, uint32_t la, uint32_t lb, uint32_t ua, uint32_t ub, uint32_t n)
{
    const uint32_t prevA = asc_shfl_up(ua, 1);
    const uint32_t prevB = asc_shfl_up(ub, 1);
    bool laneBad = false;
    if (active) {
        if (k < la) {
            laneBad |= (ua >= n || (k > 0 && ua <= prevA));
        }
        if (k < lb) {
            laneBad |= (ub >= n || (k > 0 && ub <= prevB));
        }
    }
    return laneBad;
}

__simt_callee__ __attribute__((always_inline)) inline bool Csrgeam2TrySub8UniformRow(
    bool active, uint32_t r, uint32_t k, uint32_t baseLane, uint32_t wA, uint32_t wB,
    int32_t n, int32_t baseA, int32_t baseB, int32_t baseC, uint32_t limit,
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ const int32_t *__restrict__ rowC, uint32_t &partial)
{
    const uint32_t ua = (active && k < wA) ? (uint32_t(colA[r * wA + k]) - uint32_t(baseA)) : uint32_t(INT32_MAX);
    const uint32_t ub = (active && k < wB) ? (uint32_t(colB[r * wB + k]) - uint32_t(baseB)) : uint32_t(INT32_MAX);
    bool uOk = true;
    int64_t c0 = 0;
    int64_t c1 = 0;
    if (active) {
        uOk = uint32_t(rowA[r]) == r * wA + uint32_t(baseA) &&
              uint32_t(rowA[r + 1]) == (r + 1u) * wA + uint32_t(baseA) &&
              uint32_t(rowB[r]) == r * wB + uint32_t(baseB) &&
              uint32_t(rowB[r + 1]) == (r + 1u) * wB + uint32_t(baseB);
        c0 = int64_t(rowC[r]) - baseC;
        c1 = int64_t(rowC[r + 1]) - baseC;
    }
    if (asc_ballot(!uOk)) {
        return false;
    }
    bool laneBad = Csrgeam2Sub8LaneBad(active, k, wA, wB, ua, ub, uint32_t(n));
    if (active && (c0 < 0 || c1 < c0)) {
        laneBad = true;
    }
    const uint32_t subBad = (asc_ballot(laneBad) >> baseLane) & 0xFFu;
    const uint32_t unionEst = Csrgeam2Sub8UnionCount(active, k, baseLane, wA, wB, int32_t(ua), int32_t(ub), wB <= 4u);
    if (active && k == 0) {
        const uint32_t cnt = (!subBad && c1 - c0 == int64_t(unionEst)) ? unionEst : kCsrgeam2InvalidCsr;
        partial = Csrgeam2CheckedCountAdd(partial, cnt, limit);
    }
    return true;
}

__simt_callee__ __attribute__((always_inline)) inline uint32_t Csrgeam2Sub8GeneralRowCount(
    bool rangeOk, bool fast, uint32_t subBad, uint32_t unionEst, int64_t c0, int64_t c1,
    Csrgeam2CheckedRange a, Csrgeam2CheckedRange b, int32_t n, int32_t baseA, int32_t baseB,
    __gm__ const int32_t *__restrict__ colA, __gm__ const int32_t *__restrict__ colB)
{
    if (!rangeOk) {
        return kCsrgeam2InvalidCsr;
    }
    if (fast) {
        return (!subBad && c1 - c0 == int64_t(unionEst)) ? unionEst : kCsrgeam2InvalidCsr;
    }
    const uint32_t cnt = Csrgeam2CheckedUnion({colA, a, baseA, -1}, {colB, b, baseB, -1}, n);
    return (cnt != kCsrgeam2InvalidCsr && c1 - c0 == int64_t(cnt)) ? cnt : kCsrgeam2InvalidCsr;
}

__simt_callee__ __attribute__((always_inline)) inline void Csrgeam2ValidateSub8GeneralRow(
    bool active, uint32_t r, uint32_t k, uint32_t baseLane, int32_t n, int32_t nnzA, int32_t nnzB,
    int32_t baseA, int32_t baseB, int32_t baseC, uint32_t limit,
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ const int32_t *__restrict__ rowC, uint32_t &partial, bool &allSub8)
{
    Csrgeam2CheckedRange a{};
    Csrgeam2CheckedRange b{};
    bool rangeOk = false;
    bool fast = false;
    int64_t c0 = 0;
    int64_t c1 = 0;
    uint32_t la = 0;
    uint32_t lb = 0;
    if (active) {
        rangeOk = Csrgeam2ReadRange(rowA, r, baseA, nnzA, a) && Csrgeam2ReadRange(rowB, r, baseB, nnzB, b);
        c0 = int64_t(rowC[r]) - baseC;
        c1 = int64_t(rowC[r + 1]) - baseC;
        rangeOk = rangeOk && c0 >= 0 && c1 >= c0;
        if (rangeOk) {
            la = a.end - a.begin;
            lb = b.end - b.begin;
            fast = la <= 8 && lb <= 8;
        }
        allSub8 &= fast;
    }
    const uint32_t ua = (fast && k < la) ? (uint32_t(colA[a.begin + k]) - uint32_t(baseA)) : uint32_t(INT32_MAX);
    const uint32_t ub = (fast && k < lb) ? (uint32_t(colB[b.begin + k]) - uint32_t(baseB)) : uint32_t(INT32_MAX);
    const uint32_t subBad = (asc_ballot(Csrgeam2Sub8LaneBad(fast, k, la, lb, ua, ub, uint32_t(n))) >> baseLane) & 0xFFu;
    const uint32_t unionEst = Csrgeam2Sub8UnionCount(fast, k, baseLane, la, lb, int32_t(ua), int32_t(ub),
                                                     !asc_ballot(fast && lb > 4u));
    if (active && k == 0) {
        const uint32_t cnt = Csrgeam2Sub8GeneralRowCount(rangeOk, fast, subBad, unionEst, c0, c1,
                                                         a, b, n, baseA, baseB, colA, colB);
        partial = Csrgeam2CheckedCountAdd(partial, cnt, limit);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Csrgeam2ValidateSub8(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ const int32_t *__restrict__ rowC, __gm__ uint32_t *__restrict__ partials,
    int32_t m, int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC,
    uint32_t blocks, uint32_t warpsPerBlock, uint32_t block)
{
    const Csrgeam2ValidationTilingData t{m, n, nnzA, nnzB, baseA, baseB, baseC, 1u, blocks, warpsPerBlock, 0u};
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t sub = lane >> 3;
    const uint32_t k = lane & 7u;
    const uint32_t baseLane = sub << 3;
    const uint32_t warp = block * warpsPerBlock + threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t gridWarps = blocks * warpsPerBlock;
    const uint32_t limit = static_cast<uint32_t>(INT32_MAX - baseC);
    const uint32_t wA = (m > 0 && nnzA % m == 0) ? uint32_t(nnzA / m) : 0u;
    const uint32_t wB = (m > 0 && nnzB % m == 0) ? uint32_t(nnzB / m) : 0u;
    const bool tryUniform = (wA >= 1u && wA <= 8u && wB >= 1u && wB <= 8u);
    uint32_t partial = (warp == 0 && lane == 0 && !Csrgeam2ValidEndpoints(rowA, rowB, rowC, t))
        ? kCsrgeam2InvalidCsr : 0u;
    bool allSub8 = true;
    for (uint32_t baseR = warp * 4u; baseR < uint32_t(m); baseR += gridWarps * 4u) {
        if (asc_ballot(partial == kCsrgeam2InvalidCsr)) {
            break;
        }
        const uint32_t r = baseR + sub;
        const bool active = r < uint32_t(m);
        if (tryUniform && Csrgeam2TrySub8UniformRow(active, r, k, baseLane, wA, wB, n, baseA, baseB, baseC, limit,
                                                    rowA, colA, rowB, colB, rowC, partial)) {
            continue;
        }
        if (tryUniform) {
            allSub8 = false;
        }
        Csrgeam2ValidateSub8GeneralRow(active, r, k, baseLane, n, nnzA, nnzB, baseA, baseB, baseC, limit,
                                       rowA, colA, rowB, colB, rowC, partial, allSub8);
    }
    const bool warpSub8 = !asc_ballot(!allSub8);
    partial = Csrgeam2WarpReduceCheckedCount(partial, lane, limit);
    if (!lane) {
        partials[warp] = (warpSub8 && partial != kCsrgeam2InvalidCsr)
            ? (partial | kCsrgeam2DisjointPairProof) : partial;
    }
}

extern "C" __global__ __aicore__ void csrgeam2_validate_sub8_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR rowC, GM_ADDR partials,
    Csrgeam2ValidationTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<Csrgeam2ValidateSub8>(dim3{t.warpsPerBlock * kCsrgeam2WarpSize},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA,
        (__gm__ const int32_t *)rowB, (__gm__ const int32_t *)colB,
        (__gm__ const int32_t *)rowC, (__gm__ uint32_t *)partials,
        t.m, t.n, t.nnzA, t.nnzB, t.baseA, t.baseB, t.baseC,
        t.numBlocks, t.warpsPerBlock, static_cast<uint32_t>(AscendC::GetBlockIdx()));
}

static bool IsSub8ValidationTiling(GM_ADDR rowC, const Csrgeam2ValidationTilingData &t)
{
    return rowC && !t.warpRows && t.n < INT32_MAX && t.nnzA > 0 && t.nnzB > 0 && t.m > 512 && t.m <= 2048 &&
           int64_t(t.nnzA) + t.nnzB >= 4LL * t.m && int64_t(t.nnzA) + t.nnzB <= 16384;
}

static bool IsSmallMediumValidationTiling(GM_ADDR rowC, const Csrgeam2ValidationTilingData &t)
{
    return rowC && !t.warpRows && t.warpsPerBlock <= 8 && t.m > 0 && t.m <= 4096 &&
           int64_t(t.nnzA) + t.nnzB <= 16384;
}

static bool IsSkewValidationTiling(const Csrgeam2ValidationTilingData &t)
{
    const int64_t lo = t.nnzA < t.nnzB ? t.nnzA : t.nnzB;
    const int64_t hi = t.nnzA > t.nnzB ? t.nnzA : t.nnzB;
    return t.m >= 4096 && lo > 0 && 2 * (hi - lo) >= t.m &&
           (lo + hi >= 2LL * t.m || (lo + hi >= int64_t(t.m) && 4 * lo >= hi));
}

extern "C" void csrgeam2_validate_kernel_do(GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB,
    GM_ADDR rowC, GM_ADDR partials, const Csrgeam2ValidationTilingData &tiling, void *stream)
{
    const uint32_t width = rowC ? Csrgeam2ProbePairWidth(tiling.m, tiling.nnzA, tiling.nnzB,
        reinterpret_cast<uintptr_t>(colA) | reinterpret_cast<uintptr_t>(colB)) : 0;
    if (width) {
        csrgeam2_check_disjoint_pairs_kernel<<<tiling.numBlocks, nullptr, stream>>>(
            rowA, colA, rowB, colB, rowC, partials, tiling, width);
        return;
    }
    if (tiling.m > 0 && (tiling.nnzA == 0 || tiling.nnzB == 0)) {
        csrgeam2_validate_single_kernel<<<tiling.numBlocks, nullptr, stream>>>(
            rowA, colA, rowB, colB, rowC, partials, tiling);
        return;
    }
    if (IsSub8ValidationTiling(rowC, tiling)) {
        csrgeam2_validate_sub8_kernel<<<tiling.numBlocks, nullptr, stream>>>(
            rowA, colA, rowB, colB, rowC, partials, tiling);
        return;
    }
    if (IsSmallMediumValidationTiling(rowC, tiling)) {
        if (IsSkewValidationTiling(tiling)) {
            csrgeam2_validate_lean_kernel<<<tiling.numBlocks, nullptr, stream>>>(
                rowA, colA, rowB, colB, rowC, partials, tiling);
        } else {
            csrgeam2_validate_tiny_kernel<<<tiling.numBlocks, nullptr, stream>>>(
                rowA, colA, rowB, colB, rowC, partials, tiling);
        }
        return;
    }
    csrgeam2_validate_kernel<<<tiling.numBlocks, nullptr, stream>>>(
        rowA, colA, rowB, colB, rowC, partials, tiling);
}
