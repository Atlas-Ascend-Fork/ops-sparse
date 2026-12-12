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
 * \file csrgeam2_kernel.cpp
 * \brief csrgeam2 核心共享与 FP32 kernel 实现（Nnz / FP32 Compute / PrefixSum / Fill，仅 arch35 可用）。
 */

#include "ccsrgeam2_kernel_common.h"

// ===========================================================================
// Kernel 1: Nnz 计数
// ===========================================================================

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2WideThreadsPerBlock) inline void
Csrgeam2NnzSimtCompute(
    __gm__ const int32_t *rowPtrA, __gm__ const int32_t *colIndA,
    __gm__ const int32_t *rowPtrB, __gm__ const int32_t *colIndB, __gm__ int32_t *localPrefix,
    int32_t baseA, int32_t baseB, uint32_t rows, uint32_t span, uint32_t block, uint32_t threads, uint32_t cooperative)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t segment = block * (threads / kCsrgeam2WarpSize) + threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t begin = segment * span;
    const uint32_t end = begin + span < rows ? begin + span : rows;
    int32_t carry = 0;
    if (cooperative != 0) {
        for (uint32_t r = begin; r < end; ++r) {
            const auto row = Csrgeam2LoadRow(rowPtrA, rowPtrB, 0, static_cast<int32_t>(r), baseA, baseB);
            int32_t count = Csrgeam2CountPairedRow(row, colIndA, colIndB, baseA, baseB, lane);
            if (count < 0) {
                const auto slice = Csrgeam2Partition(row, colIndA, colIndB, baseA, baseB, lane, false);
                const int32_t partial = Csrgeam2CountRow(slice, colIndA, colIndB, baseA, baseB);
                const int32_t prefix = Csrgeam2WarpScan(partial, lane);
                count = asc_shfl(prefix, kCsrgeam2WarpSize - 1);
            }
            carry += count;
            if (lane == 0) {
                localPrefix[r] = carry;
            }
        }
        return;
    }
    for (uint32_t tile = begin; tile < end; tile += kCsrgeam2WarpSize) {
        const uint32_t row = tile + lane;
        int32_t count = 0;
        if (row < end) {
            auto it = Csrgeam2LoadRow(rowPtrA, rowPtrB, 0, static_cast<int32_t>(row), baseA, baseB);
            count = Csrgeam2CountRow(it, colIndA, colIndB, baseA, baseB);
        }
        const int32_t prefix = Csrgeam2WarpScan(count, lane);
        if (row < end) {
            localPrefix[row] = carry + prefix;
        }
        carry += asc_shfl(prefix, kCsrgeam2WarpSize - 1);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2WideThreadsPerBlock) inline void Csrgeam2CheckedWarpCount(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ int32_t *prefix, int32_t m, int32_t n, int32_t nnzA, int32_t nnzB,
    int32_t baseA, int32_t baseB, uint32_t span, uint32_t block)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warpsPerBlock = kCsrgeam2WideThreadsPerBlock / kCsrgeam2WarpSize;
    const uint32_t segment = block * warpsPerBlock + threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t begin = segment * span;
    const uint32_t end = begin + span < uint32_t(m) ? begin + span : uint32_t(m);
    if (begin >= end) {
        return;
    }
    bool invalid = rowA[0] != baseA || rowB[0] != baseB || int64_t(rowA[m]) - baseA != nnzA ||
                   int64_t(rowB[m]) - baseB != nnzB;
    uint32_t carry = 0;
    for (uint32_t r = begin; r < end && !invalid; ++r) {
        const int32_t count = Csrgeam2CheckedRowCount(rowA, colA, rowB, colB, r, n, nnzA, nnzB, baseA, baseB, lane);
        if (count < 0) {
            invalid = true;
            break;
        }
        carry += count;
        if (lane == 0) {
            prefix[r] = int32_t(carry);
        }
    }
    if (invalid) {
        for (uint32_t r = begin + lane; r < end; r += kCsrgeam2WarpSize) {
            prefix[r] = -1;
        }
    }
}

__simt_callee__ inline void Csrgeam2ResolveHeavyThreadCounts(
    uint32_t pending, uint32_t r, uint32_t lane,
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t &count, bool &rowBad)
{
    while (pending) {
        const uint32_t owner = __builtin_ctz(pending);
        pending &= pending - 1;
        const uint32_t hr = asc_shfl(r, owner);
        const int32_t hc = Csrgeam2CheckedRowCount(rowA, colA, rowB, colB, hr, n, nnzA, nnzB, baseA, baseB, lane);
        if (lane == owner) {
            if (hc < 0) {
                rowBad = true;
            } else {
                count = hc;
            }
        }
    }
}

__simt_callee__ __attribute__((always_inline)) inline uint32_t Csrgeam2CountCheckedLightRow(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    uint32_t r, int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB,
    bool &rowBad, bool &heavy)
{
    Csrgeam2CheckedRange a{};
    Csrgeam2CheckedRange b{};
    if (!Csrgeam2ReadRange(rowA, r, baseA, nnzA, a) || !Csrgeam2ReadRange(rowB, r, baseB, nnzB, b)) {
        rowBad = true;
        return 0u;
    }
    const uint32_t la = a.end - a.begin;
    const uint32_t lb = b.end - b.begin;
    if (la == 0 && lb == 0) {
        return 0u;
    }
    if (la == 1 && lb == 0) {
        const int64_t ca = int64_t(colA[a.begin]) - baseA;
        rowBad = ca < 0 || ca >= n;
        return 1u;
    }
    if (la == 0 && lb == 1) {
        const int64_t cb = int64_t(colB[b.begin]) - baseB;
        rowBad = cb < 0 || cb >= n;
        return 1u;
    }
    if (la + lb >= 32) {
        heavy = true;
        return 0u;
    }
    const uint32_t u = Csrgeam2CheckedUnion({colA, a, baseA, -1}, {colB, b, baseB, -1}, n);
    if (u == kCsrgeam2InvalidCsr) {
        rowBad = true;
        return 0u;
    }
    return u;
}

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2MaxThreadsPerBlock) inline void Csrgeam2CheckedThreadCount(
    __gm__ const int32_t *__restrict__ rowA, __gm__ const int32_t *__restrict__ colA,
    __gm__ const int32_t *__restrict__ rowB, __gm__ const int32_t *__restrict__ colB,
    __gm__ int32_t *__restrict__ prefix, int32_t m, int32_t n, int32_t nnzA, int32_t nnzB,
    int32_t baseA, int32_t baseB, uint32_t span, uint32_t block)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t warpsPerBlock = kCsrgeam2MaxThreadsPerBlock / kCsrgeam2WarpSize;
    const uint32_t segment = block * warpsPerBlock + threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t begin = segment * span;
    const uint32_t end = begin + span < uint32_t(m) ? begin + span : uint32_t(m);
    if (begin >= end) {
        return;
    }
    bool invalid = rowA[0] != baseA || rowB[0] != baseB || int64_t(rowA[m]) - baseA != nnzA ||
                   int64_t(rowB[m]) - baseB != nnzB;
    int32_t carry = 0;
    for (uint32_t baseR = begin; baseR < end && !invalid; baseR += kCsrgeam2WarpSize) {
        const uint32_t r = baseR + lane;
        const bool active = r < end;
        int32_t count = 0;
        bool rowBad = false;
        bool heavy = false;
        if (active) {
            count = int32_t(Csrgeam2CountCheckedLightRow(rowA, colA, rowB, colB, r, n, nnzA, nnzB,
                                                         baseA, baseB, rowBad, heavy));
        }
        const uint32_t pending = asc_ballot(heavy);
        if (pending) {
            Csrgeam2ResolveHeavyThreadCounts(pending, r, lane, rowA, colA, rowB, colB, n, nnzA, nnzB,
                                             baseA, baseB, count, rowBad);
        }
        if (asc_ballot(rowBad)) {
            invalid = true;
            break;
        }
        const int32_t p = Csrgeam2WarpScan(count, lane);
        if (active) {
            prefix[r] = carry + p;
        }
        carry += asc_shfl(p, kCsrgeam2WarpSize - 1);
    }
    if (invalid) {
        for (uint32_t r = begin + lane; r < end; r += kCsrgeam2WarpSize) {
            prefix[r] = -1;
        }
    }
}

extern "C" __global__ __aicore__ void csrgeam2_nnz_kernel(
    GM_ADDR rowA, GM_ADDR colA, GM_ADDR rowB, GM_ADDR colB, GM_ADDR workspace,
    const Csrgeam2NnzTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (tiling.checkRows) {
        if (tiling.cooperative) {
            asc_vf_call<Csrgeam2CheckedWarpCount>(dim3{kCsrgeam2WideThreadsPerBlock},
                (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB,
                (__gm__ const int32_t *)colB, (__gm__ int32_t *)workspace, tiling.m, tiling.n, tiling.nnzA,
                tiling.nnzB, tiling.baseA, tiling.baseB, tiling.rowsPerWarp, blockIdx);
        } else {
            asc_vf_call<Csrgeam2CheckedThreadCount>(dim3{kCsrgeam2MaxThreadsPerBlock},
                (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB,
                (__gm__ const int32_t *)colB, (__gm__ int32_t *)workspace, tiling.m, tiling.n, tiling.nnzA,
                tiling.nnzB, tiling.baseA, tiling.baseB, tiling.rowsPerWarp, blockIdx);
        }
        return;
    }
    const uint32_t threads = tiling.cooperative ? kCsrgeam2WideThreadsPerBlock : kCsrgeam2MaxThreadsPerBlock;
    asc_vf_call<Csrgeam2NnzSimtCompute>(dim3{threads},
        (__gm__ const int32_t *)rowA, (__gm__ const int32_t *)colA, (__gm__ const int32_t *)rowB,
        (__gm__ const int32_t *)colB, (__gm__ int32_t *)workspace, tiling.baseA, tiling.baseB,
        static_cast<uint32_t>(tiling.m), tiling.rowsPerWarp, blockIdx, threads, tiling.cooperative);
}

extern "C" void csrgeam2_nnz_kernel_do(
    GM_ADDR rowPtrA, GM_ADDR colIndA, GM_ADDR rowPtrB, GM_ADDR colIndB, GM_ADDR nnzPerRow,
    const Csrgeam2NnzTilingData &tiling, uint32_t numBlocks, void *stream)
{
    csrgeam2_nnz_kernel<<<numBlocks, nullptr, stream>>>(
        rowPtrA, colIndA, rowPtrB, colIndB, nnzPerRow, tiling);
}

// ===========================================================================
// Kernel 2: FP32 主计算（逐行合并）
// ===========================================================================

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2MaxThreadsPerBlock) inline void
Csrgeam2ComputeSimtCompute(
    __gm__ const int32_t *rowPtrA, __gm__ const int32_t *colIndA, __gm__ const float *valA,
    __gm__ const int32_t *rowPtrB, __gm__ const int32_t *colIndB, __gm__ const float *valB,
    __gm__ const int32_t *rowPtrC, __gm__ int32_t *colIndC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC, float alpha, float beta,
    int32_t rowStart, int32_t rowEnd, int32_t threadsPerCore)
{
    const int32_t rangeLen = rowEnd - rowStart;
    for (int32_t row = static_cast<int32_t>(threadIdx.x); row < rangeLen; row += threadsPerCore) {
        Csrgeam2RowIter it = Csrgeam2LoadRow(rowPtrA, rowPtrB, rowStart, row, baseA, baseB);
        int32_t pC = rowPtrC[it.row] - baseC;
        while (it.beginA < it.endA && it.beginB < it.endB) {
            int32_t colA0 = colIndA[it.beginA] - baseA;
            int32_t colB0 = colIndB[it.beginB] - baseB;
            if (colA0 < colB0) {
                colIndC[pC] = colA0 + baseC;
                valC[pC++] = alpha * valA[it.beginA++];
            } else if (colA0 > colB0) {
                colIndC[pC] = colB0 + baseC;
                valC[pC++] = beta * valB[it.beginB++];
            } else {
                colIndC[pC] = colA0 + baseC;
                valC[pC++] = alpha * valA[it.beginA++] + beta * valB[it.beginB++];
            }
        }
        while (it.beginA < it.endA) {
            colIndC[pC] = (colIndA[it.beginA] - baseA) + baseC;
            valC[pC++] = alpha * valA[it.beginA++];
        }
        while (it.beginB < it.endB) {
            colIndC[pC] = (colIndB[it.beginB] - baseB) + baseC;
            valC[pC++] = beta * valB[it.beginB++];
        }
    }
}

class Csrgeam2ComputeDispatcher : public Csrgeam2DispatcherBase {
public:
    __aicore__ inline void Init(
        GM_ADDR gmRowPtrA, GM_ADDR gmColIndA, GM_ADDR gmValA,
        GM_ADDR gmRowPtrB, GM_ADDR gmColIndB, GM_ADDR gmValB,
        GM_ADDR gmRowPtrC, GM_ADDR gmColIndC, GM_ADDR gmValC,
        const Csrgeam2TilingData *tiling)
    {
        rowPtrA_ = (__gm__ const int32_t *)gmRowPtrA;
        colIndA_ = (__gm__ const int32_t *)gmColIndA;
        valA_ = (__gm__ const float *)gmValA;
        rowPtrB_ = (__gm__ const int32_t *)gmRowPtrB;
        colIndB_ = (__gm__ const int32_t *)gmColIndB;
        valB_ = (__gm__ const float *)gmValB;
        rowPtrC_ = (__gm__ const int32_t *)gmRowPtrC;
        colIndC_ = (__gm__ int32_t *)gmColIndC;
        valC_ = (__gm__ float *)gmValC;
        m_ = tiling->m;
        baseA_ = tiling->baseA;
        baseB_ = tiling->baseB;
        baseC_ = tiling->baseC;
        if (tiling->alphaPtr != 0ULL) {
            alpha_ = *(__gm__ const float *)tiling->alphaPtr;
            beta_ = *(__gm__ const float *)tiling->betaPtr;
        } else {
            alpha_ = tiling->alpha;
            beta_ = tiling->beta;
        }
        rowsPerBlock_ = tiling->rowsPerBlock;
    }

    __aicore__ inline void Process()
    {
        int32_t rowStart{};
        int32_t rowEnd{};
        uint32_t simtThreadNum{};
        ComputeRowRangeAndThreads(rowStart, rowEnd, simtThreadNum);
        asc_vf_call<Csrgeam2ComputeSimtCompute>(dim3{simtThreadNum},
            rowPtrA_, colIndA_, valA_, rowPtrB_, colIndB_, valB_, rowPtrC_, colIndC_, valC_,
            baseA_, baseB_, baseC_, alpha_, beta_, rowStart, rowEnd, static_cast<int32_t>(simtThreadNum));
    }

private:
    __gm__ const int32_t *rowPtrA_{nullptr};
    __gm__ const int32_t *colIndA_{nullptr};
    __gm__ const float *valA_{nullptr};
    __gm__ const int32_t *rowPtrB_{nullptr};
    __gm__ const int32_t *colIndB_{nullptr};
    __gm__ const float *valB_{nullptr};
    __gm__ const int32_t *rowPtrC_{nullptr};
    __gm__ int32_t *colIndC_{nullptr};
    __gm__ float *valC_{nullptr};
    int32_t baseA_{0};
    int32_t baseB_{0};
    int32_t baseC_{0};
    float alpha_{0.0f};
    float beta_{0.0f};
};

extern "C" __global__ __aicore__ void csrgeam2_compute_kernel(
    GM_ADDR gmRowPtrA, GM_ADDR gmColIndA, GM_ADDR gmValA,
    GM_ADDR gmRowPtrB, GM_ADDR gmColIndB, GM_ADDR gmValB,
    GM_ADDR gmRowPtrC, GM_ADDR gmColIndC, GM_ADDR gmValC,
    const Csrgeam2TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Csrgeam2ComputeDispatcher dispatcher;
    dispatcher.Init(gmRowPtrA, gmColIndA, gmValA, gmRowPtrB, gmColIndB, gmValB,
                    gmRowPtrC, gmColIndC, gmValC, &tiling);
    dispatcher.Process();
}

extern "C" void csrgeam2_compute_kernel_do(
    GM_ADDR rowPtrA, GM_ADDR colIndA, GM_ADDR valA,
    GM_ADDR rowPtrB, GM_ADDR colIndB, GM_ADDR valB,
    GM_ADDR rowPtrC, GM_ADDR colIndC, GM_ADDR valC,
    const Csrgeam2TilingData &tiling, uint32_t numBlocks, void *stream)
{
    csrgeam2_compute_kernel<<<numBlocks, nullptr, stream>>>(
        rowPtrA, colIndA, valA, rowPtrB, colIndB, valB, rowPtrC, colIndC, valC, tiling);
}

// ===========================================================================
// Kernel 3: Prefix Sum
// ===========================================================================

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2WideThreadsPerBlock) inline void
Csrgeam2PrefixSumSimtCompute(
    __gm__ const int32_t *localPrefix, __gm__ int32_t *rowPtrC, __gm__ int32_t *nnzCDev,
    uint32_t rows, int32_t baseC, uint32_t span, uint32_t block, uint32_t threads)
{
    const uint32_t lane = threadIdx.x % kCsrgeam2WarpSize;
    const uint32_t segment = block * (threads / kCsrgeam2WarpSize) + threadIdx.x / kCsrgeam2WarpSize;
    const uint32_t begin = segment * span;
    if (begin >= rows) {
        return;
    }
    uint32_t sum = 0;
    bool invalid = false;
    for (uint32_t prior = lane; prior < segment; prior += kCsrgeam2WarpSize) {
        const int32_t subtotal = localPrefix[(prior + 1) * span - 1];
        invalid |= subtotal < 0;
        sum += static_cast<uint32_t>(subtotal) & INT32_MAX;
    }
    for (uint32_t shift = 1; shift < kCsrgeam2WarpSize; shift <<= 1) {
        const uint32_t left = asc_shfl_up(sum, shift);
        if (lane >= shift) {
            sum += left;
        }
    }
    const uint32_t offset = asc_shfl(sum, kCsrgeam2WarpSize - 1);
    invalid = asc_ballot(invalid) != 0;
    if (begin == 0 && lane == 0) {
        rowPtrC[0] = baseC;
    }
    const uint32_t end = begin + span < rows ? begin + span : rows;
    for (uint32_t row = begin + lane; row < end; row += kCsrgeam2WarpSize) {
        const int32_t local = localPrefix[row];
        const uint32_t count = static_cast<uint32_t>(local) + offset;
        rowPtrC[row + 1] = static_cast<int32_t>(count + uint32_t(baseC));
        if (row + 1 == rows) {
            nnzCDev[0] = invalid || local < 0 ? -1 : static_cast<int32_t>(count);
        }
    }
}

extern "C" __global__ __aicore__ void csrgeam2_prefixsum_kernel(
    GM_ADDR localPrefix, GM_ADDR rowPtrC, GM_ADDR nnzCDev, const Csrgeam2PrefixSumTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<Csrgeam2PrefixSumSimtCompute>(dim3{tiling.threadsPerBlock},
        (__gm__ const int32_t *)localPrefix, (__gm__ int32_t *)rowPtrC, (__gm__ int32_t *)nnzCDev,
        static_cast<uint32_t>(tiling.m), tiling.baseC, tiling.rowsPerWarp,
        static_cast<uint32_t>(AscendC::GetBlockIdx()), tiling.threadsPerBlock);
}

extern "C" void csrgeam2_prefixsum_kernel_do(
    GM_ADDR buffer, GM_ADDR rowPtrC, GM_ADDR nnzCDev, const Csrgeam2PrefixSumTilingData &tiling, void *stream)
{
    csrgeam2_prefixsum_kernel<<<tiling.numBlocks, nullptr, stream>>>(buffer, rowPtrC, nnzCDev, tiling);
}

// ===========================================================================
// Kernel 4: Fill（device 侧常量填充，单 block）
// ===========================================================================

__simt_vf__ __aicore__ __launch_bounds__(kCsrgeam2MaxThreadsPerBlock) inline void
Csrgeam2FillSimtCompute(
    __gm__ int32_t *dst, uint32_t count, int32_t value, uint32_t threadsPerCore)
{
    for (uint32_t i = threadIdx.x; i < count; i += threadsPerCore) {
        dst[i] = value;
    }
}

class Csrgeam2FillDispatcher {
public:
    __aicore__ inline void Init(GM_ADDR gmDst, const Csrgeam2FillTilingData *tiling)
    {
        dst_ = (__gm__ int32_t *)gmDst;
        count_ = tiling->count;
        value_ = tiling->value;
    }

    __aicore__ inline void Process()
    {
        uint32_t threadNum = kCsrgeam2MaxThreadsPerBlock;
        if (count_ < threadNum) {
            threadNum = count_;
        }
        if (threadNum == 0) {
            threadNum = 1;
        }
        threadNum = (threadNum + kCsrgeam2WarpSize - 1u) & ~(kCsrgeam2WarpSize - 1u);
        asc_vf_call<Csrgeam2FillSimtCompute>(dim3{threadNum}, dst_, count_, value_, threadNum);
    }

private:
    __gm__ int32_t *dst_{nullptr};
    uint32_t count_{0};
    int32_t value_{0};
};

extern "C" __global__ __aicore__ void csrgeam2_fill_kernel(
    GM_ADDR gmDst, const Csrgeam2FillTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Csrgeam2FillDispatcher dispatcher;
    dispatcher.Init(gmDst, &tiling);
    dispatcher.Process();
}

extern "C" void csrgeam2_fill_kernel_do(
    GM_ADDR dst, const Csrgeam2FillTilingData &tiling, void *stream)
{
    csrgeam2_fill_kernel<<<1, nullptr, stream>>>(dst, tiling);
}
