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
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "nnz_kernel.h"

namespace {
constexpr int32_t kWarpSize = 32;
constexpr int32_t kDirRow = 0;
constexpr uint64_t kComplex64AbsMask = 0x7FFFFFFF7FFFFFFFULL;

__simt_callee__ __aicore__ inline int32_t LdL2(__gm__ const int32_t *p)
{
    return asc_ldcg(const_cast<__gm__ int32_t *>(p));
}

__simt_callee__ __aicore__ inline void StL2(__gm__ int32_t *p, int32_t v)
{
    asc_stcg(p, v);
}

struct CnnzGridInfo {
    int32_t coreId;
    int32_t numBlocks;
    int32_t tid;
    int32_t bdim;
};

__simt_callee__ __aicore__ __attribute__((always_inline)) inline CnnzGridInfo UnpackCoreAndThread(uint32_t coreAndGrid)
{
    return CnnzGridInfo{
        static_cast<int32_t>(coreAndGrid & 0xFFFFu),
        static_cast<int32_t>(coreAndGrid >> 16),
        static_cast<int32_t>(threadIdx.x),
        static_cast<int32_t>(blockDim.x)
    };
}
}  // namespace

// aclsparseSnnz kernel (FP32)
__simt_vf__ __aicore__ __launch_bounds__(kNnzThreadsPerBlock) inline void
NnzSimtVfCompute(
    __gm__ float *A,
    __gm__ int32_t *nnzPerRowColumn,
    __gm__ int32_t *nnzTotal,
    int32_t lda, int32_t dirA, int32_t totalUnits, int32_t unitSize,
    int32_t numBlocks)
{
    int32_t globalTid = threadIdx.x + blockIdx.x * blockDim.x;
    int32_t gridStride = blockDim.x * numBlocks;
    int32_t localCount = 0;
    int32_t laneId = threadIdx.x % kWarpSize;
    int64_t lda64 = static_cast<int64_t>(lda);

    if (dirA == kDirRow) {
        for (int32_t unitIdx = globalTid; unitIdx < totalUnits; unitIdx += gridStride) {
            int32_t count = 0;
            int64_t base = static_cast<int64_t>(unitIdx);
            for (int32_t j = 0; j < unitSize; j++) {
                if (A[j * lda64 + base] != 0.0f) { count++; }
            }
            nnzPerRowColumn[unitIdx] = count;
            localCount += count;
        }
    } else {
        int32_t warpIdx = globalTid / kWarpSize;
        int32_t numWarpsPerGrid = gridStride / kWarpSize;
        for (int32_t colIdx = warpIdx; colIdx < totalUnits; colIdx += numWarpsPerGrid) {
            int32_t count = 0;
            int64_t base = static_cast<int64_t>(colIdx) * lda64;
            for (int32_t i = laneId; i < unitSize; i += kWarpSize) {
                if (A[base + i] != 0.0f) { count++; }
            }
            int32_t colNnz = asc_reduce_add(count);
            if (laneId == 0) { nnzPerRowColumn[colIdx] = colNnz; }
            localCount += count;
        }
    }

    int32_t warpSum = asc_reduce_add(localCount);
    if (laneId == 0 && warpSum != 0) {
        asc_atomic_add(nnzTotal, warpSum);
    }
}

class NnzSimtLauncher {
public:
    __aicore__ inline void Init(
        GM_ADDR gmA, GM_ADDR gmNnzPerRow, GM_ADDR gmNnzTotal,
        int32_t lda, int32_t dirA, int32_t totalUnits, int32_t unitSize,
        int32_t numBlocks)
    {
        A_ = (__gm__ float *)gmA;
        nnzPerRowColumn_ = (__gm__ int32_t *)gmNnzPerRow;
        nnzTotal_ = (__gm__ int32_t *)gmNnzTotal;
        lda_ = lda;
        dirA_ = dirA;
        totalUnits_ = totalUnits;
        unitSize_ = unitSize;
        numBlocks_ = numBlocks;
    }

    __aicore__ inline void Process()
    {
        uint32_t simtThreadNum = kNnzThreadsPerBlock;
        if (static_cast<uint32_t>(totalUnits_) < simtThreadNum) {
            simtThreadNum = static_cast<uint32_t>(totalUnits_);
        }
        if (simtThreadNum == 0) {
            simtThreadNum = 1;
        }
        uint32_t warpMask = static_cast<uint32_t>(kWarpSize) - 1u;
        simtThreadNum = (simtThreadNum + warpMask) & ~warpMask;

        asc_vf_call<NnzSimtVfCompute>(dim3{simtThreadNum},
            A_, nnzPerRowColumn_, nnzTotal_,
            lda_, dirA_, totalUnits_, unitSize_, numBlocks_);
    }

private:
    __gm__ float *A_{nullptr};
    __gm__ int32_t *nnzPerRowColumn_{nullptr};
    __gm__ int32_t *nnzTotal_{nullptr};
    int32_t lda_{0};
    int32_t dirA_{0};
    int32_t totalUnits_{0};
    int32_t unitSize_{0};
    int32_t numBlocks_{0};
};

extern "C" __global__ __aicore__ void nnz_kernel(
    GM_ADDR gmA, GM_ADDR gmNnzPerRow, GM_ADDR gmNnzTotal,
    int32_t lda, int32_t dirA, int32_t totalUnits, int32_t unitSize,
    int32_t numBlocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    NnzSimtLauncher launcher;
    launcher.Init(gmA, gmNnzPerRow, gmNnzTotal, lda, dirA, totalUnits, unitSize, numBlocks);
    launcher.Process();
}

extern "C" void nnz_kernel_do(
    GM_ADDR A, GM_ADDR nnzPerRowColumn, GM_ADDR nnzTotal,
    NnzTilingData tiling, uint32_t numBlocks, void *stream)
{
    nnz_kernel<<<numBlocks, 0, stream>>>(
        A, nnzPerRowColumn, nnzTotal,
        tiling.lda, tiling.dirA, tiling.totalUnits, tiling.unitSize,
        static_cast<int32_t>(numBlocks));
}

// aclsparseCnnz kernel (complex64, fused SIMT path)
__simt_callee__ __aicore__ __attribute__((always_inline)) inline int32_t IsC64NonZero(uint64_t bits)
{
    return ((bits & kComplex64AbsMask) != 0ULL) ? 1 : 0;
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline int32_t CountStridedSlice4x(
    __gm__ const uint64_t *basePtr, int32_t start, int32_t end, int32_t step)
{
    int32_t count = 0;
    int32_t i = start;
    int32_t step4 = step * 4;
    int32_t limit = end - step * 3;
    for (; i < limit; i += step4) {
        uint64_t v0 = basePtr[i];
        uint64_t v1 = basePtr[i + step];
        uint64_t v2 = basePtr[i + 2 * step];
        uint64_t v3 = basePtr[i + 3 * step];
        count += IsC64NonZero(v0) + IsC64NonZero(v1) + IsC64NonZero(v2) + IsC64NonZero(v3);
    }
    for (; i < end; i += step) {
        count += IsC64NonZero(basePtr[i]);
    }
    return count;
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline void BlockReduceToTotal(
    int32_t localCount, __gm__ int32_t *blockSums, __gm__ int32_t *nnzTotal,
    int32_t coreId, int32_t numBlocks)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t laneId = tid & 31;
    int32_t warpId = tid >> 5;
    int32_t numWarps = static_cast<int32_t>(blockDim.x) >> 5;

    int32_t warpSum = asc_reduce_add(localCount);
    if (blockSums == nullptr) {
        if (laneId == 0 && warpSum != 0) {
            asc_atomic_add(nnzTotal, warpSum);
        }
        asc_threadfence();
        return;
    }
    __gm__ int32_t *coreWarpSums = blockSums + 64 + coreId * static_cast<int32_t>(kCnnzMaxWarpsPerBlock);
    if (laneId == 0) {
        StL2(&coreWarpSums[warpId], warpSum);
    }
    asc_threadfence_block();
    asc_syncthreads();

    if (tid == 0) {
        int32_t blockTotal = 0;
        for (int32_t w = 0; w < numWarps; ++w) {
            blockTotal += LdL2(&coreWarpSums[w]);
        }
        if (numBlocks == 1) {
            nnzTotal[0] = blockTotal;
        } else {
            StL2(&blockSums[coreId], blockTotal);
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(kCnnzThreadsPerBlock) inline void
CnnzRowDirectVf(
    __gm__ const uint64_t *A, __gm__ int32_t *nnzPerRow, __gm__ int32_t *blockSums,
    __gm__ int32_t *nnzTotal, int32_t m, int32_t n, int32_t lda, uint32_t coreAndGrid)
{
    CnnzGridInfo g = UnpackCoreAndThread(coreAndGrid);
    int32_t globalTid = g.coreId * g.bdim + g.tid;
    int32_t gridStride = g.numBlocks * g.bdim;
    int64_t lda64 = static_cast<int64_t>(lda);
    int32_t localCount = 0;

    for (int32_t r = globalTid; r < m; r += gridStride) {
        int32_t count = 0;
        int64_t idx = static_cast<int64_t>(r);
        int32_t j = 0;
        int32_t n4 = n & ~3;
        for (; j < n4; j += 4) {
            uint64_t v0 = A[idx];
            uint64_t v1 = A[idx + lda64];
            uint64_t v2 = A[idx + 2 * lda64];
            uint64_t v3 = A[idx + 3 * lda64];
            count += IsC64NonZero(v0) + IsC64NonZero(v1) + IsC64NonZero(v2) + IsC64NonZero(v3);
            idx += 4 * lda64;
        }
        for (; j < n; ++j) {
            count += IsC64NonZero(A[idx]);
            idx += lda64;
        }
        nnzPerRow[r] = count;
        localCount += count;
    }

    BlockReduceToTotal(localCount, blockSums, nnzTotal, g.coreId, g.numBlocks);
}

__simt_vf__ __aicore__ __launch_bounds__(kCnnzThreadsPerBlock) inline void
CnnzRowSplitPhase1Vf(
    __gm__ const uint64_t *A, __gm__ int32_t *partialRow,
    int32_t m, int32_t n, int32_t lda, uint32_t coreAndGrid)
{
    CnnzGridInfo g = UnpackCoreAndThread(coreAndGrid);
    int32_t colsPerCore = (n + g.numBlocks - 1) / g.numBlocks;
    int32_t jStart = g.coreId * colsPerCore;
    int32_t jEnd = (jStart + colsPerCore > n) ? n : (jStart + colsPerCore);
    int64_t lda64 = static_cast<int64_t>(lda);
    __gm__ int32_t *outRow = partialRow + static_cast<int64_t>(g.coreId) * m;

    for (int32_t r = g.tid; r < m; r += g.bdim) {
        int32_t count = 0;
        int64_t idx = static_cast<int64_t>(jStart) * lda64 + r;
        int32_t j = jStart;
        int32_t jEnd4 = jStart + ((jEnd - jStart) & ~3);
        for (; j < jEnd4; j += 4) {
            uint64_t v0 = A[idx];
            uint64_t v1 = A[idx + lda64];
            uint64_t v2 = A[idx + 2 * lda64];
            uint64_t v3 = A[idx + 3 * lda64];
            count += IsC64NonZero(v0) + IsC64NonZero(v1) + IsC64NonZero(v2) + IsC64NonZero(v3);
            idx += 4 * lda64;
        }
        for (; j < jEnd; ++j) {
            count += IsC64NonZero(A[idx]);
            idx += lda64;
        }
        StL2(&outRow[r], count);
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(kCnnzThreadsPerBlock) inline void
CnnzRowSplitPhase2Vf(
    __gm__ const int32_t *partialRow, __gm__ int32_t *nnzPerRow,
    __gm__ int32_t *blockSums, __gm__ int32_t *nnzTotal,
    int32_t m, uint32_t coreAndGrid)
{
    CnnzGridInfo g = UnpackCoreAndThread(coreAndGrid);
    int32_t globalTid = g.coreId * g.bdim + g.tid;
    int32_t gridStride = g.numBlocks * g.bdim;
    int32_t localCount = 0;

    for (int32_t r = globalTid; r < m; r += gridStride) {
        int32_t sum = 0;
        for (int32_t b = 0; b < g.numBlocks; ++b) {
            sum += LdL2(&partialRow[static_cast<int64_t>(b) * m + r]);
        }
        nnzPerRow[r] = sum;
        localCount += sum;
    }

    BlockReduceToTotal(localCount, blockSums, nnzTotal, g.coreId, g.numBlocks);
}

__simt_vf__ __aicore__ __launch_bounds__(kCnnzThreadsPerBlock) inline void
CnnzColWarpVf(
    __gm__ const uint64_t *A, __gm__ int32_t *nnzPerCol, __gm__ int32_t *blockSums,
    __gm__ int32_t *nnzTotal, int32_t m, int32_t n, int32_t lda, uint32_t coreAndGrid)
{
    CnnzGridInfo g = UnpackCoreAndThread(coreAndGrid);
    int32_t laneId = g.tid & 31;
    int32_t warpIdx = (g.coreId * g.bdim + g.tid) >> 5;
    int32_t numWarpsGrid = (g.numBlocks * g.bdim) >> 5;
    int64_t lda64 = static_cast<int64_t>(lda);
    int32_t localCount = 0;

    for (int32_t col = warpIdx; col < n; col += numWarpsGrid) {
        __gm__ const uint64_t *colPtr = A + static_cast<int64_t>(col) * lda64;
        int32_t count = CountStridedSlice4x(colPtr, laneId, m, 32);
        int32_t colNnz = asc_reduce_add(count);
        if (laneId == 0) {
            nnzPerCol[col] = colNnz;
        }
        localCount += count;
    }

    BlockReduceToTotal(localCount, blockSums, nnzTotal, g.coreId, g.numBlocks);
}

__simt_vf__ __aicore__ __launch_bounds__(kCnnzThreadsPerBlock) inline void
CnnzColBlockVf(
    __gm__ const uint64_t *A, __gm__ int32_t *nnzPerCol, __gm__ int32_t *blockSums,
    __gm__ int32_t *nnzTotal, int32_t m, int32_t n, int32_t lda, uint32_t coreAndGrid)
{
    CnnzGridInfo g = UnpackCoreAndThread(coreAndGrid);
    int32_t laneId = g.tid & 31;
    int32_t warpId = g.tid >> 5;
    int32_t numWarps = g.bdim >> 5;
    int64_t lda64 = static_cast<int64_t>(lda);
    int32_t blockTotal = 0;
    __gm__ int32_t *coreWarpSums = blockSums + 64 + g.coreId * static_cast<int32_t>(kCnnzMaxWarpsPerBlock);

    for (int32_t col = g.coreId; col < n; col += g.numBlocks) {
        __gm__ const uint64_t *colPtr = A + static_cast<int64_t>(col) * lda64;
        int32_t count = CountStridedSlice4x(colPtr, g.tid, m, g.bdim);
        int32_t warpSum = asc_reduce_add(count);
        if (laneId == 0) {
            StL2(&coreWarpSums[warpId], warpSum);
        }
        asc_threadfence_block();
        asc_syncthreads();
        if (g.tid == 0) {
            int32_t colNnz = 0;
            for (int32_t w = 0; w < numWarps; ++w) {
                colNnz += LdL2(&coreWarpSums[w]);
            }
            nnzPerCol[col] = colNnz;
            blockTotal += colNnz;
        }
        asc_syncthreads();
    }

    if (g.tid == 0) {
        if (g.numBlocks == 1) {
            nnzTotal[0] = blockTotal;
        } else {
            StL2(&blockSums[g.coreId], blockTotal);
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(32) inline void
CnnzFinalSumVf(
    __gm__ const int32_t *blockSums, __gm__ int32_t *nnzTotal, int32_t numBlocks)
{
    if (threadIdx.x == 0) {
        int32_t total = 0;
        for (int32_t b = 0; b < numBlocks; ++b) {
            total += LdL2(&blockSums[b]);
        }
        nnzTotal[0] = total;
    }
}

extern "C" __global__ __aicore__ void cnnz_kernel(
    GM_ADDR gmA, GM_ADDR gmNnzPerRowCol, GM_ADDR gmNnzTotal, GM_ADDR gmWorkspace,
    CnnzTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t numBlocks = tiling.numBlocks;
    uint32_t coreAndGrid = (static_cast<uint32_t>(numBlocks) << 16) | (static_cast<uint32_t>(coreId) & 0xFFFFu);
    auto *A = reinterpret_cast<__gm__ const uint64_t *>(gmA);
    auto *nnzPer = reinterpret_cast<__gm__ int32_t *>(gmNnzPerRowCol);
    auto *nnzTotal = reinterpret_cast<__gm__ int32_t *>(gmNnzTotal);
    auto *blockSums = (tiling.useAtomicFallback == 0) ? reinterpret_cast<__gm__ int32_t *>(gmWorkspace) : nullptr;
    auto *partialRow = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + 2560);

    if (tiling.mode == kCnnzModeRowDirect) {
        asc_vf_call<CnnzRowDirectVf>(dim3{kCnnzThreadsPerBlock},
            A, nnzPer, blockSums, nnzTotal, tiling.m, tiling.n, tiling.lda, coreAndGrid);
    } else if (tiling.mode == kCnnzModeRowSplit) {
        asc_vf_call<CnnzRowSplitPhase1Vf>(dim3{kCnnzThreadsPerBlock},
            A, partialRow, tiling.m, tiling.n, tiling.lda, coreAndGrid);
        if (numBlocks > 1) {
            AscendC::SyncAll<true>();
        }
        asc_vf_call<CnnzRowSplitPhase2Vf>(dim3{kCnnzThreadsPerBlock},
            partialRow, nnzPer, blockSums, nnzTotal, tiling.m, coreAndGrid);
    } else if (tiling.mode == kCnnzModeColWarp) {
        asc_vf_call<CnnzColWarpVf>(dim3{kCnnzThreadsPerBlock},
            A, nnzPer, blockSums, nnzTotal, tiling.m, tiling.n, tiling.lda, coreAndGrid);
    } else {
        asc_vf_call<CnnzColBlockVf>(dim3{kCnnzThreadsPerBlock},
            A, nnzPer, blockSums, nnzTotal, tiling.m, tiling.n, tiling.lda, coreAndGrid);
    }

    if (tiling.useAtomicFallback == 0 && numBlocks > 1) {
        AscendC::SyncAll<true>();
        if (coreId == 0) {
            asc_vf_call<CnnzFinalSumVf>(dim3{32}, blockSums, nnzTotal, numBlocks);
        }
    }
}

extern "C" void cnnz_kernel_do(
    GM_ADDR A, GM_ADDR nnzPerRowColumn, GM_ADDR nnzTotal, GM_ADDR workspace,
    CnnzTilingData tiling, uint32_t numBlocks, void *stream)
{
    cnnz_kernel<<<numBlocks, nullptr, stream>>>(A, nnzPerRowColumn, nnzTotal, workspace, tiling);
}
