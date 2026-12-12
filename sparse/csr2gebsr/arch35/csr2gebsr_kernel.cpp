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

#include <cstdint>
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "csr2gebsr_kernel.h"

namespace {

__simt_callee__ __aicore__ inline int32_t LdL2(__gm__ const int32_t *p)
{
    return asc_ldcg(const_cast<__gm__ int32_t *>(p));
}

__simt_callee__ __aicore__ inline void StL2(__gm__ int32_t *p, int32_t v)
{
    asc_stcg(p, v);
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline void StValL2(__gm__ VAL_T *p, VAL_T v)
{
    *p = v;
}

template <>
__simt_callee__ __aicore__ inline void StValL2<uint64_t>(__gm__ uint64_t *p, uint64_t v)
{
    asc_stcg(reinterpret_cast<__gm__ unsigned long long int *>(p),
             static_cast<unsigned long long int>(v));
}

template <>
__simt_callee__ __aicore__ inline void StValL2<uint32_t>(__gm__ uint32_t *p, uint32_t v)
{
    asc_stcg(reinterpret_cast<__gm__ unsigned int *>(p), static_cast<unsigned int>(v));
}

template <>
__simt_callee__ __aicore__ inline void StValL2<uint16_t>(__gm__ uint16_t *p, uint16_t v)
{
    asc_stcg(reinterpret_cast<__gm__ unsigned short *>(p), static_cast<unsigned short>(v));
}

__simt_callee__ __aicore__ inline int32_t DivColBlock(int32_t col, int32_t colBlockDim, int32_t colShift)
{
    if (colShift >= 0) {
        return col >> colShift;
    }
    return (colBlockDim > 0) ? (col / colBlockDim) : 0;
}

__simt_callee__ __aicore__ inline void GetGridThreadCoords(
    int32_t coreId, int32_t numBlocks, int32_t &globalTid, int32_t &gridStride)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    globalTid = coreId * bdim + tid;
    gridStride = numBlocks * bdim;
}

// Warp-inclusive scan using asc_shfl_up (width = 32)
__simt_callee__ __aicore__ inline int32_t WarpInclusiveScan(int32_t val, int32_t laneId)
{
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        int32_t n = asc_shfl_up(val, off, 32);
        if (laneId >= static_cast<int32_t>(off)) {
            val += n;
        }
    }
    return val;
}

// Exclusive scan of 256 values (one per thread) using UB scratch (8 ints)
__simt_callee__ __aicore__ inline int32_t BlockExclusiveScan256(
    int32_t val, __ubuf__ int32_t *ubWarpTotals)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t laneId = tid & 31;
    int32_t warpId = tid >> 5;
    int32_t numWarps = static_cast<int32_t>(blockDim.x) >> 5;

    int32_t incl = WarpInclusiveScan(val, laneId);
    if (laneId == 31) {
        ubWarpTotals[warpId] = incl;
    }
    asc_syncthreads();

    if (tid == 0) {
        int32_t run = 0;
        for (int32_t w = 0; w < numWarps; ++w) {
            int32_t t = ubWarpTotals[w];
            ubWarpTotals[w] = run;
            run += t;
        }
    }
    asc_syncthreads();

    return (incl - val) + ubWarpTotals[warpId];
}

__simt_callee__ __aicore__ inline void InitMergeLane(
    __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    int32_t m, int32_t n, int32_t br, int32_t rowBlockDim, int32_t colBlockDim,
    int32_t colShift, int32_t baseA, int32_t laneId,
    int32_t &p, int32_t &e, int32_t &curBlk)
{
    int32_t rStart = br * rowBlockDim;
    int32_t rCnt = m - rStart;
    if (rCnt > rowBlockDim) {
        rCnt = rowBlockDim;
    }
    p = 0;
    e = 0;
    curBlk = 0x7FFFFFFF;
    if (laneId >= rCnt) {
        return;
    }
    p = csrRowPtrA[rStart + laneId] - baseA;
    e = csrRowPtrA[rStart + laneId + 1] - baseA;
    while (p < e) {
        int32_t col = csrColIndA[p] - baseA;
        if (col >= 0 && col < n) {
            curBlk = DivColBlock(col, colBlockDim, colShift);
            break;
        }
        ++p;
    }
}

__simt_callee__ __aicore__ inline int32_t AdvanceMergeLaneAfterBlock(
    __gm__ const int32_t *csrColIndA, int32_t n, int32_t colBlockDim,
    int32_t colShift, int32_t baseA, int32_t minBlk, int32_t &p, int32_t e)
{
    ++p;
    while (p < e) {
        int32_t col = csrColIndA[p] - baseA;
        if (col >= 0 && col < n) {
            int32_t b = DivColBlock(col, colBlockDim, colShift);
            if (b != minBlk) {
                return b;
            }
        }
        ++p;
    }
    return 0x7FFFFFFF;
}

__simt_callee__ __aicore__ inline int32_t CountSingleRowBlock(
    __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    int32_t br, int32_t n, int32_t colBlockDim, int32_t colShift, int32_t baseA)
{
    int32_t p0 = csrRowPtrA[br] - baseA;
    int32_t p1 = csrRowPtrA[br + 1] - baseA;
    int32_t count = 0;
    int32_t prevBlk = -1;
    for (int32_t p = p0; p < p1; ++p) {
        int32_t col = csrColIndA[p] - baseA;
        if (col < 0 || col >= n) {
            continue;
        }
        int32_t b = DivColBlock(col, colBlockDim, colShift);
        if (b != prevBlk) {
            count++;
            prevBlk = b;
        }
    }
    return count;
}

__simt_callee__ __aicore__ inline int32_t CountWarpMergeBlockRow(
    __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    int32_t m, int32_t n, int32_t br, int32_t rowBlockDim, int32_t colBlockDim,
    int32_t colShift, int32_t baseA, int32_t laneId)
{
    int32_t p = 0;
    int32_t e = 0;
    int32_t curBlk = 0x7FFFFFFF;
    InitMergeLane(csrRowPtrA, csrColIndA, m, n, br, rowBlockDim, colBlockDim,
                  colShift, baseA, laneId, p, e, curBlk);
    int32_t count = 0;
    while (true) {
        int32_t minBlk = asc_shfl(asc_reduce_min(curBlk), 0, 32);
        if (minBlk == 0x7FFFFFFF) {
            break;
        }
        count++;
        if (curBlk == minBlk) {
            curBlk = AdvanceMergeLaneAfterBlock(csrColIndA, n, colBlockDim, colShift, baseA, minBlk, p, e);
        }
    }
    return count;
}

// Empty matrix Nnz kernel (m == 0 or n == 0): fills bsrRowPtrC[0..mb] = baseC
__simt_vf__ __aicore__ __launch_bounds__(kCsr2gebsrThreadsPerBlock) inline void
Csr2gebsrEmptyNnzVf(
    __gm__ int32_t *bsrRowPtrC, __gm__ int32_t *nnzbDev,
    int32_t mb, int32_t baseC, int32_t coreId, int32_t numBlocks)
{
    int32_t globalTid = 0;
    int32_t gridStride = 0;
    GetGridThreadCoords(coreId, numBlocks, globalTid, gridStride);
    for (int32_t i = globalTid; i <= mb; i += gridStride) {
        bsrRowPtrC[i] = baseC;
    }
    if (globalTid == 0 && nnzbDev != nullptr) {
        nnzbDev[0] = 0;
    }
}

// Fast path 1x1 Nnz kernel: bsrRowPtrC[i] = csrRowPtrA[i] - baseA + baseC
__simt_vf__ __aicore__ __launch_bounds__(kCsr2gebsrThreadsPerBlock) inline void
Csr2gebsr1x1NnzVf(
    __gm__ const int32_t *csrRowPtrA, __gm__ int32_t *bsrRowPtrC, __gm__ int32_t *nnzbDev,
    int32_t m, int32_t baseA, int32_t baseC, int32_t coreId, int32_t numBlocks)
{
    int32_t globalTid = 0;
    int32_t gridStride = 0;
    GetGridThreadCoords(coreId, numBlocks, globalTid, gridStride);
    int32_t delta = baseC - baseA;
    for (int32_t i = globalTid; i <= m; i += gridStride) {
        bsrRowPtrC[i] = csrRowPtrA[i] + delta;
    }
    if (globalTid == 0 && nnzbDev != nullptr) {
        nnzbDev[0] = csrRowPtrA[m] - csrRowPtrA[0];
    }
}

// Zero-marker K-way merge Nnz Phase 1 (R <= 32)
__simt_vf__ __aicore__ __launch_bounds__(kCsr2gebsrThreadsPerBlock) inline void
Csr2gebsrMergeNnzPhase1Vf(
    __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ int32_t *bsrRowPtrC, __gm__ int32_t *segSum, __ubuf__ int32_t *ubWarpSums,
    int32_t m, int32_t n, int32_t rowBlockDim, int32_t colBlockDim,
    int32_t colShift, int32_t baseA, int32_t brStart, int32_t brEnd, int32_t coreId)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    int32_t laneId = tid & 31;
    int32_t warpId = tid >> 5;
    int32_t numWarps = bdim >> 5;
    int32_t localTotal = 0;

    if (rowBlockDim == 1) {
        for (int32_t br = brStart + tid; br < brEnd; br += bdim) {
            int32_t count = CountSingleRowBlock(csrRowPtrA, csrColIndA, br, n, colBlockDim, colShift, baseA);
            bsrRowPtrC[br + 1] = count;
            localTotal += count;
        }
        int32_t warpSum = asc_reduce_add(localTotal);
        if (laneId == 0) {
            ubWarpSums[warpId] = warpSum;
        }
    } else {
        // One warp per block-row; lane r scans CSR row r using warp-wide asc_reduce_min
        for (int32_t br = brStart + warpId; br < brEnd; br += numWarps) {
            int32_t count = CountWarpMergeBlockRow(
                csrRowPtrA, csrColIndA, m, n, br, rowBlockDim, colBlockDim, colShift, baseA, laneId);
            if (laneId == 0) {
                bsrRowPtrC[br + 1] = count;
                localTotal += count;
            }
        }
        if (laneId == 0) {
            ubWarpSums[warpId] = localTotal;
        }
    }

    asc_syncthreads();
    if (tid == 0) {
        int32_t s = 0;
        for (int32_t w = 0; w < numWarps; ++w) {
            s += ubWarpSums[w];
        }
        StL2(&segSum[coreId], s);
    }
    asc_threadfence();
}

// Fallback Nnz Phase 1 (R > 32): per-core marker[nb], 1 thread per core
__simt_vf__ __aicore__ __launch_bounds__(32) inline void
Csr2gebsrFallbackNnzPhase1Vf(
    __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ int32_t *bsrRowPtrC, __gm__ int32_t *segSum, __gm__ int32_t *coreMarker,
    int32_t m, int32_t n, int32_t nb, int32_t rowBlockDim, int32_t colBlockDim,
    int32_t colShift, int32_t baseA, int32_t brStart, int32_t brEnd, int32_t coreId)
{
    if (threadIdx.x != 0) {
        return;
    }
    for (int32_t c = 0; c < nb; ++c) {
        coreMarker[c] = -1;
    }
    int32_t total = 0;
    for (int32_t br = brStart; br < brEnd; ++br) {
        int32_t rStart = br * rowBlockDim;
        int32_t rEnd = rStart + rowBlockDim;
        if (rEnd > m) {
            rEnd = m;
        }
        int32_t count = 0;
        for (int32_t r = rStart; r < rEnd; ++r) {
            int32_t p0 = csrRowPtrA[r] - baseA;
            int32_t p1 = csrRowPtrA[r + 1] - baseA;
            for (int32_t p = p0; p < p1; ++p) {
                int32_t col = csrColIndA[p] - baseA;
                if (col < 0 || col >= n) {
                    continue;
                }
                int32_t cb = DivColBlock(col, colBlockDim, colShift);
                if (coreMarker[cb] != br) {
                    coreMarker[cb] = br;
                    count++;
                }
            }
        }
        bsrRowPtrC[br + 1] = count;
        total += count;
    }
    StL2(&segSum[coreId], total);
    asc_threadfence();
}

// Parallel PrefixSum Phase 2 (all cores x 256 threads)
__simt_vf__ __aicore__ __launch_bounds__(kCsr2gebsrThreadsPerBlock) inline void
Csr2gebsrNnzPrefixPhase2Vf(
    __gm__ int32_t *bsrRowPtrC, __gm__ const int32_t *segSum, __gm__ int32_t *nnzbDev,
    __ubuf__ int32_t *ubWarpTotals, int32_t brStart, int32_t brEnd,
    int32_t baseC, int32_t coreId, int32_t numBlocks)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    int32_t len = brEnd - brStart;
    int32_t chunk = (len + bdim - 1) / bdim;
    int32_t s0 = brStart + tid * chunk;
    int32_t s1 = s0 + chunk;
    if (s0 > brEnd) { s0 = brEnd; }
    if (s1 > brEnd) { s1 = brEnd; }

    int32_t tSum = 0;
    for (int32_t br = s0; br < s1; ++br) {
        tSum += bsrRowPtrC[br + 1];
    }

    int32_t threadExcl = BlockExclusiveScan256(tSum, ubWarpTotals);
    asc_syncthreads();

    // Parallel load and reduction of segSum[0..numBlocks-1] (numBlocks <= 64) in one L2 round-trip
    int32_t mySeg = (tid < numBlocks) ? LdL2(&segSum[tid]) : 0;
    int32_t myPrefixPart = (tid < coreId) ? mySeg : 0;
    int32_t laneId = tid & 31;
    int32_t warpId = tid >> 5;
    int32_t wPre = asc_reduce_add(myPrefixPart);
    int32_t wTot = (coreId == 0) ? asc_reduce_add(mySeg) : 0;
    if (laneId == 0 && warpId < 2) {
        ubWarpTotals[warpId] = wPre;
        if (coreId == 0) {
            ubWarpTotals[2 + warpId] = wTot;
        }
    }
    asc_syncthreads();

    int32_t coreBase = baseC + ubWarpTotals[0] + ubWarpTotals[1];
    if (coreId == 0 && tid == 0) {
        bsrRowPtrC[0] = baseC;
        if (nnzbDev != nullptr) {
            nnzbDev[0] = ubWarpTotals[2] + ubWarpTotals[3];
        }
    }

    int32_t acc = coreBase + threadExcl;
    for (int32_t br = s0; br < s1; ++br) {
        acc += bsrRowPtrC[br + 1];
        bsrRowPtrC[br + 1] = acc;
    }
}

// Convert Fast Path 1x1 (single kernel, reads nnz on device)
template <typename VAL_T>
__simt_vf__ __aicore__ __launch_bounds__(kCsr2gebsrThreadsPerBlock) inline void
Csr2gebsrConvert1x1Vf(
    __gm__ const VAL_T *csrValA, __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ int32_t *bsrColIndC, __gm__ VAL_T *bsrValC,
    int32_t m, int32_t baseA, int32_t baseC, int32_t coreId, int32_t numBlocks)
{
    int32_t globalTid = 0;
    int32_t gridStride = 0;
    GetGridThreadCoords(coreId, numBlocks, globalTid, gridStride);
    int32_t nnz = csrRowPtrA[m] - csrRowPtrA[0];
    int32_t delta = baseC - baseA;
    for (int32_t k = globalTid; k < nnz; k += gridStride) {
        bsrColIndC[k] = csrColIndA[k] + delta;
        bsrValC[k] = csrValA[k];
    }
}

// Coalesced zero-fill of bsrValC across cores (L2-coherent via StValL2)
template <typename VAL_T>
__simt_vf__ __aicore__ __launch_bounds__(kCsr2gebsrThreadsPerBlock) inline void
Csr2gebsrZeroValVf(
    __gm__ const int32_t *bsrRowPtrC, __gm__ VAL_T *bsrValC,
    int32_t mb, int32_t rowBlockDim, int32_t colBlockDim,
    int32_t baseC, int32_t coreId, int32_t numBlocks)
{
    int32_t nnzb = bsrRowPtrC[mb] - baseC;
    if (nnzb <= 0) {
        return;
    }
    int64_t totalElems = static_cast<int64_t>(nnzb) * static_cast<int64_t>(rowBlockDim) *
                         static_cast<int64_t>(colBlockDim);
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    int64_t coreChunk = ((totalElems + numBlocks - 1) / numBlocks + 255) & ~static_cast<int64_t>(255);
    int64_t cStart = static_cast<int64_t>(coreId) * coreChunk;
    int64_t cEnd = cStart + coreChunk;
    if (cStart >= totalElems) {
        return;
    }
    if (cEnd > totalElems) {
        cEnd = totalElems;
    }

    int64_t i = cStart + tid;
    int64_t stride4 = static_cast<int64_t>(bdim) * 4;
    int64_t limit = cEnd - static_cast<int64_t>(bdim) * 3;
    VAL_T zero = static_cast<VAL_T>(0);
    for (; i < limit; i += stride4) {
        StValL2(bsrValC + i, zero);
        StValL2(bsrValC + i + bdim, zero);
        StValL2(bsrValC + i + 2 * bdim, zero);
        StValL2(bsrValC + i + 3 * bdim, zero);
    }
    for (; i < cEnd; i += bdim) {
        StValL2(bsrValC + i, zero);
    }
    asc_threadfence();
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline void ConvertSingleRowBlock1xC(
    __gm__ const VAL_T *csrValA, __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ const int32_t *bsrRowPtrC, __gm__ int32_t *bsrColIndC, __gm__ VAL_T *bsrValC,
    int32_t br, int32_t n, int32_t colBlockDim, int32_t colShift,
    int32_t baseA, int32_t baseC, int64_t blockSize)
{
    int32_t outBase = bsrRowPtrC[br] - baseC;
    int32_t p = csrRowPtrA[br] - baseA;
    int32_t p1 = csrRowPtrA[br + 1] - baseA;
    int32_t blockIdxOut = 0;
    while (p < p1) {
        int32_t col = csrColIndA[p] - baseA;
        if (col < 0 || col >= n) {
            ++p;
            continue;
        }
        int32_t cb = DivColBlock(col, colBlockDim, colShift);
        int32_t outPos = outBase + blockIdxOut;
        bsrColIndC[outPos] = cb + baseC;
        int64_t valOff = static_cast<int64_t>(outPos) * blockSize;
        while (p < p1) {
            int32_t c2 = csrColIndA[p] - baseA;
            if (c2 < 0 || c2 >= n) {
                ++p;
                continue;
            }
            if (DivColBlock(c2, colBlockDim, colShift) != cb) {
                break;
            }
            StValL2(bsrValC + valOff + (c2 - cb * colBlockDim), csrValA[p]);
            ++p;
        }
        blockIdxOut++;
    }
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline int32_t ScatterLaneForBlock(
    __gm__ const VAL_T *csrValA, __gm__ const int32_t *csrColIndA, __gm__ VAL_T *bsrValC,
    int32_t n, int32_t rowBlockDim, int32_t colBlockDim, int32_t colShift,
    int32_t baseA, int32_t dir, int32_t laneId, int32_t minBlk, int64_t valOff,
    int32_t &p, int32_t e)
{
    while (p < e) {
        int32_t col = csrColIndA[p] - baseA;
        if (col >= 0 && col < n) {
            int32_t cb = DivColBlock(col, colBlockDim, colShift);
            if (cb != minBlk) {
                return cb;
            }
            int32_t lc = col - minBlk * colBlockDim;
            int64_t slot = (dir == 0)
                ? (static_cast<int64_t>(laneId) * colBlockDim + lc)
                : (static_cast<int64_t>(lc) * rowBlockDim + laneId);
            StValL2(bsrValC + valOff + slot, csrValA[p]);
        }
        ++p;
    }
    return 0x7FFFFFFF;
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline void ConvertWarpMergeBlockRow(
    __gm__ const VAL_T *csrValA, __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ const int32_t *bsrRowPtrC, __gm__ int32_t *bsrColIndC, __gm__ VAL_T *bsrValC,
    int32_t m, int32_t n, int32_t br, int32_t rowBlockDim, int32_t colBlockDim,
    int32_t colShift, int32_t baseA, int32_t baseC, int32_t dir, int64_t blockSize, int32_t laneId)
{
    int32_t outBase = bsrRowPtrC[br] - baseC;
    if (outBase >= bsrRowPtrC[br + 1] - baseC) {
        return;
    }
    int32_t p = 0;
    int32_t e = 0;
    int32_t curBlk = 0x7FFFFFFF;
    InitMergeLane(csrRowPtrA, csrColIndA, m, n, br, rowBlockDim, colBlockDim,
                  colShift, baseA, laneId, p, e, curBlk);

    int32_t blockIdxOut = 0;
    while (true) {
        int32_t minBlk = asc_shfl(asc_reduce_min(curBlk), 0, 32);
        if (minBlk == 0x7FFFFFFF) {
            break;
        }
        int32_t outPos = outBase + blockIdxOut;
        if (laneId == 0) {
            bsrColIndC[outPos] = minBlk + baseC;
        }
        if (curBlk == minBlk) {
            int64_t valOff = static_cast<int64_t>(outPos) * blockSize;
            curBlk = ScatterLaneForBlock(csrValA, csrColIndA, bsrValC, n, rowBlockDim, colBlockDim,
                                         colShift, baseA, dir, laneId, minBlk, valOff, p, e);
        }
        blockIdxOut++;
    }
}

// Convert zero-marker warp-parallel K-way merge (R <= 32, zero-fill already completed)
template <typename VAL_T>
__simt_vf__ __aicore__ __launch_bounds__(kCsr2gebsrThreadsPerBlock) inline void
Csr2gebsrConvertMergeVf(
    __gm__ const VAL_T *csrValA, __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ const int32_t *bsrRowPtrC, __gm__ int32_t *bsrColIndC, __gm__ VAL_T *bsrValC,
    int32_t m, int32_t n, int32_t mb, int32_t rowBlockDim, int32_t colBlockDim,
    int32_t colShift, int32_t baseA, int32_t baseC, int32_t dir, int32_t coreId, int32_t numBlocks)
{
    int64_t blockSize = static_cast<int64_t>(rowBlockDim) * colBlockDim;
    if (rowBlockDim == 1) {
        int32_t globalTid = 0;
        int32_t gridStride = 0;
        GetGridThreadCoords(coreId, numBlocks, globalTid, gridStride);
        for (int32_t br = globalTid; br < mb; br += gridStride) {
            ConvertSingleRowBlock1xC(csrValA, csrRowPtrA, csrColIndA, bsrRowPtrC, bsrColIndC, bsrValC,
                                     br, n, colBlockDim, colShift, baseA, baseC, blockSize);
        }
        return;
    }

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t laneId = tid & 31;
    int32_t numWarpsPerBlock = static_cast<int32_t>(blockDim.x) >> 5;
    int32_t warpIdx = coreId * numWarpsPerBlock + (tid >> 5);
    int32_t numWarpsGrid = numBlocks * numWarpsPerBlock;

    for (int32_t br = warpIdx; br < mb; br += numWarpsGrid) {
        ConvertWarpMergeBlockRow(csrValA, csrRowPtrA, csrColIndA, bsrRowPtrC, bsrColIndC, bsrValC,
                                 m, n, br, rowBlockDim, colBlockDim, colShift, baseA, baseC,
                                 dir, blockSize, laneId);
    }
}

__simt_callee__ __aicore__ inline void MarkFallbackPresentCols(
    __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ int32_t *coreMarker, int32_t br, int32_t rStart, int32_t rEnd,
    int32_t n, int32_t colBlockDim, int32_t colShift, int32_t baseA)
{
    for (int32_t r = rStart; r < rEnd; ++r) {
        int32_t p0 = csrRowPtrA[r] - baseA;
        int32_t p1 = csrRowPtrA[r + 1] - baseA;
        for (int32_t p = p0; p < p1; ++p) {
            int32_t col = csrColIndA[p] - baseA;
            if (col >= 0 && col < n) {
                coreMarker[DivColBlock(col, colBlockDim, colShift)] = br;
            }
        }
    }
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline void AssignAndZeroFallbackBlocks(
    __gm__ int32_t *bsrColIndC, __gm__ VAL_T *bsrValC, __gm__ int32_t *coreMarker,
    int32_t br, int32_t nb, int32_t outBase, int32_t baseC, int64_t blockSize)
{
    int32_t blockIdxOut = 0;
    for (int32_t cb = 0; cb < nb; ++cb) {
        if (coreMarker[cb] == br) {
            int32_t outPos = outBase + blockIdxOut;
            bsrColIndC[outPos] = cb + baseC;
            coreMarker[cb] = -(outPos + 2);
            int64_t valOff = static_cast<int64_t>(outPos) * blockSize;
            for (int64_t s = 0; s < blockSize; ++s) {
                bsrValC[valOff + s] = static_cast<VAL_T>(0);
            }
            blockIdxOut++;
        }
    }
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline void ScatterFallbackBlockRow(
    __gm__ const VAL_T *csrValA, __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ VAL_T *bsrValC, __gm__ const int32_t *coreMarker, int32_t rStart, int32_t rEnd,
    int32_t n, int32_t rowBlockDim, int32_t colBlockDim, int32_t colShift,
    int32_t baseA, int32_t dir, int64_t blockSize)
{
    for (int32_t r = rStart; r < rEnd; ++r) {
        int32_t lr = r - rStart;
        int32_t p0 = csrRowPtrA[r] - baseA;
        int32_t p1 = csrRowPtrA[r + 1] - baseA;
        for (int32_t p = p0; p < p1; ++p) {
            int32_t col = csrColIndA[p] - baseA;
            if (col < 0 || col >= n) {
                continue;
            }
            int32_t cb = DivColBlock(col, colBlockDim, colShift);
            int32_t enc = coreMarker[cb];
            if (enc <= -2) {
                int32_t outPos = -(enc + 2);
                int32_t lc = col - cb * colBlockDim;
                int64_t slot = (dir == 0)
                    ? (static_cast<int64_t>(lr) * colBlockDim + lc)
                    : (static_cast<int64_t>(lc) * rowBlockDim + lr);
                bsrValC[static_cast<int64_t>(outPos) * blockSize + slot] = csrValA[p];
            }
        }
    }
}

// Fallback Convert (R > 32): per-core marker[nb]
template <typename VAL_T>
__simt_vf__ __aicore__ __launch_bounds__(32) inline void
Csr2gebsrConvertFallbackVf(
    __gm__ const VAL_T *csrValA, __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ const int32_t *bsrRowPtrC, __gm__ int32_t *bsrColIndC, __gm__ VAL_T *bsrValC,
    __gm__ int32_t *coreMarker, int32_t m, int32_t n, int32_t mb, int32_t nb,
    int32_t rowBlockDim, int32_t colBlockDim, int32_t colShift,
    int32_t baseA, int32_t baseC, int32_t dir, int32_t coreId, int32_t numBlocks)
{
    if (threadIdx.x != 0) {
        return;
    }
    int64_t blockSize = static_cast<int64_t>(rowBlockDim) * colBlockDim;
    for (int32_t c = 0; c < nb; ++c) {
        coreMarker[c] = -1;
    }
    for (int32_t br = coreId; br < mb; br += numBlocks) {
        int32_t outBase = bsrRowPtrC[br] - baseC;
        int32_t outEnd = bsrRowPtrC[br + 1] - baseC;
        if (outBase >= outEnd) {
            continue;
        }
        int32_t rStart = br * rowBlockDim;
        int32_t rEnd = (rStart + rowBlockDim > m) ? m : (rStart + rowBlockDim);

        MarkFallbackPresentCols(csrRowPtrA, csrColIndA, coreMarker, br, rStart, rEnd,
                                n, colBlockDim, colShift, baseA);
        AssignAndZeroFallbackBlocks(bsrColIndC, bsrValC, coreMarker, br, nb, outBase, baseC, blockSize);
        ScatterFallbackBlockRow(csrValA, csrRowPtrA, csrColIndA, bsrValC, coreMarker, rStart, rEnd,
                                n, rowBlockDim, colBlockDim, colShift, baseA, dir, blockSize);
        for (int32_t idx = outBase; idx < outEnd; ++idx) {
            coreMarker[bsrColIndC[idx] - baseC] = -1;
        }
    }
}

template <typename VAL_T>
__aicore__ inline void DispatchConvertTyped(
    GM_ADDR gmCsrValA, __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ const int32_t *bsrRowPtrC, __gm__ int32_t *bsrColIndC, GM_ADDR gmBsrValC,
    GM_ADDR gmWorkspace, const Csr2gebsrConvertTilingData &tiling, int32_t coreId)
{
    auto *csrValA = reinterpret_cast<__gm__ const VAL_T *>(gmCsrValA);
    auto *bsrValC = reinterpret_cast<__gm__ VAL_T *>(gmBsrValC);

    if (tiling.pathMode == kCsr2gebsrPath1x1) {
        asc_vf_call<Csr2gebsrConvert1x1Vf<VAL_T>>(dim3{kCsr2gebsrThreadsPerBlock},
            csrValA, csrRowPtrA, csrColIndA, bsrColIndC, bsrValC,
            tiling.m, tiling.baseA, tiling.baseC, coreId, tiling.numBlocks);
        return;
    }
    if (tiling.pathMode == kCsr2gebsrPathMerge) {
        asc_vf_call<Csr2gebsrZeroValVf<VAL_T>>(dim3{kCsr2gebsrThreadsPerBlock},
            bsrRowPtrC, bsrValC, tiling.mb, tiling.rowBlockDim, tiling.colBlockDim,
            tiling.baseC, coreId, tiling.numBlocks);
        if (tiling.numBlocks > 1) {
            AscendC::SyncAll<true>();
        }
        asc_vf_call<Csr2gebsrConvertMergeVf<VAL_T>>(dim3{kCsr2gebsrThreadsPerBlock},
            csrValA, csrRowPtrA, csrColIndA, bsrRowPtrC, bsrColIndC, bsrValC,
            tiling.m, tiling.n, tiling.mb, tiling.rowBlockDim, tiling.colBlockDim, tiling.colShift,
            tiling.baseA, tiling.baseC, tiling.dir, coreId, tiling.numBlocks);
        return;
    }
    auto *markerBase = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + 512) +
        static_cast<int64_t>(coreId) * tiling.nb;
    asc_vf_call<Csr2gebsrConvertFallbackVf<VAL_T>>(dim3{32},
        csrValA, csrRowPtrA, csrColIndA, bsrRowPtrC, bsrColIndC, bsrValC, markerBase,
        tiling.m, tiling.n, tiling.mb, tiling.nb, tiling.rowBlockDim, tiling.colBlockDim,
        tiling.colShift, tiling.baseA, tiling.baseC, tiling.dir, coreId, tiling.numBlocks);
}

__aicore__ inline void LaunchNnzPhase1(
    __gm__ const int32_t *csrRowPtrA, __gm__ const int32_t *csrColIndA,
    __gm__ int32_t *bsrRowPtrC, __gm__ int32_t *segSum, __ubuf__ int32_t *ubWarpTotals,
    GM_ADDR gmWorkspace, const Csr2gebsrNnzTilingData &tiling,
    int32_t brStart, int32_t brEnd, int32_t coreId)
{
    if (tiling.pathMode == kCsr2gebsrPathMerge) {
        asc_vf_call<Csr2gebsrMergeNnzPhase1Vf>(dim3{kCsr2gebsrThreadsPerBlock},
            csrRowPtrA, csrColIndA, bsrRowPtrC, segSum, ubWarpTotals,
            tiling.m, tiling.n, tiling.rowBlockDim, tiling.colBlockDim, tiling.colShift,
            tiling.baseA, brStart, brEnd, coreId);
        return;
    }
    auto *markerBase = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + 512) +
        static_cast<int64_t>(coreId) * tiling.nb;
    asc_vf_call<Csr2gebsrFallbackNnzPhase1Vf>(dim3{32},
        csrRowPtrA, csrColIndA, bsrRowPtrC, segSum, markerBase,
        tiling.m, tiling.n, tiling.nb, tiling.rowBlockDim, tiling.colBlockDim,
        tiling.colShift, tiling.baseA, brStart, brEnd, coreId);
}

}  // namespace

// Global Kernels & Launchers
extern "C" __global__ __aicore__ void csr2gebsr_nnz_fused_kernel(
    GM_ADDR gmCsrRowPtrA, GM_ADDR gmCsrColIndA, GM_ADDR gmBsrRowPtrC,
    GM_ADDR gmNnzbDev, GM_ADDR gmWorkspace, const Csr2gebsrNnzTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 64);
    auto *ubWarpTotals = reinterpret_cast<__ubuf__ int32_t *>(ubBuf.Get<int32_t>().GetPhyAddr());

    auto *csrRowPtrA = reinterpret_cast<__gm__ const int32_t *>(gmCsrRowPtrA);
    auto *csrColIndA = reinterpret_cast<__gm__ const int32_t *>(gmCsrColIndA);
    auto *bsrRowPtrC = reinterpret_cast<__gm__ int32_t *>(gmBsrRowPtrC);
    auto *nnzbDev = reinterpret_cast<__gm__ int32_t *>(gmNnzbDev);
    auto *segSum = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + 256);
    int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());

    if (tiling.pathMode == kCsr2gebsrPathEmpty) {
        asc_vf_call<Csr2gebsrEmptyNnzVf>(dim3{kCsr2gebsrThreadsPerBlock},
            bsrRowPtrC, nnzbDev, tiling.mb, tiling.baseC, coreId, tiling.numBlocks);
        return;
    }
    if (tiling.pathMode == kCsr2gebsrPath1x1) {
        asc_vf_call<Csr2gebsr1x1NnzVf>(dim3{kCsr2gebsrThreadsPerBlock},
            csrRowPtrA, bsrRowPtrC, nnzbDev, tiling.m, tiling.baseA, tiling.baseC, coreId, tiling.numBlocks);
        return;
    }

    int32_t brStart = coreId * tiling.blockRowsPerCore;
    int32_t brEnd = (brStart + tiling.blockRowsPerCore > tiling.mb) ? tiling.mb : (brStart + tiling.blockRowsPerCore);
    if (brStart > tiling.mb) { brStart = tiling.mb; }

    LaunchNnzPhase1(csrRowPtrA, csrColIndA, bsrRowPtrC, segSum, ubWarpTotals,
                    gmWorkspace, tiling, brStart, brEnd, coreId);
    if (tiling.numBlocks > 1) {
        AscendC::SyncAll<true>();
    }
    asc_vf_call<Csr2gebsrNnzPrefixPhase2Vf>(dim3{kCsr2gebsrThreadsPerBlock},
        bsrRowPtrC, segSum, nnzbDev, ubWarpTotals, brStart, brEnd, tiling.baseC, coreId, tiling.numBlocks);
}

extern "C" void csr2gebsr_nnz_fused_kernel_do(
    GM_ADDR csrRowPtrA, GM_ADDR csrColIndA, GM_ADDR bsrRowPtrC, GM_ADDR nnzbDev,
    GM_ADDR workspace, const Csr2gebsrNnzTilingData &tiling, uint32_t numBlocks, void *stream)
{
    csr2gebsr_nnz_fused_kernel<<<numBlocks, nullptr, stream>>>(
        csrRowPtrA, csrColIndA, bsrRowPtrC, nnzbDev, workspace, tiling);
}

extern "C" __global__ __aicore__ void csr2gebsr_convert_fast_kernel(
    GM_ADDR gmCsrValA, GM_ADDR gmCsrRowPtrA, GM_ADDR gmCsrColIndA, GM_ADDR gmBsrRowPtrC,
    GM_ADDR gmBsrColIndC, GM_ADDR gmBsrValC, GM_ADDR gmWorkspace,
    const Csr2gebsrConvertTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto *csrRowPtrA = reinterpret_cast<__gm__ const int32_t *>(gmCsrRowPtrA);
    auto *csrColIndA = reinterpret_cast<__gm__ const int32_t *>(gmCsrColIndA);
    auto *bsrRowPtrC = reinterpret_cast<__gm__ const int32_t *>(gmBsrRowPtrC);
    auto *bsrColIndC = reinterpret_cast<__gm__ int32_t *>(gmBsrColIndC);
    int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());

    if (tiling.valSize == 8) {
        DispatchConvertTyped<uint64_t>(gmCsrValA, csrRowPtrA, csrColIndA, bsrRowPtrC,
                                       bsrColIndC, gmBsrValC, gmWorkspace, tiling, coreId);
    } else if (tiling.valSize == 4) {
        DispatchConvertTyped<uint32_t>(gmCsrValA, csrRowPtrA, csrColIndA, bsrRowPtrC,
                                       bsrColIndC, gmBsrValC, gmWorkspace, tiling, coreId);
    } else if (tiling.valSize == 2) {
        DispatchConvertTyped<uint16_t>(gmCsrValA, csrRowPtrA, csrColIndA, bsrRowPtrC,
                                       bsrColIndC, gmBsrValC, gmWorkspace, tiling, coreId);
    }
}

extern "C" void csr2gebsr_convert_fast_kernel_do(
    GM_ADDR csrValA, GM_ADDR csrRowPtrA, GM_ADDR csrColIndA, GM_ADDR bsrRowPtrC,
    GM_ADDR bsrColIndC, GM_ADDR bsrValC, GM_ADDR workspace,
    const Csr2gebsrConvertTilingData &tiling, uint32_t numBlocks, void *stream)
{
    csr2gebsr_convert_fast_kernel<<<numBlocks, nullptr, stream>>>(
        csrValA, csrRowPtrA, csrColIndA, bsrRowPtrC, bsrColIndC, bsrValC, workspace, tiling);
}
