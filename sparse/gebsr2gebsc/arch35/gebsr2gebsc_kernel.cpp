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
#include "gebsr2gebsc_kernel.h"

namespace {

__simt_callee__ __aicore__ inline int32_t LdL2(__gm__ const int32_t *p)
{
    return asc_ldcg(const_cast<__gm__ int32_t *>(p));
}

__simt_callee__ __aicore__ inline void StL2(__gm__ int32_t *p, int32_t v)
{
    asc_stcg(p, v);
}

__simt_callee__ __aicore__ inline void InitRadixWarpCoords(
    int32_t coreId, int32_t &tid, int32_t &laneId, int32_t &warpId, int32_t &globalWarpId)
{
    tid = static_cast<int32_t>(threadIdx.x);
    laneId = tid & 31;
    warpId = tid >> 5;
    globalWarpId = coreId * static_cast<int32_t>(kGebsr2GebscWarpsPerBlock) + warpId;
}

__simt_callee__ __aicore__ inline int32_t UpperBoundRow(
    __gm__ const int32_t *bsrRowPtr, int32_t mb, int32_t target)
{
    int32_t lo = 0;
    int32_t hi = mb;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (bsrRowPtr[mid] <= target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int32_t row = lo - 1;
    if (row < 0) { row = 0; }
    if (row >= mb) { row = mb - 1; }
    return row;
}

__simt_callee__ __aicore__ inline int32_t LowerBoundKey(
    __gm__ const int32_t *sortedKeys, int32_t nnzb, int32_t target)
{
    int32_t lo = 0;
    int32_t hi = nnzb;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (LdL2(&sortedKeys[mid]) < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__simt_callee__ __aicore__ inline int32_t WarpInclusiveScanRadix(int32_t val, int32_t laneId)
{
    #pragma unroll
    for (uint32_t stride = 1u; stride < 32u; stride <<= 1u) {
        int32_t neighbor = asc_shfl_up(val, stride, 32);
        val += (laneId >= static_cast<int32_t>(stride)) ? neighbor : 0;
    }
    return val;
}

template <int32_t RADIX_BITS>
__simt_callee__ __aicore__ inline uint32_t BallotMatchDigit(bool active, uint32_t digit)
{
    uint32_t eqMask = asc_ballot(active ? 1 : 0);
    #pragma unroll
    for (int b = 0; b < RADIX_BITS; ++b) {
        int32_t bit = static_cast<int32_t>((digit >> b) & 1u);
        uint32_t m = asc_ballot(bit);
        eqMask &= (bit != 0) ? m : ~m;
    }
    return eqMask;
}

__simt_callee__ __aicore__ inline void ComputeWarpChunkRange(
    int32_t globalWarpId, int32_t warpChunk, int32_t nnzb, int32_t &wkStart, int32_t &wkEnd)
{
    wkStart = globalWarpId * warpChunk;
    wkEnd = wkStart + warpChunk;
    if (wkStart > nnzb) { wkStart = nnzb; }
    if (wkEnd > nnzb) { wkEnd = nnzb; }
}

// Empty matrix kernel (nnzb == 0): fills bscColPtr[0..nb] = idxBase
__simt_vf__ __aicore__ __launch_bounds__(kGebsr2GebscThreadsPerBlock) inline void
Gebsr2GebscEmptyVf(
    __gm__ int32_t *bscColPtr, int32_t nb, int32_t idxBase, int32_t coreId, int32_t numBlocks)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    int32_t globalTid = coreId * bdim + tid;
    int32_t gridStride = numBlocks * bdim;
    for (int32_t i = globalTid; i <= nb; i += gridStride) {
        bscColPtr[i] = idxBase;
    }
}

// Phase 0: Initialize (keyA = col - base, valA = k or row, rowArr = row)
__simt_vf__ __aicore__ __launch_bounds__(kGebsr2GebscThreadsPerBlock) inline void
Gebsr2GebscInitVf(
    __gm__ const int32_t *bsrRowPtr, __gm__ const int32_t *bsrColInd,
    __gm__ int32_t *keyA, __gm__ int32_t *valA, __gm__ int32_t *rowArr,
    int32_t mb, int32_t nnzb, int32_t idxBase, int32_t copyValues,
    int32_t coreId, int32_t numBlocks)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    int32_t globalTid = coreId * bdim + tid;
    int32_t totalThreads = numBlocks * bdim;
    int32_t chunk = (nnzb + totalThreads - 1) / totalThreads;
    int32_t kStart = globalTid * chunk;
    int32_t kEnd = kStart + chunk;
    if (kStart < nnzb) {
        if (kEnd > nnzb) { kEnd = nnzb; }
        int32_t row = UpperBoundRow(bsrRowPtr, mb, kStart + idxBase);
        int32_t rowEnd = bsrRowPtr[row + 1] - idxBase;

        for (int32_t k = kStart; k < kEnd; ++k) {
            while (row + 1 < mb && k >= rowEnd) {
                row++;
                rowEnd = bsrRowPtr[row + 1] - idxBase;
            }
            StL2(&keyA[k], bsrColInd[k] - idxBase);
            if (copyValues == kGebsr2GebscNumeric) {
                StL2(&valA[k], k);
                StL2(&rowArr[k], row);
            } else {
                StL2(&valA[k], row);
            }
        }
    }
    asc_threadfence();
}

// Sub-step A: Per-warp histogram in UB, intra-block exclusive scan, and coalesced blockHist write
template <int32_t RADIX_BITS>
__simt_vf__ __aicore__ __launch_bounds__(kGebsr2GebscThreadsPerBlock) inline void
Gebsr2GebscRadixHistVf(
    __gm__ const int32_t *srcKey, __gm__ int32_t *blockHist, __gm__ int32_t *warpOff,
    __ubuf__ int32_t *ubWarpHist, int32_t nnzb, int32_t shift, int32_t coreId, int32_t warpChunk)
{
    constexpr int32_t RADIX = 1 << RADIX_BITS;
    constexpr uint32_t MASK = static_cast<uint32_t>(RADIX - 1);

    int32_t tid = 0;
    int32_t laneId = 0;
    int32_t warpId = 0;
    int32_t globalWarpId = 0;
    InitRadixWarpCoords(coreId, tid, laneId, warpId, globalWarpId);
    __ubuf__ int32_t *myHist = ubWarpHist + warpId * RADIX;

    for (int32_t b = laneId; b < RADIX; b += 32) {
        myHist[b] = 0;
    }

    int32_t wkStart = 0;
    int32_t wkEnd = 0;
    ComputeWarpChunkRange(globalWarpId, warpChunk, nnzb, wkStart, wkEnd);
    uint32_t lowerMask = (laneId == 0) ? 0u : ((1u << laneId) - 1u);
    for (int32_t base = wkStart; base < wkEnd; base += 32) {
        int32_t k = base + laneId;
        bool active = (k < wkEnd);
        uint32_t digit = active ? ((static_cast<uint32_t>(LdL2(&srcKey[k])) >> shift) & MASK) : 0u;
        uint32_t eqMask = BallotMatchDigit<RADIX_BITS>(active, digit);
        if (active && __popc(eqMask & lowerMask) == 0) {
            myHist[digit] += __popc(eqMask);
        }
    }

    asc_threadfence_block();
    asc_syncthreads();

    // Intra-block exclusive prefix sum across the 8 warps per bin (coalesced GM stores)
    __gm__ int32_t *myBlockRow = blockHist + coreId * RADIX;
    __gm__ int32_t *myWarpOffBase = warpOff + static_cast<int64_t>(coreId) * 8 * RADIX;
    for (int32_t b = tid; b < RADIX; b += 256) {
        int32_t run = 0;
        #pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
            int32_t c = ubWarpHist[w * RADIX + b];
            myWarpOffBase[w * RADIX + b] = run;
            run += c;
        }
        StL2(&myBlockRow[b], run);
    }
    asc_threadfence();
}

__simt_callee__ __aicore__ inline void ExclusiveScanUbScratch(
    __ubuf__ int32_t *ubScanScratch, int32_t count, int32_t tid)
{
    asc_threadfence_block();
    asc_syncthreads();
    if (tid == 0) {
        int32_t run = 0;
        for (int32_t w = 0; w < count; ++w) {
            int32_t t = ubScanScratch[w];
            ubScanScratch[w] = run;
            run += t;
        }
    }
    asc_threadfence_block();
    asc_syncthreads();
}

// Sub-step B: Core 0 coalesced global exclusive prefix sum over blockHist[numBlocks x RADIX]
template <int32_t RADIX_BITS>
__simt_vf__ __aicore__ __launch_bounds__(kGebsr2GebscThreadsPerBlock) inline void
Gebsr2GebscRadixScanVf(
    __gm__ const int32_t *blockHistIn, __gm__ int32_t *blockHistOut,
    __ubuf__ int32_t *ubScanScratch, int32_t numBlocks)
{
    constexpr int32_t RADIX = 1 << RADIX_BITS;
    constexpr int32_t CHUNKS = RADIX / 256;
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t laneId = tid & 31;
    int32_t warpId = tid >> 5;

    int32_t binTotals[CHUNKS];
    int32_t incl[CHUNKS];
    #pragma unroll
    for (int32_t ch = 0; ch < CHUNKS; ++ch) {
        int32_t b = ch * 256 + tid;
        int32_t sum = 0;
        for (int32_t c = 0; c < numBlocks; ++c) {
            int32_t v = LdL2(&blockHistIn[c * RADIX + b]);
            StL2(&blockHistOut[c * RADIX + b], sum);
            sum += v;
        }
        binTotals[ch] = sum;
        incl[ch] = WarpInclusiveScanRadix(sum, laneId);
        if (laneId == 31) {
            ubScanScratch[ch * 8 + warpId] = incl[ch];
        }
    }

    ExclusiveScanUbScratch(ubScanScratch, CHUNKS * 8, tid);

    #pragma unroll
    for (int32_t ch = 0; ch < CHUNKS; ++ch) {
        int32_t b = ch * 256 + tid;
        int32_t binOffset = (incl[ch] - binTotals[ch]) + ubScanScratch[ch * 8 + warpId];
        for (int32_t c = 0; c < numBlocks; ++c) {
            StL2(&blockHistOut[c * RADIX + b], LdL2(&blockHistOut[c * RADIX + b]) + binOffset);
        }
    }
    asc_threadfence();
}

// Sub-step C: Add blockHist offsets into private ubWarpHist and perform stable scatter
template <int32_t RADIX_BITS>
__simt_vf__ __aicore__ __launch_bounds__(kGebsr2GebscThreadsPerBlock) inline void
Gebsr2GebscRadixScatterVf(
    __gm__ const int32_t *srcKey, __gm__ const int32_t *srcVal,
    __gm__ int32_t *dstKey, __gm__ int32_t *dstVal,
    __gm__ const int32_t *blockHist, __gm__ const int32_t *warpOff,
    __ubuf__ int32_t *ubWarpHist, int32_t nnzb, int32_t shift, int32_t coreId, int32_t warpChunk)
{
    constexpr int32_t RADIX = 1 << RADIX_BITS;
    constexpr uint32_t MASK = static_cast<uint32_t>(RADIX - 1);

    int32_t tid = 0;
    int32_t laneId = 0;
    int32_t warpId = 0;
    int32_t globalWarpId = 0;
    InitRadixWarpCoords(coreId, tid, laneId, warpId, globalWarpId);

    // Each warp loads its private myHist[0..RADIX-1] with no cross-warp UB dependency
    __gm__ const int32_t *myBlockRow = blockHist + coreId * RADIX;
    __gm__ const int32_t *myWarpOffRow = warpOff + (static_cast<int64_t>(coreId) * 8 + warpId) * RADIX;
    __ubuf__ int32_t *myHist = ubWarpHist + warpId * RADIX;
    for (int32_t b = laneId; b < RADIX; b += 32) {
        myHist[b] = LdL2(&myBlockRow[b]) + myWarpOffRow[b];
    }

    int32_t wkStart = 0;
    int32_t wkEnd = 0;
    ComputeWarpChunkRange(globalWarpId, warpChunk, nnzb, wkStart, wkEnd);
    uint32_t lowerMask = (laneId == 0) ? 0u : ((1u << laneId) - 1u);
    for (int32_t base = wkStart; base < wkEnd; base += 32) {
        int32_t k = base + laneId;
        bool active = (k < wkEnd);
        int32_t key = active ? LdL2(&srcKey[k]) : 0;
        int32_t val = active ? LdL2(&srcVal[k]) : 0;
        uint32_t digit = active ? ((static_cast<uint32_t>(key) >> shift) & MASK) : 0u;
        uint32_t eqMask = BallotMatchDigit<RADIX_BITS>(active, digit);
        int32_t rank = __popc(eqMask & lowerMask);
        int32_t cnt = __popc(eqMask);

        int32_t baseOff = active ? myHist[digit] : 0;
        uint32_t barrierMask = asc_ballot(1);
        if (active && barrierMask != 0u) {
            int32_t dst = baseOff + rank;
            StL2(&dstKey[dst], key);
            StL2(&dstVal[dst], val);
            if (rank == 0) {
                myHist[digit] = baseOff + cnt;
            }
        }
    }
    asc_threadfence();
}

// Finalize: Build bscColPtr and bscRowInd
__simt_vf__ __aicore__ __launch_bounds__(kGebsr2GebscThreadsPerBlock) inline void
Gebsr2GebscFinalizeStructVf(
    __gm__ const int32_t *sortedKey, __gm__ const int32_t *sortedVal, __gm__ const int32_t *rowArr,
    __gm__ int32_t *bscColPtr, __gm__ int32_t *bscRowInd,
    int32_t nb, int32_t nnzb, int32_t idxBase, int32_t copyValues,
    int32_t coreId, int32_t numBlocks)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    int32_t globalTid = coreId * bdim + tid;
    int32_t gridStride = numBlocks * bdim;

    for (int32_t c = globalTid; c <= nb; c += gridStride) {
        bscColPtr[c] = LowerBoundKey(sortedKey, nnzb, c) + idxBase;
    }

    if (copyValues == kGebsr2GebscNumeric) {
        for (int32_t dst = globalTid; dst < nnzb; dst += gridStride) {
            bscRowInd[dst] = LdL2(&rowArr[LdL2(&sortedVal[dst])]) + idxBase;
        }
    } else {
        for (int32_t dst = globalTid; dst < nnzb; dst += gridStride) {
            bscRowInd[dst] = LdL2(&sortedVal[dst]) + idxBase;
        }
    }
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline VAL_T LdValStream(__gm__ const VAL_T *p)
{
    return *p;
}

template <>
__simt_callee__ __aicore__ inline uint64_t LdValStream<uint64_t>(__gm__ const uint64_t *p)
{
    return static_cast<uint64_t>(asc_ldcg(const_cast<__gm__ unsigned long long int *>(
        reinterpret_cast<__gm__ const unsigned long long int *>(p))));
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline void StValStream(__gm__ VAL_T *p, VAL_T v)
{
    *p = v;
}

template <>
__simt_callee__ __aicore__ inline void StValStream<uint64_t>(__gm__ uint64_t *p, uint64_t v)
{
    asc_stcg(reinterpret_cast<__gm__ unsigned long long int *>(p),
             static_cast<unsigned long long int>(v));
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline void CopyDirectWarpLarge(
    __gm__ const int32_t *sortedOrigIdx, __gm__ const VAL_T *bsrVal, __gm__ VAL_T *bscVal,
    int32_t coreStart, int32_t coreEnd, int32_t blockElems, int64_t be, int32_t tid)
{
    int32_t laneId = tid & 31;
    int32_t warpId = tid >> 5;
    int32_t warpChunk = (((coreEnd - coreStart) + 7) / 8 + 3) & ~3;
    int32_t wStart = coreStart + warpId * warpChunk;
    int32_t wEnd = (wStart + warpChunk > coreEnd) ? coreEnd : (wStart + warpChunk);
    if (wStart >= coreEnd) {
        return;
    }

    int32_t dst = wStart;
    for (; dst + 3 < wEnd; dst += 4) {
        __gm__ const VAL_T *s0 = bsrVal + static_cast<int64_t>(LdL2(&sortedOrigIdx[dst])) * be;
        __gm__ const VAL_T *s1 = bsrVal + static_cast<int64_t>(LdL2(&sortedOrigIdx[dst + 1])) * be;
        __gm__ const VAL_T *s2 = bsrVal + static_cast<int64_t>(LdL2(&sortedOrigIdx[dst + 2])) * be;
        __gm__ const VAL_T *s3 = bsrVal + static_cast<int64_t>(LdL2(&sortedOrigIdx[dst + 3])) * be;
        __gm__ VAL_T *d0 = bscVal + static_cast<int64_t>(dst) * be;
        __gm__ VAL_T *d1 = bscVal + static_cast<int64_t>(dst + 1) * be;
        __gm__ VAL_T *d2 = bscVal + static_cast<int64_t>(dst + 2) * be;
        __gm__ VAL_T *d3 = bscVal + static_cast<int64_t>(dst + 3) * be;
        for (int32_t e = laneId; e < blockElems; e += 32) {
            VAL_T v0 = LdValStream(s0 + e);
            VAL_T v1 = LdValStream(s1 + e);
            VAL_T v2 = LdValStream(s2 + e);
            VAL_T v3 = LdValStream(s3 + e);
            StValStream(d0 + e, v0);
            StValStream(d1 + e, v1);
            StValStream(d2 + e, v2);
            StValStream(d3 + e, v3);
        }
    }
    for (; dst < wEnd; ++dst) {
        __gm__ const VAL_T *srcPtr = bsrVal + static_cast<int64_t>(LdL2(&sortedOrigIdx[dst])) * be;
        __gm__ VAL_T *dstPtr = bscVal + static_cast<int64_t>(dst) * be;
        for (int32_t e = laneId; e < blockElems; e += 32) {
            StValStream(dstPtr + e, LdValStream(srcPtr + e));
        }
    }
}

template <typename VAL_T>
__simt_callee__ __aicore__ inline void CopyDirectSmallBlocks(
    __gm__ const int32_t *sortedOrigIdx, __gm__ const VAL_T *bsrVal, __gm__ VAL_T *bscVal,
    int32_t coreStart, int32_t coreEnd, int32_t blockElems, int64_t be, int32_t tid, int32_t bdim)
{
    if (blockElems >= 4) {
        int32_t subLane = tid & 7;
        int32_t groupInCore = tid >> 3;
        int32_t numGroupsCore = bdim >> 3;
        for (int32_t dst = coreStart + groupInCore; dst < coreEnd; dst += numGroupsCore) {
            __gm__ const VAL_T *srcPtr = bsrVal + static_cast<int64_t>(LdL2(&sortedOrigIdx[dst])) * be;
            __gm__ VAL_T *dstPtr = bscVal + static_cast<int64_t>(dst) * be;
            for (int32_t e = subLane; e < blockElems; e += 8) {
                StValStream(dstPtr + e, LdValStream(srcPtr + e));
            }
        }
        return;
    }
    for (int32_t dst = coreStart + tid; dst < coreEnd; dst += bdim) {
        __gm__ const VAL_T *srcPtr = bsrVal + static_cast<int64_t>(LdL2(&sortedOrigIdx[dst])) * be;
        __gm__ VAL_T *dstPtr = bscVal + static_cast<int64_t>(dst) * be;
        for (int32_t e = 0; e < blockElems; ++e) {
            StValStream(dstPtr + e, LdValStream(srcPtr + e));
        }
    }
}

template <typename VAL_T>
__simt_vf__ __aicore__ __launch_bounds__(kGebsr2GebscThreadsPerBlock) inline void
Gebsr2GebscCopyDirectVf(
    __gm__ const int32_t *sortedOrigIdx, __gm__ const VAL_T *bsrVal, __gm__ VAL_T *bscVal,
    int32_t nnzb, int32_t blockElems, int32_t coreId, int32_t numBlocks)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    int64_t be = static_cast<int64_t>(blockElems);

    // Contiguous core range aligned to 32 blocks to avoid cross-core cache-line false sharing
    int32_t coreChunk = ((nnzb + numBlocks - 1) / numBlocks + 31) & ~31;
    int32_t coreStart = coreId * coreChunk;
    int32_t coreEnd = (coreStart + coreChunk > nnzb) ? nnzb : (coreStart + coreChunk);
    if (coreStart >= nnzb) {
        return;
    }
    if (blockElems >= 16) {
        CopyDirectWarpLarge(sortedOrigIdx, bsrVal, bscVal, coreStart, coreEnd, blockElems, be, tid);
    } else {
        CopyDirectSmallBlocks(sortedOrigIdx, bsrVal, bscVal, coreStart, coreEnd, blockElems, be, tid, bdim);
    }
}

template <typename VAL_T>
__simt_vf__ __aicore__ __launch_bounds__(kGebsr2GebscThreadsPerBlock) inline void
Gebsr2GebscCopyTransposeVf(
    __gm__ const int32_t *sortedOrigIdx, __gm__ const VAL_T *bsrVal, __gm__ VAL_T *bscVal,
    int32_t nnzb, int32_t rA, int32_t cA, int32_t dirA, int32_t coreId, int32_t numBlocks)
{
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t bdim = static_cast<int32_t>(blockDim.x);
    int32_t globalTid = coreId * bdim + tid;
    int32_t gridStride = numBlocks * bdim;
    int64_t be = static_cast<int64_t>(rA) * cA;

    for (int32_t dst = globalTid; dst < nnzb; dst += gridStride) {
        int32_t orig = LdL2(&sortedOrigIdx[dst]);
        __gm__ const VAL_T *srcPtr = bsrVal + static_cast<int64_t>(orig) * be;
        __gm__ VAL_T *dstPtr = bscVal + static_cast<int64_t>(dst) * be;
        for (int32_t r = 0; r < rA; ++r) {
            for (int32_t c = 0; c < cA; ++c) {
                int64_t srcIdx = (dirA == kGebsr2GebscDirRow)
                    ? (static_cast<int64_t>(r) * cA + c)
                    : (static_cast<int64_t>(c) * rA + r);
                int64_t dstIdx = (dirA == kGebsr2GebscDirRow)
                    ? (static_cast<int64_t>(c) * rA + r)
                    : (static_cast<int64_t>(r) * cA + c);
                dstPtr[dstIdx] = srcPtr[srcIdx];
            }
        }
    }
}

__aicore__ inline void RunRadixSortPasses(
    __gm__ int32_t *&srcKey, __gm__ int32_t *&srcVal,
    __gm__ int32_t *&dstKey, __gm__ int32_t *&dstVal,
    __gm__ int32_t *blockHistBase, __gm__ int32_t *warpOff, __ubuf__ int32_t *ubWarpHist,
    int64_t histPassStride, const Gebsr2GebscFusedTilingData &tiling, int32_t coreId, bool multiCore)
{
    for (int32_t pass = 0; pass < tiling.numPasses; ++pass) {
        int32_t shift = pass * 8;
        __gm__ int32_t *blockHistIn = blockHistBase + (2 * pass) * histPassStride;
        __gm__ int32_t *blockHistOut = blockHistBase + (2 * pass + 1) * histPassStride;
        asc_vf_call<Gebsr2GebscRadixHistVf<8>>(dim3{kGebsr2GebscThreadsPerBlock},
            srcKey, blockHistIn, warpOff, ubWarpHist,
            tiling.nnzb, shift, coreId, tiling.warpChunk);
        if (multiCore) { AscendC::SyncAll<true>(); }

        if (coreId == 0) {
            asc_vf_call<Gebsr2GebscRadixScanVf<8>>(dim3{kGebsr2GebscThreadsPerBlock},
                blockHistIn, blockHistOut, ubWarpHist, tiling.numBlocks);
        }
        if (multiCore) { AscendC::SyncAll<true>(); }

        asc_vf_call<Gebsr2GebscRadixScatterVf<8>>(dim3{kGebsr2GebscThreadsPerBlock},
            srcKey, srcVal, dstKey, dstVal, blockHistOut, warpOff, ubWarpHist,
            tiling.nnzb, shift, coreId, tiling.warpChunk);
        if (multiCore) { AscendC::SyncAll<true>(); }

        __gm__ int32_t *tmpK = srcKey; srcKey = dstKey; dstKey = tmpK;
        __gm__ int32_t *tmpV = srcVal; srcVal = dstVal; dstVal = tmpV;
    }
}

template <typename VAL_T>
__aicore__ inline void DispatchCopyValuesTyped(
    __gm__ const int32_t *srcVal, GM_ADDR gmBsrValA, GM_ADDR gmBscVal,
    const Gebsr2GebscFusedTilingData &tiling, int32_t coreId)
{
    auto *bsrVal = reinterpret_cast<__gm__ const VAL_T *>(gmBsrValA);
    auto *bscVal = reinterpret_cast<__gm__ VAL_T *>(gmBscVal);
    if (tiling.copyMode == kGebsr2GebscBlockDirectCopy) {
        int32_t blockElems = tiling.rowBlockDimA * tiling.colBlockDimA;
        asc_vf_call<Gebsr2GebscCopyDirectVf<VAL_T>>(dim3{kGebsr2GebscThreadsPerBlock},
            srcVal, bsrVal, bscVal, tiling.nnzb, blockElems, coreId, tiling.numBlocks);
    } else {
        asc_vf_call<Gebsr2GebscCopyTransposeVf<VAL_T>>(dim3{kGebsr2GebscThreadsPerBlock},
            srcVal, bsrVal, bscVal, tiling.nnzb, tiling.rowBlockDimA, tiling.colBlockDimA,
            tiling.dirA, coreId, tiling.numBlocks);
    }
}

__aicore__ inline void DispatchCopyValues(
    __gm__ const int32_t *srcVal, GM_ADDR gmBsrValA, GM_ADDR gmBscVal,
    const Gebsr2GebscFusedTilingData &tiling, int32_t coreId)
{
    if (tiling.valSize == 8) {
        DispatchCopyValuesTyped<uint64_t>(srcVal, gmBsrValA, gmBscVal, tiling, coreId);
    } else if (tiling.valSize == 4) {
        DispatchCopyValuesTyped<uint32_t>(srcVal, gmBsrValA, gmBscVal, tiling, coreId);
    } else if (tiling.valSize == 2) {
        DispatchCopyValuesTyped<uint16_t>(srcVal, gmBsrValA, gmBscVal, tiling, coreId);
    } else {
        DispatchCopyValuesTyped<uint8_t>(srcVal, gmBsrValA, gmBscVal, tiling, coreId);
    }
}

}  // namespace

// Global Kernels & Launchers
extern "C" __global__ __aicore__ void gebsr2gebsc_empty_kernel(
    GM_ADDR gmBscColPtr, int32_t nb, int32_t idxBase, int32_t numBlocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());
    asc_vf_call<Gebsr2GebscEmptyVf>(dim3{kGebsr2GebscThreadsPerBlock},
        reinterpret_cast<__gm__ int32_t *>(gmBscColPtr), nb, idxBase, coreId, numBlocks);
}

extern "C" void gebsr2gebsc_empty_kernel_do(
    GM_ADDR bscColPtr, int32_t nb, int32_t idxBase, uint32_t numBlocks, void *stream)
{
    gebsr2gebsc_empty_kernel<<<numBlocks, nullptr, stream>>>(
        bscColPtr, nb, idxBase, static_cast<int32_t>(numBlocks));
}

extern "C" __global__ __aicore__ void gebsr2gebsc_fused_kernel(
    GM_ADDR gmBsrRowPtrA, GM_ADDR gmBsrColIndA, GM_ADDR gmBsrValA, GM_ADDR gmBscColPtr,
    GM_ADDR gmBscRowInd, GM_ADDR gmBscVal, GM_ADDR gmWorkspace,
    const Gebsr2GebscFusedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubHistBuf;
    // 8 warps * 256 max bins * 4 bytes = 8192 bytes in UB (persists across SyncAll)
    pipe.InitBuffer(ubHistBuf, kGebsr2GebscWarpsPerBlock * kGebsr2GebscMaxRadixBins * sizeof(int32_t));
    auto ubHistTensor = ubHistBuf.Get<int32_t>();
    auto *ubWarpHist = reinterpret_cast<__ubuf__ int32_t *>(ubHistTensor.GetPhyAddr());

    auto *bsrRowPtr = reinterpret_cast<__gm__ const int32_t *>(gmBsrRowPtrA);
    auto *bsrColInd = reinterpret_cast<__gm__ const int32_t *>(gmBsrColIndA);
    auto *bscColPtr = reinterpret_cast<__gm__ int32_t *>(gmBscColPtr);
    auto *bscRowInd = reinterpret_cast<__gm__ int32_t *>(gmBscRowInd);

    auto *srcKey = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + tiling.offKeyA);
    auto *dstKey = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + tiling.offKeyB);
    auto *srcVal = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + tiling.offValA);
    auto *dstVal = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + tiling.offValB);
    auto *rowArr = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + tiling.offRowArr);
    auto *blockHistBase = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + tiling.offBlockHist);
    auto *warpOff = reinterpret_cast<__gm__ int32_t *>(gmWorkspace + tiling.offWarpOff);
    size_t histBytesRaw = static_cast<size_t>(tiling.numBlocks) * kGebsr2GebscMaxRadixBins * sizeof(int32_t);
    size_t histBytesAligned = (histBytesRaw + 255u) & ~static_cast<size_t>(255u);
    int64_t histPassStride = static_cast<int64_t>(histBytesAligned / sizeof(int32_t));

    int32_t coreId = static_cast<int32_t>(AscendC::GetBlockIdx());
    bool multiCore = (tiling.numBlocks > 1);

    // Phase 0: Initialize keys, values, and row indices
    asc_vf_call<Gebsr2GebscInitVf>(dim3{kGebsr2GebscThreadsPerBlock},
        bsrRowPtr, bsrColInd, srcKey, srcVal, rowArr,
        tiling.mb, tiling.nnzb, tiling.idxBase, tiling.copyValues, coreId, tiling.numBlocks);
    if (multiCore) {
        AscendC::SyncAll<true>();
    }

    RunRadixSortPasses(srcKey, srcVal, dstKey, dstVal, blockHistBase, warpOff,
                       ubWarpHist, histPassStride, tiling, coreId, multiCore);

    // Finalize structure (bscColPtr + bscRowInd)
    asc_vf_call<Gebsr2GebscFinalizeStructVf>(dim3{kGebsr2GebscThreadsPerBlock},
        srcKey, srcVal, rowArr, bscColPtr, bscRowInd,
        tiling.nb, tiling.nnzb, tiling.idxBase, tiling.copyValues, coreId, tiling.numBlocks);

    // Finalize numeric block values (skipped for SYMBOLIC)
    if (tiling.copyValues == kGebsr2GebscNumeric) {
        DispatchCopyValues(srcVal, gmBsrValA, gmBscVal, tiling, coreId);
    }
}

extern "C" void gebsr2gebsc_fused_kernel_do(
    GM_ADDR bsrRowPtrA, GM_ADDR bsrColIndA, GM_ADDR bsrValA, GM_ADDR bscColPtr,
    GM_ADDR bscRowInd, GM_ADDR bscVal, GM_ADDR workspace,
    const Gebsr2GebscFusedTilingData &tiling, uint32_t numBlocks, void *stream)
{
    gebsr2gebsc_fused_kernel<<<numBlocks, nullptr, stream>>>(
        bsrRowPtrA, bsrColIndA, bsrValA, bscColPtr, bscRowInd, bscVal, workspace, tiling);
}
