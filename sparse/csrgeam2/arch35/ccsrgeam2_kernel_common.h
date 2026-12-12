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

#ifndef CCSRGEAM2_KERNEL_COMMON_H_
#define CCSRGEAM2_KERNEL_COMMON_H_

#include <cstdint>
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "csrgeam2_kernel.h"
#include "ccsrgeam2_short_row.h"
#include "csrgeam2_validate.h"
#include "ccsrgeam2_paired_suffix.h"
#include "ccsrgeam2_packed_single.h"

struct Csrgeam2RowIter {
    int32_t row;
    int32_t beginA;
    int32_t endA;
    int32_t beginB;
    int32_t endB;
};

__simt_callee__ __aicore__ __attribute__((always_inline)) inline Csrgeam2RowIter Csrgeam2LoadRow(
    __gm__ const int32_t *rowPtrA, __gm__ const int32_t *rowPtrB,
    int32_t rowStart, int32_t row, int32_t baseA, int32_t baseB)
{
    Csrgeam2RowIter it;
    it.row = rowStart + row;
    it.beginA = rowPtrA[it.row] - baseA;
    it.endA = rowPtrA[it.row + 1] - baseA;
    it.beginB = rowPtrB[it.row] - baseB;
    it.endB = rowPtrB[it.row + 1] - baseB;
    return it;
}

struct Csrgeam2DispatcherBase {
    int32_t m_{0};
    uint32_t rowsPerBlock_{0};

    __aicore__ inline void ComputeRowRangeAndThreads(
        int32_t &rowStart, int32_t &rowEnd, uint32_t &simtThreadNum)
    {
        int32_t outerId = static_cast<int32_t>(AscendC::GetBlockIdx());
        rowStart = outerId * static_cast<int32_t>(rowsPerBlock_);
        rowEnd = rowStart + static_cast<int32_t>(rowsPerBlock_);
        if (rowEnd > m_) {
            rowEnd = m_;
        }
        int32_t coreRangeLen = rowEnd - rowStart;
        simtThreadNum = kCsrgeam2MaxThreadsPerBlock;
        if (static_cast<uint32_t>(coreRangeLen) < simtThreadNum) {
            simtThreadNum = static_cast<uint32_t>(coreRangeLen);
        }
        if (simtThreadNum == 0) {
            simtThreadNum = 1;
        }
        simtThreadNum = (simtThreadNum + kCsrgeam2WarpSize - 1u) & ~(kCsrgeam2WarpSize - 1u);
    }
};

__simt_callee__ __aicore__ __attribute__((always_inline)) inline int32_t Csrgeam2LowerBound(
    __gm__ const int32_t *columns, int32_t begin, int32_t end, int32_t base, int32_t key)
{
    while (begin < end) {
        const int32_t mid = begin + (end - begin) / 2;
        if (columns[mid] - base < key) {
            begin = mid + 1;
        } else {
            end = mid;
        }
    }
    return begin;
}

__simt_callee__ __aicore__ inline int32_t Csrgeam2CountShortInLong(
    __gm__ const int32_t *longCols, int32_t lo, int32_t hi, int32_t longBase,
    __gm__ const int32_t *shortCols, int32_t start, int32_t shorter, int32_t shortBase)
{
    const int32_t longer = hi - lo;
    int32_t uniqueShort = 0;
    for (int32_t k = 0; k < shorter; ++k) {
        const int32_t key = shortCols[start + k] - shortBase;
        lo = Csrgeam2LowerBound(longCols, lo, hi, longBase, key);
        if (lo == hi || longCols[lo] - longBase != key) {
            ++uniqueShort;
        }
    }
    return longer + uniqueShort;
}

__simt_callee__ __aicore__ inline int32_t Csrgeam2CountRowMerge(
    Csrgeam2RowIter it, __gm__ const int32_t *colIndA, __gm__ const int32_t *colIndB,
    int32_t baseA, int32_t baseB)
{
    int32_t count = 0;
    while (it.beginA < it.endA && it.beginB < it.endB) {
        const int32_t colA0 = colIndA[it.beginA] - baseA;
        const int32_t colB0 = colIndB[it.beginB] - baseB;
        if (colA0 < colB0) {
            ++it.beginA;
        } else if (colA0 > colB0) {
            ++it.beginB;
        } else {
            ++it.beginA;
            ++it.beginB;
        }
        ++count;
    }
    return count + (it.endA - it.beginA) + (it.endB - it.beginB);
}

__simt_callee__ __aicore__ inline int32_t Csrgeam2CountRow(
    Csrgeam2RowIter it, __gm__ const int32_t *colIndA, __gm__ const int32_t *colIndB,
    int32_t baseA, int32_t baseB)
{
    const int32_t lenA = it.endA - it.beginA;
    const int32_t lenB = it.endB - it.beginB;
    const bool longerA = lenA >= lenB;
    const int32_t longer = longerA ? lenA : lenB;
    const int32_t shorter = longerA ? lenB : lenA;
    if (shorter == 0) {
        return longer;
    }
    const auto *longCols = longerA ? colIndA : colIndB;
    const auto *shortCols = longerA ? colIndB : colIndA;
    const int32_t longStart = longerA ? it.beginA : it.beginB;
    const int32_t longEnd = longerA ? it.endA : it.endB;
    const int32_t shortStart = longerA ? it.beginB : it.beginA;
    const int32_t longBase = longerA ? baseA : baseB;
    const int32_t shortBase = longerA ? baseB : baseA;
    if (longer >= 256) {
        const int32_t first = longCols[longStart] - longBase;
        const int32_t last = longCols[longStart + longer - 1] - longBase;
        if (last - first == longer - 1 && shortCols[shortStart] - shortBase >= first &&
            shortCols[shortStart + shorter - 1] - shortBase <= last) {
            return longer;
        }
    }
    if (longer >= 128 && shorter <= longer / 32) {
        return Csrgeam2CountShortInLong(longCols, longStart, longEnd, longBase,
                                        shortCols, shortStart, shorter, shortBase);
    }
    return Csrgeam2CountRowMerge(it, colIndA, colIndB, baseA, baseB);
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline int32_t Csrgeam2WarpScan(
    int32_t value, uint32_t lane)
{
    for (uint32_t offset = 1; offset < kCsrgeam2WarpSize; offset <<= 1) {
        const int32_t neighbor = asc_shfl_up(value, offset);
        if (lane >= offset) {
            value += neighbor;
        }
    }
    return value;
}

template <bool Check = false>
__simt_callee__ __aicore__ inline int32_t Csrgeam2CountPairedRow(
    Csrgeam2RowIter row, __gm__ const int32_t *colA, __gm__ const int32_t *colB,
    int32_t baseA, int32_t baseB, uint32_t lane, int32_t n = INT32_MAX)
{
    const uint32_t size = row.endA - row.beginA;
    const uint32_t sizeB = row.endB - row.beginB;
    if (size == 0 || sizeB == 0) {
        if constexpr (Check) {
            return -1;
        }
        return static_cast<int32_t>(size + sizeB);
    }
    if (size != sizeB) {
        return -1;
    }
    int32_t previous = -1;
    int32_t count = 0;
    for (uint32_t tile = 0; tile < size; tile += kCsrgeam2WarpSize) {
        const uint32_t pos = tile + lane;
        const int32_t a = pos < size ?
            static_cast<int32_t>(uint32_t(colA[row.beginA + pos]) - uint32_t(baseA)) : INT32_MAX;
        const int32_t b = pos < size ?
            static_cast<int32_t>(uint32_t(colB[row.beginB + pos]) - uint32_t(baseB)) : INT32_MAX;
        if constexpr (Check) {
            if (asc_ballot(pos < size && (uint32_t(a) >= uint32_t(n) || uint32_t(b) >= uint32_t(n)))) {
                return -2;
            }
        }
        const int32_t high = a > b ? a : b;
        const int32_t low = a < b ? a : b;
        const int32_t left = asc_shfl_up(high, 1);
        if (asc_ballot(pos < size && low <= (lane == 0 ? previous : left))) {
            return -1;
        }
        previous = asc_shfl(high, kCsrgeam2WarpSize - 1);
        const uint32_t active = size - tile < kCsrgeam2WarpSize ? size - tile : kCsrgeam2WarpSize;
        count += active + __builtin_popcount(asc_ballot(a != b));
    }
    return count;
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline void Ccsrgeam2WriteDisjointSpan(
    int32_t begin, int32_t end, int32_t out, int32_t first, int32_t base, int32_t baseC, uint32_t lane,
    __gm__ const int32_t *cols, __gm__ const float *values, __gm__ int32_t *colC, __gm__ float *valC,
    Ccsrgeam2Coefficient scalar)
{
    for (uint32_t i = begin + lane; i < static_cast<uint32_t>(end); i += kCsrgeam2WarpSize) {
        const int32_t col = cols[i] - base;
        Ccsrgeam2WriteValue(colC, valC, out + (col - first), col + baseC, Ccsrgeam2Scale(scalar, values, i));
    }
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline void Ccsrgeam2WritePairedSlot(
    int32_t out, int32_t a, int32_t b, bool hasA, bool hasB, int32_t posA, int32_t posB,
    __gm__ const float *valA, __gm__ const float *valB, __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    Ccsrgeam2Coefficient va{};
    Ccsrgeam2Coefficient vb{};
    if (hasA) {
        va = Ccsrgeam2Scale(alpha, valA, posA);
    }
    if (hasB) {
        vb = Ccsrgeam2Scale(beta, valB, posB);
    }
    if (a == b) {
        Ccsrgeam2WriteValue(colC, valC, out, a + baseC, {va.real + vb.real, va.imag + vb.imag});
        return;
    }
    Ccsrgeam2WriteValue(colC, valC, out, (a < b ? a : b) + baseC, a < b ? va : vb);
    if (hasA && hasB) {
        Ccsrgeam2WriteValue(colC, valC, out + 1, (a > b ? a : b) + baseC, a > b ? va : vb);
    }
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline bool Ccsrgeam2PairTileSeparated(
    int32_t a, int32_t b, uint32_t pos, uint32_t size, uint32_t lane, Csrgeam2RowIter row,
    __gm__ const int32_t *colA, __gm__ const int32_t *colB, int32_t baseA, int32_t baseB)
{
    const int32_t low = a < b ? a : b;
    const int32_t high = a > b ? a : b;
    int32_t next = asc_shfl_down(low, 1);
    if (lane == kCsrgeam2WarpSize - 1 && pos + 1 < size) {
        const uint32_t sizeA = static_cast<uint32_t>(row.endA - row.beginA);
        const uint32_t sizeB = static_cast<uint32_t>(row.endB - row.beginB);
        const int32_t nextA = (pos + 1 < sizeA) ? (colA[row.beginA + pos + 1] - baseA) : INT32_MAX;
        const int32_t nextB = (pos + 1 < sizeB) ? (colB[row.beginB + pos + 1] - baseB) : INT32_MAX;
        next = nextA < nextB ? nextA : nextB;
    }
    return asc_ballot(pos + 1 < size && high >= next) == 0;
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline uint32_t Ccsrgeam2WritePairedPrefix(
    Csrgeam2RowIter row, int32_t &cursor, bool direct, uint32_t lane,
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB,
    __gm__ const float *valB, __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const uint32_t sizeA = row.endA - row.beginA;
    const uint32_t sizeB = row.endB - row.beginB;
    const uint32_t size = sizeA > sizeB ? sizeA : sizeB;
    for (uint32_t tile = 0; tile < size; tile += kCsrgeam2WarpSize) {
        const uint32_t pos = tile + lane;
        const bool hasA = pos < sizeA;
        const bool hasB = pos < sizeB;
        const int32_t a = hasA ? colA[row.beginA + pos] - baseA : INT32_MAX;
        const int32_t b = hasB ? colB[row.beginB + pos] - baseB : INT32_MAX;
        if (!direct && !Ccsrgeam2PairTileSeparated(a, b, pos, size, lane, row, colA, colB, baseA, baseB)) {
            return tile;
        }
        const uint32_t extra = direct ? 0U : asc_ballot(a != b);
        if (pos < size) {
            const int32_t out = cursor + lane + __builtin_popcount(extra & ((1U << lane) - 1));
            Ccsrgeam2WritePairedSlot(out, a, b, hasA, hasB, row.beginA + pos, row.beginB + pos,
                                     valA, valB, colC, valC, baseC, alpha, beta);
        }
        const uint32_t active = size - tile < kCsrgeam2WarpSize ? size - tile : kCsrgeam2WarpSize;
        cursor += active + __builtin_popcount(extra);
    }
    return size;
}

__simt_callee__ __aicore__ inline Csrgeam2RowIter Csrgeam2Partition(
    Csrgeam2RowIter row, __gm__ const int32_t *colA, __gm__ const int32_t *colB,
    int32_t baseA, int32_t baseB, uint32_t lane, bool identical)
{
    const bool majorA = row.endA - row.beginA >= row.endB - row.beginB;
    const int32_t major = majorA ? row.beginA : row.beginB;
    const int32_t size = (majorA ? row.endA : row.endB) - major;
    const int32_t minor = majorA ? row.beginB : row.beginA;
    const int32_t minorEnd = majorA ? row.endB : row.endA;
    const auto *majorCol = majorA ? colA : colB;
    const auto *minorCol = majorA ? colB : colA;
    const int32_t majorBase = majorA ? baseA : baseB;
    const int32_t minorBase = majorA ? baseB : baseA;
    const int32_t begin = static_cast<int32_t>((static_cast<int64_t>(size) * lane) / kCsrgeam2WarpSize);
    const int32_t end = static_cast<int32_t>((static_cast<int64_t>(size) * (lane + 1)) / kCsrgeam2WarpSize);
    int32_t split = minor;
    if (identical) {
        split = minor + begin;
    } else if (begin == size) {
        split = minorEnd;
    } else if (lane != 0) {
        split = Csrgeam2LowerBound(minorCol, minor, minorEnd, minorBase, majorCol[major + begin] - majorBase);
    }
    int32_t next = asc_shfl_down(split, 1);
    if (lane + 1 == kCsrgeam2WarpSize) {
        next = minorEnd;
    }
    return {row.row, majorA ? major + begin : split, majorA ? major + end : next,
            majorA ? split : major + begin, majorA ? next : major + end};
}

__simt_callee__ inline bool Csrgeam2WarpColumnsOrdered(
    __gm__ const int32_t *col, Csrgeam2CheckedRange range, int32_t base, int32_t n, uint32_t lane)
{
    bool bad = false;
    for (uint32_t i = range.begin + lane; i < range.end; i += kCsrgeam2WarpSize) {
        const int32_t value = col[i];
        bad |= uint32_t(value) - uint32_t(base) >= uint32_t(n) || (i != range.begin && col[i - 1] >= value);
    }
    return asc_ballot(bad) == 0;
}

__simt_callee__ inline int32_t Csrgeam2CheckedRowCount(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, uint32_t r, int32_t n, int32_t nnzA, int32_t nnzB,
    int32_t baseA, int32_t baseB, uint32_t lane)
{
    Csrgeam2CheckedRange a{};
    Csrgeam2CheckedRange b{};
    if (!Csrgeam2ReadRange(rowA, r, baseA, nnzA, a) || !Csrgeam2ReadRange(rowB, r, baseB, nnzB, b)) {
        return -1;
    }
    Csrgeam2RowIter row{int32_t(r), int32_t(a.begin), int32_t(a.end), int32_t(b.begin), int32_t(b.end)};
    const int32_t paired = Csrgeam2CountPairedRow<true>(row, colA, colB, baseA, baseB, lane, n);
    if (paired >= 0) {
        return paired;
    }
    if (paired == -2 || !Csrgeam2WarpColumnsOrdered(colA, a, baseA, n, lane) ||
        !Csrgeam2WarpColumnsOrdered(colB, b, baseB, n, lane)) {
        return -1;
    }
    if (a.begin == a.end || b.begin == b.end) {
        return int32_t((a.end - a.begin) + (b.end - b.begin));
    }
    const auto slice = Csrgeam2Partition(row, colA, colB, baseA, baseB, lane, false);
    const int32_t partial = Csrgeam2CountRow(slice, colA, colB, baseA, baseB);
    return asc_shfl(Csrgeam2WarpScan(partial, lane), kCsrgeam2WarpSize - 1);
}

__simt_callee__ __attribute__((always_inline)) inline uint32_t Csrgeam2WarpReduceCheckedCount(
    uint32_t partial, uint32_t lane, uint32_t limit)
{
    for (uint32_t offset = kCsrgeam2WarpSize / 2; offset; offset >>= 1) {
        const uint32_t next = asc_shfl_down(partial, offset);
        if (lane + offset < kCsrgeam2WarpSize) {
            partial = Csrgeam2CheckedCountAdd(partial, next, limit);
        }
    }
    return partial;
}

__simt_callee__ __attribute__((always_inline)) inline bool Csrgeam2RowCMatch(
    __gm__ const int32_t *rowC, uint32_t r, int32_t baseC, int64_t expected)
{
    if (!rowC) {
        return true;
    }
    const int64_t c0 = int64_t(rowC[r]) - baseC;
    const int64_t c1 = int64_t(rowC[r + 1]) - baseC;
    return c0 >= 0 && c1 - c0 == expected;
}

__simt_callee__ __attribute__((always_inline)) inline uint32_t Csrgeam2CheckSingleColRow(
    __gm__ const int32_t *cols, uint32_t pos, int32_t base, int32_t n,
    __gm__ const int32_t *rowC, uint32_t r, int32_t baseC)
{
    const int64_t col = int64_t(cols[pos]) - base;
    return (col >= 0 && col < n && Csrgeam2RowCMatch(rowC, r, baseC, 1)) ? 1u : kCsrgeam2InvalidCsr;
}

__simt_callee__ __attribute__((always_inline)) inline uint32_t Csrgeam2ValidateLightRow(
    __gm__ const int32_t *rowA, __gm__ const int32_t *colA, __gm__ const int32_t *rowB,
    __gm__ const int32_t *colB, __gm__ const int32_t *rowC, uint32_t r,
    int32_t n, int32_t nnzA, int32_t nnzB, int32_t baseA, int32_t baseB, int32_t baseC,
    bool countUnion, bool splitHeavy, Csrgeam2CheckedRange &a, Csrgeam2CheckedRange &b, bool &heavy)
{
    if (!Csrgeam2ReadRange(rowA, r, baseA, nnzA, a) || !Csrgeam2ReadRange(rowB, r, baseB, nnzB, b)) {
        return kCsrgeam2InvalidCsr;
    }
    const uint32_t la = a.end - a.begin;
    const uint32_t lb = b.end - b.begin;
    if (!countUnion) {
        if (splitHeavy && la + lb >= 32) {
            heavy = true;
            return 0u;
        }
        return Csrgeam2ColumnsOrdered(colA, a, baseA, n) && Csrgeam2ColumnsOrdered(colB, b, baseB, n)
            ? 0u : kCsrgeam2InvalidCsr;
    }
    if (la == 0 && lb == 0) {
        return Csrgeam2RowCMatch(rowC, r, baseC, 0) ? 0u : kCsrgeam2InvalidCsr;
    }
    if (la == 1 && lb == 0) {
        return Csrgeam2CheckSingleColRow(colA, a.begin, baseA, n, rowC, r, baseC);
    }
    if (la == 0 && lb == 1) {
        return Csrgeam2CheckSingleColRow(colB, b.begin, baseB, n, rowC, r, baseC);
    }
    if (splitHeavy && la + lb >= 32) {
        heavy = true;
        return 0u;
    }
    const uint32_t u = Csrgeam2CheckedUnion({colA, a, baseA, -1}, {colB, b, baseB, -1}, n);
    return (u != kCsrgeam2InvalidCsr && Csrgeam2RowCMatch(rowC, r, baseC, int64_t(u))) ? u : kCsrgeam2InvalidCsr;
}

__aicore__ inline void Ccsrgeam2ReadScalars(
    const Ccsrgeam2TilingData &t, Ccsrgeam2Coefficient &alpha, Ccsrgeam2Coefficient &beta)
{
    alpha = t.alpha;
    beta = t.beta;
    if (t.alphaPtr != 0) {
        const auto *a = reinterpret_cast<__gm__ const float *>(t.alphaPtr);
        const auto *b = reinterpret_cast<__gm__ const float *>(t.betaPtr);
        alpha = {a[0], a[1]};
        beta = {b[0], b[1]};
    }
}

__aicore__ inline Ccsrgeam2Coefficient Ccsrgeam2ReadSingleScalar(const Ccsrgeam2SingleTilingData &t)
{
    if (!t.scalarPtr) {
        return t.scalar;
    }
    const auto *p = reinterpret_cast<__gm__ const float *>(t.scalarPtr);
    return {p[0], p[1]};
}

__simt_callee__ __attribute__((always_inline)) inline Ccsrgeam2PackedValue Ccsrgeam2ScaleAligned(
    Ccsrgeam2Coefficient scalar, __gm__ const float *values, int32_t pos)
{
    const auto v = reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(values)[pos];
    return {scalar.real * v[0] - scalar.imag * v[1], scalar.real * v[1] + scalar.imag * v[0]};
}

__aicore__ inline void Ccsrgeam2SyncAllOrPipe(uint32_t blocks)
{
    if (blocks > 1) {
        AscendC::SyncAll<true>();
    } else {
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void Ccsrgeam2InvalidateFlagLines(__gm__ uint32_t *flags, uint32_t blocks)
{
    AscendC::GlobalTensor<uint32_t> memory;
    memory.SetGlobalBuffer(flags);
    for (uint32_t i = 0; i < blocks; i += 8) {
        AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(memory[i]);
    }
}

__simt_callee__ __aicore__ __attribute__((always_inline)) inline void Ccsrgeam2ScaleEntriesLoop(
    __gm__ const int32_t *__restrict__ inCols, __gm__ const float *__restrict__ inVals,
    __gm__ int32_t *__restrict__ outCols, __gm__ float *__restrict__ outVals,
    uint32_t begin, uint32_t end, uint32_t lanes, int32_t baseDelta, float real, float imag)
{
    for (uint32_t i = begin + threadIdx.x; i < end; i += lanes) {
        const float vr = inVals[2LL * i];
        const float vi = inVals[2LL * i + 1];
        outCols[i] = inCols[i] + baseDelta;
        outVals[2LL * i] = real * vr - imag * vi;
        outVals[2LL * i + 1] = real * vi + imag * vr;
    }
}

#endif  // CCSRGEAM2_KERNEL_COMMON_H_
