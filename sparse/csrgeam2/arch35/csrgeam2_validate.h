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

#ifndef CSRGEAM2_VALIDATE_H_
#define CSRGEAM2_VALIDATE_H_

#include <cstdint>
#include "csrgeam2_tiling_data.h"

struct Csrgeam2CheckedRange {
    uint32_t begin;
    uint32_t end;
};

// Never form a column address before both raw offsets have been widened and range-checked.
__simt_callee__ inline bool Csrgeam2ReadRange(__gm__ const int32_t *offsets, uint32_t row,
    int32_t base, int32_t nnz, Csrgeam2CheckedRange &range)
{
    const int64_t begin = int64_t(offsets[row]) - base;
    const int64_t end = int64_t(offsets[row + 1]) - base;
    if (begin < 0 || begin > end || end > nnz) return false;
    range = {static_cast<uint32_t>(begin), static_cast<uint32_t>(end)};
    return true;
}

__simt_callee__ inline bool Csrgeam2ColumnsOrdered(__gm__ const int32_t *columns,
    Csrgeam2CheckedRange range, int32_t base, int32_t n)
{
    int64_t previous = -1;
    for (uint32_t i = range.begin; i < range.end; ++i) {
        const int64_t col = int64_t(columns[i]) - base;
        if (col <= previous || col >= n) return false;
        previous = col;
    }
    return true;
}

// INT32_MAX is outside the normalized interval [0,n), including n==INT32_MAX.
struct Csrgeam2CheckedCursor {
    __gm__ const int32_t *columns;
    Csrgeam2CheckedRange range;
    int32_t base;
    int32_t current;
    __simt_callee__ inline bool Advance(int32_t n)
    {
        if (range.begin == range.end) {
            current = INT32_MAX;
            return true;
        }
        const int64_t next = int64_t(columns[range.begin++]) - base;
        if (next <= current || next >= n) return false;
        current = static_cast<int32_t>(next);
        return true;
    }
};

__simt_callee__ inline uint32_t Csrgeam2CheckedUnion(Csrgeam2CheckedCursor a,
    Csrgeam2CheckedCursor b, int32_t n)
{
    if (!a.Advance(n) || !b.Advance(n)) return kCsrgeam2InvalidCsr;
    uint32_t count = 0;
    while (a.current != INT32_MAX || b.current != INT32_MAX) {
        const int32_t next = a.current < b.current ? a.current : b.current;
        if ((a.current == next && !a.Advance(n)) || (b.current == next && !b.Advance(n)))
            return kCsrgeam2InvalidCsr;
        ++count;
    }
    return count;
}

// An empty operand contributes no coordinates. The other operand then determines every
// expected output offset independently, including empty rows and the final entry.
__simt_callee__ inline bool Csrgeam2SingleRowValid(__gm__ const int32_t *activeRows,
    __gm__ const int32_t *emptyRows, __gm__ const int32_t *resultRows, uint32_t r, int32_t activeBase,
    int32_t emptyBase, int32_t resultBase, int32_t nnz, Csrgeam2CheckedRange &range)
{
    return Csrgeam2ReadRange(activeRows, r, activeBase, nnz, range) && emptyRows[r] == emptyBase &&
           (!resultRows || int64_t(resultRows[r]) - resultBase == range.begin);
}

__simt_callee__ inline bool Csrgeam2SingleColumnValid(__gm__ const int32_t *columns, uint32_t i,
    uint32_t rowBegin, int32_t base, int32_t n)
{
    const int32_t col = columns[i];
    return uint32_t(col) - uint32_t(base) < uint32_t(n) && (i == rowBegin || col > columns[i - 1]);
}

template <bool Wide>
__simt_callee__ inline bool Csrgeam2SingleLaneValid(__gm__ const int32_t *rows,
    __gm__ const int32_t *emptyRows, __gm__ const int32_t *cols, __gm__ const int32_t *outRows,
    uint32_t m, int32_t n, int32_t nnz, int32_t base, int32_t emptyBase, int32_t outBase,
    uint32_t warp, uint32_t lane, uint32_t gridWarps)
{
    bool valid = true;
    if (nnz == 0) {
        for (uint32_t r = warp * kCsrgeam2WarpSize + lane; r <= m; r += gridWarps * kCsrgeam2WarpSize) {
            valid &= rows[r] == base && emptyRows[r] == emptyBase && (!outRows || outRows[r] == outBase);
        }
        return valid;
    }
    if (warp == 0 && lane == 0) {
        valid = rows[0] == base && int64_t(rows[m]) - base == nnz && emptyRows[m] == emptyBase &&
                (!outRows || int64_t(outRows[m]) - outBase == nnz);
    }
    const uint32_t first = Wide ? warp : warp * kCsrgeam2WarpSize + lane;
    const uint32_t stride = Wide ? gridWarps : gridWarps * kCsrgeam2WarpSize;
    for (uint32_t r = first; r < m; r += stride) {
        Csrgeam2CheckedRange range{};
        if (!Csrgeam2SingleRowValid(rows, emptyRows, outRows, r, base, emptyBase, outBase, nnz, range)) {
            valid = false;
            continue;
        }
        for (uint32_t i = range.begin + (Wide ? lane : 0); i < range.end; i += Wide ? kCsrgeam2WarpSize : 1) {
            valid &= Csrgeam2SingleColumnValid(cols, i, range.begin, base, n);
        }
    }
    return valid;
}

// Strict order may restart only at a row boundary. Looking up a boundary is
// necessary only where adjacent raw column indices fail to increase. Row
// offsets are checked independently, even for empty rows between two entries.
__simt_callee__ inline bool Csrgeam2IsRowBoundary(__gm__ const int32_t *rows, uint32_t m, int32_t key)
{
    uint32_t lo = 1, hi = m;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (rows[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < m && rows[lo] == key;
}

__simt_callee__ inline bool Csrgeam2FlatColumnsOrdered(__gm__ const int32_t *rows,
    __gm__ const int32_t *col, int32_t m, int32_t n, int32_t nnz, int32_t base,
    uint32_t worker, uint32_t workers)
{
    for (uint32_t i = worker; i < static_cast<uint32_t>(nnz); i += workers) {
        const int32_t v = col[i];
        if (static_cast<uint32_t>(v) - static_cast<uint32_t>(base) >= static_cast<uint32_t>(n))
            return false;
        if (i && v <= col[i - 1] && !Csrgeam2IsRowBoundary(rows, static_cast<uint32_t>(m), int32_t(i) + base))
            return false;
    }
    return true;
}

template <bool FlatColumns = false>
__simt_callee__ inline uint32_t Csrgeam2ValidateRow(__gm__ const int32_t *rowA,
    __gm__ const int32_t *colA, __gm__ const int32_t *rowB, __gm__ const int32_t *colB,
    __gm__ const int32_t *expectedRowC, uint32_t r, const Csrgeam2ValidationTilingData &t)
{
    Csrgeam2CheckedRange a{}, b{};
    if (!Csrgeam2ReadRange(rowA, r, t.baseA, t.nnzA, a) ||
        !Csrgeam2ReadRange(rowB, r, t.baseB, t.nnzB, b))
        return kCsrgeam2InvalidCsr;
    if (!t.countUnion) {
        if constexpr (FlatColumns) return 0;
        return Csrgeam2ColumnsOrdered(colA, a, t.baseA, t.n) && Csrgeam2ColumnsOrdered(colB, b, t.baseB, t.n) ?
               0 : kCsrgeam2InvalidCsr;
    }
    uint32_t count;
    const uint32_t la = a.end - a.begin, lb = b.end - b.begin;
    if (FlatColumns && (la == 0 || lb == 0)) {
        count = la + lb;
    } else if (FlatColumns && (la == static_cast<uint32_t>(t.n) || lb == static_cast<uint32_t>(t.n))) {
        // A valid row with n distinct in-range columns contains the whole column domain.
        count = static_cast<uint32_t>(t.n);
    } else {
        count = Csrgeam2CheckedUnion({colA, a, t.baseA, -1}, {colB, b, t.baseB, -1}, t.n);
    }
    if (expectedRowC) {
        const int64_t begin = int64_t(expectedRowC[r]) - t.baseC;
        const int64_t end = int64_t(expectedRowC[r + 1]) - t.baseC;
        if (begin < 0 || end - begin != int64_t(count)) return kCsrgeam2InvalidCsr;
    }
    return count;
}

__simt_callee__ inline bool Csrgeam2ValidEndpoints(__gm__ const int32_t *rowA,
    __gm__ const int32_t *rowB, __gm__ const int32_t *rowC, const Csrgeam2ValidationTilingData &t)
{
    // A missing zero-row input has no coordinate to inspect.
    return (!rowA || (rowA[0] == t.baseA && int64_t(rowA[t.m]) - t.baseA == t.nnzA)) &&
           (!rowB || (rowB[0] == t.baseB && int64_t(rowB[t.m]) - t.baseB == t.nnzB)) &&
           (!rowC || rowC[0] == t.baseC);
}

__simt_callee__ inline uint32_t Csrgeam2CheckedCountAdd(uint32_t a, uint32_t b, uint32_t maxCount)
{
    const uint64_t total = uint64_t(a) + b;
    return total <= maxCount ? static_cast<uint32_t>(total) : kCsrgeam2InvalidCsr;
}

#endif
