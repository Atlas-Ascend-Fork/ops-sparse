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

#ifndef CCSRGEAM2_PACKED_SINGLE_H_
#define CCSRGEAM2_PACKED_SINGLE_H_

#include "csrgeam2_validate.h"

using Ccsrgeam2Int4 = int32_t __attribute__((vector_size(16)));
using Ccsrgeam2Float4 = float __attribute__((vector_size(16)));
constexpr uint32_t kCcsrgeam2PackedTileRows = 8;

inline bool Ccsrgeam2CanPackSingle(int32_t m, int32_t nnz, uintptr_t addresses)
{
    return (addresses & 15) == 0 && m > 0 && (int64_t(m) * 32 == nnz || int64_t(m) * 128 == nnz);
}

// The certificate covers both ends of the tile, the empty operand and each output row.
template <uint32_t Width>
__simt_callee__ inline bool Ccsrgeam2UniformOffset(__gm__ const int32_t *rows, __gm__ const int32_t *empty,
    __gm__ const int32_t *output, uint32_t row, int32_t base, int32_t emptyBase, int32_t outBase)
{
    const uint32_t offset = row * Width;
    return uint32_t(rows[row]) == offset + base && empty[row] == emptyBase && uint32_t(output[row]) == offset + outBase;
}

template <uint32_t Width>
__simt_callee__ inline bool Ccsrgeam2PackedColumnsOrdered(Ccsrgeam2Int4 v, int32_t previous,
    uint32_t lane, int32_t base, int32_t n)
{
    static_assert(Width == 32 || Width == 128);
    const bool rowStart = (lane & (Width / 4 - 1)) == 0;
    return v[0] >= base && v[0] < v[1] && v[1] < v[2] && v[2] < v[3] &&
        uint32_t(v[3]) - uint32_t(base) < uint32_t(n) && (rowStart || v[0] > previous);
}

// True-length ranges also handle valid but nonuniform rows within a uniform-average batch.
__simt_callee__ inline bool Ccsrgeam2CheckIrregularSingle(__gm__ const int32_t *rows, __gm__ const int32_t *empty,
    __gm__ const int32_t *cols, __gm__ const int32_t *output, uint32_t first, uint32_t last,
    uint32_t lane, const Ccsrgeam2SingleTilingData &t)
{
    bool valid = true;
    if (lane == 0) {
        if (!first) valid = rows[0] == t.base;
        if (last == uint32_t(t.m))
            valid &= int64_t(rows[last]) - t.base == t.nnz && empty[last] == t.emptyBase &&
                     int64_t(output[last]) - t.outBase == t.nnz;
    }
    for (uint32_t r = first; r < last; ++r) {
        Csrgeam2CheckedRange range{};
        if (!Csrgeam2SingleRowValid(rows, empty, output, r, t.base, t.emptyBase, t.outBase, t.nnz, range)) {
            valid = false;
            continue;
        }
        for (uint32_t i = range.begin + lane; i < range.end; i += kCsrgeam2WarpSize)
            valid &= Csrgeam2SingleColumnValid(cols, i, range.begin, t.base, t.n);
    }
    return valid;
}

__simt_callee__ inline Ccsrgeam2Float4 Ccsrgeam2ScaleTwo(Ccsrgeam2Float4 v, float real, float imag)
{
    return Ccsrgeam2Float4{real * v[0] - imag * v[1], real * v[1] + imag * v[0],
            real * v[2] - imag * v[3], real * v[3] + imag * v[2]};
}

#endif
