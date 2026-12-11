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

#ifndef CCSRGEAM2_SHORT_ROW_H_
#define CCSRGEAM2_SHORT_ROW_H_

#include <cstdint>
#include "ccsrgeam2_row.h"

// A short row fits in one warp. Strict separation of adjacent pair intervals
// proves the concatenation is ordered. Every earlier unequal pair adds one slot.
__simt_callee__ inline bool Ccsrgeam2TryShortRow(
    int32_t beginA, int32_t beginB, uint32_t length, int32_t out, uint32_t lane,
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB,
    __gm__ const float *valB, __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const bool active = lane < length;
    const int32_t a = active ? colA[beginA + lane] - baseA : INT32_MAX;
    const int32_t b = active ? colB[beginB + lane] - baseB : INT32_MAX;
    const int32_t previousHigh = asc_shfl_up(a > b ? a : b, 1);
    const int32_t low = a < b ? a : b;
    if (asc_ballot(active && lane != 0 && low <= previousHigh)) {
        return false;
    }
    const uint32_t different = asc_ballot(a != b);
    if (active) {
        const int32_t earlier = __builtin_popcount(different & ((1U << lane) - 1));
        const int32_t first = out + static_cast<int32_t>(lane) + earlier;
        const auto va = Ccsrgeam2Scale(alpha, valA, beginA + lane);
        const auto vb = Ccsrgeam2Scale(beta, valB, beginB + lane);
        if (a == b) {
            Ccsrgeam2WriteValue(colC, valC, first, a + baseC, {va.real + vb.real, va.imag + vb.imag});
        } else {
            Ccsrgeam2WriteValue(colC, valC, first + (b < a), a + baseC, va);
            Ccsrgeam2WriteValue(colC, valC, first + (a < b), b + baseC, vb);
        }
    }
    return true;
}

// A full warp can issue consecutive column and complex stores for pairs in the
// disjoint tail. Keep the public four-byte-aligned ABI on its original path.
using Ccsrgeam2PackedValue = float __attribute__((vector_size(8), __may_alias__));
using Ccsrgeam2PackedValues = float __attribute__((vector_size(16), __may_alias__));
using Ccsrgeam2PackedCols = int32_t __attribute__((vector_size(8), __may_alias__));

__simt_callee__ inline bool Ccsrgeam2TryPackedWarp(
    int32_t beginA, int32_t beginB, int32_t unionLength, int32_t out, uint32_t lane,
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB,
    __gm__ const float *valB, __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    constexpr int32_t width = static_cast<int32_t>(kCsrgeam2WarpSize);
    const int32_t common = 2 * width - unionLength;
    const int32_t tail = out + common;
    if (((reinterpret_cast<uintptr_t>(valA) | reinterpret_cast<uintptr_t>(valB)) & 7U) ||
        (reinterpret_cast<uintptr_t>(valC + 2LL * tail) & 15U) ||
        (reinterpret_cast<uintptr_t>(colC + tail) & 7U)) {
        return false;
    }
    const int32_t i = static_cast<int32_t>(lane);
    const int32_t ca = colA[beginA + i] - baseA, cb = colB[beginB + i] - baseB;
    const int32_t delta = ca - cb;
    // The exact intersection is known from rowC. An equal prefix accounts for
    // all common keys; disjoint consecutive pairs then occur in sorted order.
    if (asc_ballot(i < common ? delta != 0 : (delta != -1 && delta != 1))) {
        return false;
    }
    const auto a = reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(valA)[beginA + i];
    const auto b = reinterpret_cast<__gm__ const Ccsrgeam2PackedValue *>(valB)[beginB + i];
    const Ccsrgeam2PackedValue va = {alpha.real * a[0] - alpha.imag * a[1],
                                     alpha.real * a[1] + alpha.imag * a[0]};
    const Ccsrgeam2PackedValue vb = {beta.real * b[0] - beta.imag * b[1],
                                     beta.real * b[1] + beta.imag * b[0]};
    if (i < common) {
        colC[out + i] = ca + baseC;
        reinterpret_cast<__gm__ Ccsrgeam2PackedValue *>(valC)[out + i] = va + vb;
    } else {
        const int32_t pair = i - common;
        const int32_t first = (ca < cb ? ca : cb) + baseC;
        const auto low = ca < cb ? va : vb, high = ca < cb ? vb : va;
        const Ccsrgeam2PackedCols cols = {first, first + 1};
        const Ccsrgeam2PackedValues values = {low[0], low[1], high[0], high[1]};
        reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC + tail)[pair] = cols;
        reinterpret_cast<__gm__ Ccsrgeam2PackedValues *>(valC + 2LL * tail)[pair] = values;
    }
    return true;
}


// The surrounding merge has proved that every normalized column in this
// disjoint row has output rank (column - first). Pack adjacent output pairs
// when aligned; a lane with different ranks can scatter to its two own slots.
__simt_callee__ inline bool Ccsrgeam2WriteFourDisjointTiles(
    int32_t beginA, int32_t beginB, int32_t out, int32_t first, uint32_t lane,
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ int32_t *colC, __gm__ float *valC, int32_t baseA, int32_t baseB, int32_t baseC,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    if ((reinterpret_cast<uintptr_t>(colC + out) & 7U) ||
        (reinterpret_cast<uintptr_t>(valC + 2LL * out) & 15U)) {
        return false;
    }
    for (int32_t i = static_cast<int32_t>(lane); i < 4 * int32_t(kCsrgeam2WarpSize); i += kCsrgeam2WarpSize) {
        const int32_t ca = colA[beginA + i] - baseA;
        const int32_t cb = colB[beginB + i] - baseB;
        const auto va = Ccsrgeam2Scale(alpha, valA, beginA + i);
        const auto vb = Ccsrgeam2Scale(beta, valB, beginB + i);
        const int32_t rankA = ca - first, rankB = cb - first;
        if ((rankA ^ rankB) == 1 && (rankA >> 1) == i) {
            const auto low = rankA < rankB ? va : vb;
            const auto high = rankA < rankB ? vb : va;
            const int32_t col = first + 2 * i + baseC;
            const Ccsrgeam2PackedCols cols = {col, col + 1};
            const Ccsrgeam2PackedValues vals = {low.real, low.imag, high.real, high.imag};
            reinterpret_cast<__gm__ Ccsrgeam2PackedCols *>(colC + out)[i] = cols;
            reinterpret_cast<__gm__ Ccsrgeam2PackedValues *>(valC + 2LL * out)[i] = vals;
        } else {
            Ccsrgeam2WriteValue(colC, valC, out + rankA, ca + baseC, va);
            Ccsrgeam2WriteValue(colC, valC, out + rankB, cb + baseC, vb);
        }
    }
    return true;
}

#endif  // CCSRGEAM2_SHORT_ROW_H_
