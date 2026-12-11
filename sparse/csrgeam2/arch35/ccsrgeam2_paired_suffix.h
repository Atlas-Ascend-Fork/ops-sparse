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

#ifndef CCSRGEAM2_PAIRED_SUFFIX_H_
#define CCSRGEAM2_PAIRED_SUFFIX_H_

#include "ccsrgeam2_row.h"

// For two inputs of length L with U union entries, each input has U-L exclusive
// entries. Prove the last U-L ranks in each input partition consecutive pairs
// strictly above both prefixes. All remaining L-(U-L) ranks must then be common.
__simt_callee__ inline bool Ccsrgeam2TryPairedSuffix(
    int32_t beginA, int32_t beginB, int32_t length, int32_t unionLength, int32_t out, uint32_t lane,
    __gm__ const int32_t *colA, __gm__ const float *valA, __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ int32_t *colC, __gm__ float *valC, int32_t baseA, int32_t baseB, int32_t baseC,
    Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const int32_t tail = unionLength - length;
    const int32_t common = length - tail;
    // Limit the proof to two warp tiles. Each lane keeps only its two ownership bits.
    if (tail <= 0 || static_cast<uint32_t>(tail) > 2 * kCsrgeam2WarpSize || common <= 0) {
        return false;
    }
    const int32_t suffixA = beginA + common, suffixB = beginB + common;
    const int32_t firstA = colA[suffixA] - baseA, firstB = colB[suffixB] - baseB;
    const int32_t first = firstA < firstB ? firstA : firstB;
    if (colA[suffixA - 1] - baseA >= first || colB[suffixB - 1] - baseB >= first) {
        return false;
    }
    bool invalid = false;
    uint32_t aIsSecond = 0;
    for (uint32_t i = lane, tile = 0; i < static_cast<uint32_t>(tail); i += kCsrgeam2WarpSize, ++tile) {
        const uint32_t a = (colA[suffixA + i] - baseA) - first;
        const uint32_t b = (colB[suffixB + i] - baseB) - first;
        // Relative ranks must be exactly {2*i, 2*i+1}, in either order.
        invalid |= (a ^ b) != 1U || (a >> 1) != i;
        aIsSecond |= (a & 1U) << tile;
    }
    if (asc_ballot(invalid)) {
        return false;
    }
    for (uint32_t i = lane; i < static_cast<uint32_t>(common); i += kCsrgeam2WarpSize) {
        const auto a = Ccsrgeam2Scale(alpha, valA, beginA + i);
        const auto b = Ccsrgeam2Scale(beta, valB, beginB + i);
        Ccsrgeam2WriteValue(colC, valC, out + i, (colA[beginA + i] - baseA) + baseC,
                            {a.real + b.real, a.imag + b.imag});
    }
    for (uint32_t i = lane; i < static_cast<uint32_t>(tail); i += kCsrgeam2WarpSize, aIsSecond >>= 1) {
        const int32_t rank = static_cast<int32_t>(2 * i);
        const int32_t dst = out + common + rank;
        const int32_t col = first + rank + baseC;
        const auto a = Ccsrgeam2Scale(alpha, valA, suffixA + i);
        const auto b = Ccsrgeam2Scale(beta, valB, suffixB + i);
        const bool reversed = (aIsSecond & 1U) != 0;
        Ccsrgeam2WriteValue(colC, valC, dst, col, reversed ? b : a);
        Ccsrgeam2WriteValue(colC, valC, dst + 1, col + 1, reversed ? a : b);
    }
    return true;
}

#endif  // CCSRGEAM2_PAIRED_SUFFIX_H_
