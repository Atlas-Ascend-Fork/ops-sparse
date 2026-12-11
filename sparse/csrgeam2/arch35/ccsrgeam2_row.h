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

#ifndef CCSRGEAM2_ROW_H_
#define CCSRGEAM2_ROW_H_

#include <cstdint>
#include "csrgeam2_tiling_data.h"

__simt_callee__ inline Ccsrgeam2Coefficient Ccsrgeam2Scale(
    Ccsrgeam2Coefficient scalar, __gm__ const float *values, int32_t pos)
{
    const int64_t offset = 2LL * pos;
    const float real = values[offset];
    const float imag = values[offset + 1];
    return {scalar.real * real - scalar.imag * imag, scalar.real * imag + scalar.imag * real};
}

__simt_callee__ inline void Ccsrgeam2WriteValue(
    __gm__ int32_t *cols, __gm__ float *values, int32_t out, int32_t col, Ccsrgeam2Coefficient value)
{
    cols[out] = col;
    values[2LL * out] = value.real;
    values[2LL * out + 1] = value.imag;
}

// Merge sorted zero-based column coordinates, preserving explicit and cancelling zeros.
__simt_callee__ inline void Ccsrgeam2MergeRow(
    int32_t a, int32_t endA, int32_t b, int32_t endB, int32_t out,
    __gm__ const int32_t *colA, __gm__ const float *valA,
    __gm__ const int32_t *colB, __gm__ const float *valB,
    __gm__ int32_t *colC, __gm__ float *valC,
    int32_t baseA, int32_t baseB, int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    while (a < endA || b < endB) {
        // n is signed int32, so INT32_MAX lies beyond every valid zero-based column.
        const int32_t ca = a < endA ? colA[a] - baseA : INT32_MAX;
        const int32_t cb = b < endB ? colB[b] - baseB : INT32_MAX;
        const int32_t col = ca < cb ? ca : cb;
        Ccsrgeam2Coefficient value;
        if (ca == col) {
            value = Ccsrgeam2Scale(alpha, valA, a++);
            if (cb == col) {
                const auto term = Ccsrgeam2Scale(beta, valB, b++);
                value.real += term.real;
                value.imag += term.imag;
            }
        } else {
            value = Ccsrgeam2Scale(beta, valB, b++);
        }
        colC[out] = col + baseC;
        valC[2LL * out] = value.real;
        valC[2LL * out + 1] = value.imag;
        ++out;
    }
}

#endif  // CCSRGEAM2_ROW_H_
