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

#ifndef CCSRGEAM2_TWO_ENTRY_ROW_H_
#define CCSRGEAM2_TWO_ENTRY_ROW_H_

#include "ccsrgeam2_row.h"
#include "csrgeam2_validate.h"

struct Ccsrgeam2TwoEntryRow {
    int32_t a, b, out;
    int32_t a0, a1, b0, b1;
};

// Each lane validates its actual input and output offsets. The nonnegative a0 tag
// is published only for a pair of sorted, in-range two-entry rows.
__simt_callee__ inline bool Ccsrgeam2PlanTwoEntryRow(__gm__ const int32_t *rowA, __gm__ const int32_t *colA,
    __gm__ const int32_t *rowB, __gm__ const int32_t *colB, __gm__ const int32_t *rowC, uint32_t r,
    int32_t nnz, int32_t n, int32_t baseA, int32_t baseB, int32_t baseC, int32_t total, Ccsrgeam2TwoEntryRow &plan)
{
    Csrgeam2CheckedRange a{}, b{}, out{};
    if (!Csrgeam2ReadRange(rowA, r, baseA, nnz, a) || !Csrgeam2ReadRange(rowB, r, baseB, nnz, b) ||
        !Csrgeam2ReadRange(rowC, r, baseC, total, out)) return false;
    plan.a = int32_t(a.begin);
    plan.b = int32_t(b.begin);
    plan.out = int32_t(out.begin);
    plan.a0 = -1;
    if (a.end - a.begin != 2 || b.end - b.begin != 2) {
        const uint32_t count = Csrgeam2CheckedUnion({colA, a, baseA, -1}, {colB, b, baseB, -1}, n);
        return count == out.end - out.begin;
    }
    const uint32_t a0 = uint32_t(colA[a.begin]) - uint32_t(baseA);
    const uint32_t a1 = uint32_t(colA[a.begin + 1]) - uint32_t(baseA);
    const uint32_t b0 = uint32_t(colB[b.begin]) - uint32_t(baseB);
    const uint32_t b1 = uint32_t(colB[b.begin + 1]) - uint32_t(baseB);
    if (a0 >= a1 || a1 >= uint32_t(n) || b0 >= b1 || b1 >= uint32_t(n)) return false;
    const uint32_t common = (a0 == b0) + (a0 == b1) + (a1 == b0) + (a1 == b1);
    if (out.end - out.begin != 4 - common) return false;
    plan.a0 = int32_t(a0);
    plan.a1 = int32_t(a1);
    plan.b0 = int32_t(b0);
    plan.b1 = int32_t(b1);
    return true;
}

__simt_callee__ inline Ccsrgeam2Coefficient Ccsrgeam2Sum(Ccsrgeam2Coefficient a, Ccsrgeam2Coefficient b)
{
    return {a.real + b.real, a.imag + b.imag};
}

__simt_callee__ inline void Ccsrgeam2WriteTwoEntryRow(const Ccsrgeam2TwoEntryRow &p,
    __gm__ const float *valA, __gm__ const float *valB, __gm__ int32_t *cols, __gm__ float *values,
    int32_t baseC, Ccsrgeam2Coefficient alpha, Ccsrgeam2Coefficient beta)
{
    const auto va0 = Ccsrgeam2Scale(alpha, valA, p.a), va1 = Ccsrgeam2Scale(alpha, valA, p.a + 1);
    const auto vb0 = Ccsrgeam2Scale(beta, valB, p.b), vb1 = Ccsrgeam2Scale(beta, valB, p.b + 1);

    // Rank each A coordinate among the distinct keys below it. Every A coordinate
    // writes once, including intersections; only B coordinates absent from A write.
    const int32_t ra0 = (p.b0 < p.a0) + (p.b1 < p.a0);
    const int32_t ra1 = 1 + (p.b0 < p.a1 && p.b0 != p.a0) + (p.b1 < p.a1 && p.b1 != p.a0);
    Ccsrgeam2WriteValue(cols, values, p.out + ra0, baseC + p.a0,
        p.a0 == p.b0 ? Ccsrgeam2Sum(va0, vb0) : p.a0 == p.b1 ? Ccsrgeam2Sum(va0, vb1) : va0);
    Ccsrgeam2WriteValue(cols, values, p.out + ra1, baseC + p.a1,
        p.a1 == p.b0 ? Ccsrgeam2Sum(va1, vb0) : p.a1 == p.b1 ? Ccsrgeam2Sum(va1, vb1) : va1);
    if (p.b0 != p.a0 && p.b0 != p.a1) {
        const int32_t rb0 = (p.a0 < p.b0) + (p.a1 < p.b0);
        Ccsrgeam2WriteValue(cols, values, p.out + rb0, baseC + p.b0, vb0);
    }
    if (p.b1 != p.a0 && p.b1 != p.a1) {
        const int32_t rb1 = 1 + (p.a0 < p.b1 && p.a0 != p.b0) + (p.a1 < p.b1 && p.a1 != p.b0);
        Ccsrgeam2WriteValue(cols, values, p.out + rb1, baseC + p.b1, vb1);
    }
}
#endif
