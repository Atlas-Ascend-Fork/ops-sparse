/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "spsv_kernel.h"
#define SPSV_COMPLEX_NOINLINE __attribute__((noinline))
#include "spsv_solve.h"

using namespace AscendC;
using namespace spsv_a2;

extern "C" __global__ __aicore__ void spsv_a2_solve_complex_kernel(GM_ADDR x,
    GM_ADDR y, GM_ADDR workspace, SpsvA2Tiling tiling)
{
    TPipe pipe;
    RunSolve<2>(pipe, x, y, workspace, tiling);
}

void SpsvA2SolveComplex(void *x, void *y, void *workspace,
    const SpsvA2Tiling &tiling, void *stream)
{
    if (!tiling.diagonalMatrix && tiling.m > spsv_a2_ub::kCompactCapacity / 2) {
        SpsvA2SolveComplexGeneral(x, y, workspace, tiling, stream);
        return;
    }
    spsv_a2_solve_complex_kernel<<<tiling.blocks, nullptr, stream>>>((GM_ADDR)x,
        (GM_ADDR)y, (GM_ADDR)workspace, tiling);
}
