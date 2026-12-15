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
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "spsv_kernel.h"
#include "spsv_solve_dependencies.h"
#include "validation/spsv_complex_row.h"
#include "validation/spsv_complex_preparation.h"
#include "solve/spsv_complex_fast_row.h"
#include "solve/spsv_complex_levels.h"
#include "dispatch/spsv_schedule_dispatch.h"
#include "dispatch/spsv_solve_entry.h"

#include "common/spsv_primary_status.h"

// Separate resource allocation: adding an FP32 error certificate must not
// raise the register/spill requirements of the ordinary complex64 solve.
extern "C" __schedmode__(1) __global__ __aicore__ void spsv_solve_complex_kernel(
    GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values,
    GM_ADDR vecX, GM_ADDR vecY, GM_ADDR workspace,
    const SpsvTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (SpsvUseEarlyComplexBinary64Primary(tiling) && SpsvBinary64PrimaryCompleted(workspace, tiling.m)) {
        return;
    }
    if (tiling.m >= 1024 && AscendC::GetBlockIdx() == 0) {
        ((__gm__ SpsvTilingData*)workspace)->primaryStatus = 0;
        AscendC::GlobalTensor<uint8_t> state;
        state.SetGlobalBuffer(workspace);
        AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(state);
    }
    SpsvSolveComplexEntry(rowPtr, colInd, values, vecX, vecY, workspace, tiling);
}

void spsv_solve_complex_kernel_do(
    GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values, GM_ADDR vecX, GM_ADDR vecY, GM_ADDR workspace,
    uint32_t numBlocks, const SpsvTilingData& tiling, void* stream)
{
    spsv_solve_complex_kernel<<<numBlocks, nullptr, stream>>>(rowPtr, colInd, values, vecX, vecY, workspace, tiling);
}
