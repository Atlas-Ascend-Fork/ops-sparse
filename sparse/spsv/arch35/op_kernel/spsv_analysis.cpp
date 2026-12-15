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

#include "analysis/spsv_analysis_impl.h"
#include "analysis/spsv_analysis_entry.h"

void spsv_analysis_kernel_do(
    GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values, GM_ADDR workspace,
    uint32_t numBlocks, const SpsvTilingData &tiling, void *stream)
{
    spsv_analysis_kernel<<<numBlocks, nullptr, stream>>>(
        rowPtr, colInd, values, workspace, tiling);
}

void spsv_analysis_complex_kernel_do(
    GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values, GM_ADDR workspace,
    const SpsvTilingData &tiling, void *stream)
{
    spsv_analysis_complex_kernel<<<1, nullptr, stream>>>(
        rowPtr, colInd, values, workspace, tiling);
}

void spsv_analysis_serial_kernel_do(
    GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values, GM_ADDR workspace,
    const SpsvTilingData &tiling, void *stream)
{
    // One AIV block runs serial analysis on SIMT thread 0.
    spsv_analysis_serial_kernel<<<1, nullptr, stream>>>(
        rowPtr, colInd, values, workspace, tiling);
}

void spsv_analysis_parallel_kernel_do(
    GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR workspace,
    uint32_t numBlocks, const SpsvTilingData &tiling, void *stream)
{
    spsv_analysis_parallel_kernel<<<numBlocks, nullptr, stream>>>(
        rowPtr, colInd, workspace, tiling);
}

void spsv_analysis_final_kernel_do(
    GM_ADDR workspace, const SpsvTilingData &tiling, void *stream)
{
    // Finalize the schedule on SIMT thread 0 of one AIV block.
    spsv_analysis_final_kernel<<<1, nullptr, stream>>>(workspace, tiling);
}
