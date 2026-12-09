/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_SPARSE_SPMV_ARCH35_KERNEL_H_
#define OPS_SPARSE_SPMV_ARCH35_KERNEL_H_

#include "spmv_tiling_data.h"

extern "C" void spmv_arch35_kernel_do(
    GM_ADDR rowPtr, GM_ADDR colInd, GM_ADDR values, GM_ADDR x, GM_ADDR y,
    GM_ADDR workspace, const SpmvArch35TilingData &tiling,
    uint32_t blockDim, void *stream);

extern "C" void spmv_arch35_preprocess_kernel_do(
    GM_ADDR rowPtr, GM_ADDR workspace, uint32_t rows, int32_t indexBase,
    int64_t rowOffsetsStride, uint32_t blockDim, void *stream);

#endif  // OPS_SPARSE_SPMV_ARCH35_KERNEL_H_
