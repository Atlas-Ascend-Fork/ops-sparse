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


/*!
 * \file cgpsv_interleaved_batch_tiling_data.h
 * \brief aclsparseCgpsvInterleavedBatch TilingData (Host / Kernel shared).
 *        SIMT model: matrix order, batch tile and workspace band stride.
 */

#ifndef CGPSV_INTERLEAVED_BATCH_TILING_DATA_H_
#define CGPSV_INTERLEAVED_BATCH_TILING_DATA_H_

#include <cstdint>

struct CgpsvInterleavedBatchTilingData {
    int32_t m;
    int32_t batchCount;  // batches handled by this launch
    int32_t rowStride;   // total batchCount: element (i, b) lives at i * rowStride + b
    int32_t batchBase;   // first batch index handled by this launch
    int64_t wsStride;    // complex64 elements per R band in the workspace
};

#endif // CGPSV_INTERLEAVED_BATCH_TILING_DATA_H_
