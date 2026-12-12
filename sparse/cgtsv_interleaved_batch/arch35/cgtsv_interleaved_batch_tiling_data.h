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
 * \file cgtsv_interleaved_batch_tiling_data.h
 * \brief aclsparseCgtsvInterleavedBatch TilingData 结构体定义（Host / Kernel 共用）。
 */

#ifndef CGTSV_INTERLEAVED_BATCH_TILING_DATA_H_
#define CGTSV_INTERLEAVED_BATCH_TILING_DATA_H_

#include <cstdint>

// One in-flight system per active thread; a thread reuses its scratch slot for
// every system it visits (batch index = rank + k * activeThreads).
struct CgtsvInterleavedBatchTilingData {
    int32_t algo;         // 0: Thomas, 1: LU with partial pivoting, 2: QR (Givens)
    int32_t m;            // system order, >= 1
    int32_t batchCount;   // number of systems, >= 1
    int32_t activeThreads; // GM path: systems in flight = number of scratch slots
    uint32_t blocks;      // grid size
    uint32_t threads;     // VF threads per block (multiple of 32 on the GM path)
    // Appended fields: the UB-resident path (whole systems staged in a 120 KB on-chip arena).
    int32_t resident;         // 1: UB-resident path, 0: GM path
    int32_t systemsPerBlock;  // UB path: systems per block == block width (power of two, <= 64)
    int32_t groups;           // UB path: number of system groups = ceil(batchCount / systemsPerBlock)
};

#endif // CGTSV_INTERLEAVED_BATCH_TILING_DATA_H_
