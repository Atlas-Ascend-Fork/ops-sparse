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


#ifndef CGTSV2_STRIDED_BATCH_KERNEL_H
#define CGTSV2_STRIDED_BATCH_KERNEL_H

#include <cstddef>
#include <cstdint>

#include "cann_ops_sparse.h"

inline constexpr int32_t CGTSV2_SHORT_ROWS = 128;
inline constexpr int32_t CGTSV2_MEDIUM_ROWS = 1024;
inline constexpr int32_t CGTSV2_LONG_ROWS = 4096;

// Each fused segment contributes two boundary equations in the unshared layout.
inline constexpr int32_t CGTSV2_FUSED_SEGMENT_ROWS = 8;
inline constexpr int32_t CGTSV2_FUSED_BOUNDARY_ROWS = 2 * (CGTSV2_MEDIUM_ROWS / CGTSV2_FUSED_SEGMENT_ROWS);
inline constexpr size_t CGTSV2_EQUATION_BYTES = 4 * sizeof(aclsparseComplex64);

inline constexpr uint32_t CGTSV2_SEGMENT_ROWS = 64;
inline constexpr uint32_t CGTSV2_SEGMENT_THREADS = 128;

struct Cgtsv2StridedBatchTilingData {
    int32_t rows;
    int32_t batches;
    int32_t stride;
    uint32_t blocks;
    uint32_t ubBytes;
    uint64_t slotBytes;
    uint32_t segments;
    uint32_t segmentBlocks;
    uint64_t planeBytes;
    bool pairSystems;
    bool fusedPairSystems;
};

aclsparseStatus_t LaunchCgtsv2StridedBatch(
    const aclsparseComplex64* dl,
    const aclsparseComplex64* d,
    const aclsparseComplex64* du,
    aclsparseComplex64* x,
    void* workspace,
    const Cgtsv2StridedBatchTilingData& tiling,
    aclrtStream stream
);

#endif
