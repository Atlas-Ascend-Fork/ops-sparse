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

#ifndef SPVV_ARCH35_KERNEL_H
#define SPVV_ARCH35_KERNEL_H

#include <cstdint>
#include <acl/acl.h>
#include "cann_ops_sparse.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t *
#endif

// A wide SIMT block reduces moderate vectors without rounding separate core sums.
inline constexpr uint64_t kSpvvSingleCoreLimit = 8192;
constexpr uint32_t kSpvvMaxFusedBlocks = 64;
constexpr uint32_t kSpvvEpochShift = 7;
constexpr uint64_t kSpvvBlockCountMask = (uint64_t{1} << kSpvvEpochShift) - 1;
static_assert(kSpvvMaxFusedBlocks <= kSpvvBlockCountMask, "Fused block count must fit in the task encoding");
// Four float2 slots give each producer a 32-byte record with room for both complex components.
constexpr uint32_t kSpvvPairsPerBlock = 4;

struct SpvvArch35Tiling {
    uint64_t nnz;
    uint64_t denseSize;
    uint64_t nnzPerCore;
    uint32_t indexBase;
    uint32_t conjugate;
    GM_ADDR partials;
    // Host shifts the epoch left; the kernel adds its block count in the low bits.
    uint64_t epochPrefix;
    bool batch;
};

void LaunchSpvvArch35(GM_ADDR indices, GM_ADDR values, GM_ADDR dense, GM_ADDR result, SpvvArch35Tiling tiling,
    uint32_t blocks, aclDataType valueType, aclsparseIndexType_t indexType, aclrtStream stream, bool fusedZero);

#endif
