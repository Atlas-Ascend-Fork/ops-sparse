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

#ifndef NNZ_TILING_DATA_H_
#define NNZ_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t kNnzThreadsPerBlock = 64;
constexpr uint32_t kCnnzThreadsPerBlock = 256;
constexpr uint32_t kCnnzWarpSize = 32;
constexpr uint32_t kCnnzMaxWarpsPerBlock = kCnnzThreadsPerBlock / kCnnzWarpSize;

constexpr int32_t kCnnzModeRowDirect = 0;
constexpr int32_t kCnnzModeRowSplit = 1;
constexpr int32_t kCnnzModeColWarp = 2;
constexpr int32_t kCnnzModeColBlock = 3;

struct NnzTilingData {
    int32_t lda;
    int32_t dirA;
    int32_t totalUnits;
    int32_t unitSize;
};

struct CnnzTilingData {
    int32_t m;
    int32_t n;
    int32_t lda;
    int32_t mode;
    int32_t numBlocks;
    int32_t useAtomicFallback;
};

#endif // NNZ_TILING_DATA_H_
