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

#ifndef CSR2GEBSR_TILING_DATA_H_
#define CSR2GEBSR_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t kCsr2gebsrThreadsPerBlock = 256;
constexpr uint32_t kCsr2gebsrWarpSize = 32;
constexpr int32_t kCsr2gebsrMaxMergeR = 32;
constexpr uint32_t kCsr2gebsrMaxCores = 64;
constexpr size_t kCsr2gebsrSmallWsBytes = 512;  // [0..255]: nnzbDev, [256..511]: segSum[64]
constexpr size_t kCsr2gebsrMaxFallbackMarkerBytes = 64U * 1024U * 1024U;

constexpr int32_t kCsr2gebsrPathEmpty = 0;
constexpr int32_t kCsr2gebsrPath1x1 = 1;
constexpr int32_t kCsr2gebsrPathMerge = 2;
constexpr int32_t kCsr2gebsrPathFallback = 3;

struct Csr2gebsrNnzTilingData {
    int32_t m;
    int32_t n;
    int32_t mb;
    int32_t nb;
    int32_t rowBlockDim;
    int32_t colBlockDim;
    int32_t colShift;      // >= 0 if colBlockDim is power of 2, else -1
    int32_t baseA;
    int32_t baseC;
    int32_t pathMode;
    int32_t numBlocks;
    int32_t blockRowsPerCore;
};

struct Csr2gebsrConvertTilingData {
    int32_t m;
    int32_t n;
    int32_t mb;
    int32_t nb;
    int32_t rowBlockDim;
    int32_t colBlockDim;
    int32_t colShift;      // >= 0 if colBlockDim is power of 2, else -1
    int32_t baseA;
    int32_t baseC;
    int32_t dir;           // 0 = ROW, 1 = COLUMN
    int32_t valSize;       // 2, 4, or 8 bytes
    int32_t pathMode;
    int32_t numBlocks;
    int32_t reserved;
};

#endif  // CSR2GEBSR_TILING_DATA_H_
