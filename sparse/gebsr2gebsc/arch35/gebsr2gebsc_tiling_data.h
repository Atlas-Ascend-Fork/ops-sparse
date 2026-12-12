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

#ifndef GEBSR2GEBSC_TILING_DATA_H_
#define GEBSR2GEBSC_TILING_DATA_H_

#include <cstddef>
#include <cstdint>

constexpr uint32_t kGebsr2GebscThreadsPerBlock = 256;
constexpr uint32_t kGebsr2GebscWarpSize = 32;
constexpr uint32_t kGebsr2GebscWarpsPerBlock = kGebsr2GebscThreadsPerBlock / kGebsr2GebscWarpSize;
constexpr uint32_t kGebsr2GebscMaxCores = 60;
constexpr uint32_t kGebsr2GebscMaxRadixBins = 256;

constexpr int32_t kGebsr2GebscSymbolic = 0;
constexpr int32_t kGebsr2GebscNumeric = 1;

constexpr int32_t kGebsr2GebscBlockDirectCopy = 0;
constexpr int32_t kGebsr2GebscBlockTranspose = 1;

constexpr int32_t kGebsr2GebscDirRow = 0;
constexpr int32_t kGebsr2GebscDirColumn = 1;

struct Gebsr2GebscFusedTilingData {
    int32_t mb;
    int32_t nb;
    int32_t nnzb;
    int32_t idxBase;
    int32_t copyValues;    // 0 = SYMBOLIC, 1 = NUMERIC
    int32_t valSize;       // 1, 2, 4, 8 bytes
    int32_t rowBlockDimA;
    int32_t colBlockDimA;
    int32_t rowBlockDimC;
    int32_t colBlockDimC;
    int32_t copyMode;      // 0 = direct, 1 = transpose
    int32_t dirA;          // 0 = ROW, 1 = COLUMN
    int32_t radixBits;     // 8 (256 bins)
    int32_t numPasses;     // 1, 2, 3, or 4
    int32_t numBlocks;
    int32_t totalWarps;
    int32_t warpChunk;
    int32_t reserved;
    // Byte offsets inside pBuffer (all 256-byte aligned)
    int64_t offKeyA;
    int64_t offKeyB;
    int64_t offValA;
    int64_t offValB;
    int64_t offRowArr;
    int64_t offBlockHist;
    int64_t offWarpOff;
};

#endif  // GEBSR2GEBSC_TILING_DATA_H_
