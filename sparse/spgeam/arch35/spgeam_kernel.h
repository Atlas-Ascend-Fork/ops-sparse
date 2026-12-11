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

#pragma once
#include <cstdint>

constexpr uint32_t kRowWidthMask = 0x3fffffffU;
constexpr uint32_t kIrregularInputWidths = 0x80000000U;
constexpr uint32_t kNotSingleSubstitution = 0x40000000U;

// Trivially copyable launch arguments. Each address names caller-owned GM.
struct SpGeamArgs {
    uint64_t rowA, colA, valA, rowB, colB, valB, rowC, colC, valC, workspace;
    uint64_t rows, rowScale;
    uint32_t outputSize, lanesPerRow, laneShift, inputShift, uniformWidth, widthA, widthB;
    uint32_t groups;
    int32_t base;
    bool index64, complex, activeA, activeB, packedTotals, regularInputs, tryUniformOffsets, certifyBlockTotals;
    float ar, ai, br, bi;
};

enum class SpGeamPhase {
    Count,
    Scan,
    Offsets,
    Compute,
    CountScan,
    ComputeWarp,
    ComputeFlat,
    ComputeGrouped,
    CountScanShort,
    CountScanShifted
};

void SpGeamLaunch(SpGeamPhase phase, const SpGeamArgs &args, void *stream);
