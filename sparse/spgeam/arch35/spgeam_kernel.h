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

constexpr uint32_t ROW_WIDTH_MASK = 0x3fffffffU;
constexpr uint32_t IRREGULAR_INPUT_WIDTHS = 0x80000000U;
constexpr uint32_t NOT_SINGLE_SUBSTITUTION = 0x40000000U;

// Trivially copyable launch arguments. Each address names caller-owned GM.
struct SpGeamArgs {
    uint64_t rowA;
    uint64_t colA;
    uint64_t valA;
    uint64_t rowB;
    uint64_t colB;
    uint64_t valB;
    uint64_t rowC;
    uint64_t colC;
    uint64_t valC;
    uint64_t workspace;
    uint64_t rows;
    uint64_t rowScale;
    uint32_t outputSize;
    uint32_t lanesPerRow;
    uint32_t laneShift;
    uint32_t inputShift;
    uint32_t uniformWidth;
    uint32_t widthA;
    uint32_t widthB;
    uint32_t groups;
    int32_t base;
    bool index64;
    bool complex;
    bool activeA;
    bool activeB;
    bool packedTotals;
    bool regularInputs;
    bool tryUniformOffsets;
    bool certifyBlockTotals;
    float alphaReal;
    float alphaImag;
    float betaReal;
    float betaImag;
};

enum class SpGeamPhase {
    COUNT,
    SCAN,
    OFFSETS,
    COMPUTE,
    COUNT_SCAN,
    COMPUTE_WARP,
    COMPUTE_FLAT,
    COMPUTE_GROUPED,
    COUNT_SCAN_SHORT,
    COUNT_SCAN_SHIFTED
};

bool SpGeamLaunch(SpGeamPhase phase, const SpGeamArgs &args, void *stream);
