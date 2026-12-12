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

#ifndef SHARED_SPSV_WORKSPACE_LAYOUT_H_
#define SHARED_SPSV_WORKSPACE_LAYOUT_H_

#include <cstddef>
#include <cstdint>
#include "spsv_tiling_data.h"

// Single source of truth for workspace layout. Returned struct carries all
// sub-allocation offsets plus the total size, so callers no longer need to
// pass 12 out-parameters.
struct WorkspaceOffsets {
    int64_t diagPtrOffset{-1};
    int64_t levelPtrOffset{-1};
    int64_t levelRowOffset{-1};
    int64_t validCountOffset{-1};
    int64_t csrRowPtrOffset{-1};
    int64_t csrColIndOffset{-1};
    int64_t csrValuesOffset{-1};
    int64_t permOffset{-1};
    int64_t transRowPtrOffset{-1};
    int64_t transColIndOffset{-1};
    int64_t transValuesOffset{-1};
    int64_t transPermOffset{-1};
    int64_t yWideOffset{-1};
    uint32_t transposePlanUnits{0};
    size_t totalSize{0};
};

constexpr int32_t kSpsvTransposeMinRows = 1024;
constexpr int32_t kSpsvTransposeMaxRows = 16384;
constexpr int32_t kSpsvTransposeMaxProducers = 32;
constexpr int32_t kSpsvTransposeMaxLevels = 30;
constexpr int32_t kSpsvTransposeMaxRowEntries = 32;
constexpr uint32_t kSpsvTransposeThreads = 128;
constexpr uint32_t kSpsvTransposeMaxBlocks = 32;
constexpr uint32_t kSpsvTransposePlanUnitBytes = 64;

#if defined(__CCE__)
__host__ __aicore__
#endif
inline constexpr int64_t SpsvTransposePlanOffset(uint32_t units)
{
    return units == 0 ? -1 : static_cast<int64_t>(units) * kSpsvTransposePlanUnitBytes;
}

// One producer list in dependency order, followed by one membership byte
// per row. The solve writes a fresh alpha snapshot and rejection word.
struct SpsvTransposePlan {
    uint32_t rejected;
    float alpha;
    int32_t rows[kSpsvTransposeMaxProducers];
};

// FP32 solve arena at yWideOffset. The prefix holds the saved RHS for the
// generic in-place solve or the private candidate for the transpose solve.
// All offsets below count 32-bit words, so state/scale/residue need no padding.
// The uint16_t digit arrays follow those words and include every batched
// numerator plus the shared modulus and denominator used by exact recovery.
struct SpsvRealWorkspaceGeometry {
    uint64_t rows;
    uint64_t rationalDigits{(static_cast<uint64_t>(kSpsvRationalBitsPerRow) * rows + 527U) / 16U};
    uint64_t stateWord{rows};
    uint64_t scaleWord{3U * rows};
    uint64_t residueWord{4U * rows};
    uint64_t digitWord{5U * rows};
    uint64_t arenaBytes{digitWord * sizeof(float) +
                        static_cast<uint64_t>(kSpsvRationalTargetBatch + 2) * rationalDigits * sizeof(uint16_t)};
};

// Aggregate initialization evaluates these formulas in either host, scalar
// device or SIMT code without a cross-execution-mode helper call. Byte capacity
// retains the half-float tail before host alignment; arenaWords floors it only
// for certificate word-capacity comparisons, exactly as the prior formulas did.
struct SpsvComplexWorkspaceGeometry {
    uint64_t rows;
    uint64_t rationalDigits{(2U * static_cast<uint64_t>(kSpsvRationalBitsPerRow) * rows + 527U) / 16U};
    uint64_t arenaBytes{27U * rows * sizeof(float) +
                        static_cast<uint64_t>(kSpsvRationalTargetBatch + 3) * rationalDigits * sizeof(uint16_t)};
    uint64_t arenaWords{arenaBytes / sizeof(float)};
    uint64_t rowPrepWord{6U * rows};
    uint64_t riskWord{24U * rows};
    uint64_t digitWord{27U * rows};
    uint64_t binary64FactorWord{24U * rows};
    uint64_t binary64FlagWord{34U * rows};
    uint64_t binary64SavedWord{36U * rows};
};

#endif // SHARED_SPSV_WORKSPACE_LAYOUT_H_
