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
 * \file cgtsv2_nopivot_tiling_data.h
 * \brief aclsparseCgtsv2_nopivot TilingData and workspace sizing (arch35 / Ascend 950).
 */

#ifndef CGTSV2_NOPIVOT_TILING_DATA_H_
#define CGTSV2_NOPIVOT_TILING_DATA_H_

#include <cstddef>
#include <cstdint>
#include <limits>

namespace cgtsv2_nopivot {

constexpr size_t kWorkspaceAlignment = 128U;
constexpr size_t kComplexBytes = 8U;
constexpr uint32_t kWarpSize = 32U;
constexpr uint32_t kPcr64Threads = 64U;
constexpr uint32_t kPcr128Threads = 128U;
constexpr uint32_t kPcr256Threads = 256U;
constexpr uint32_t kSubstruct128Parts = 128U;
constexpr uint32_t kSubstruct256Parts = 256U;
constexpr uint32_t kSubstruct512Parts = 512U;
constexpr uint32_t kLargeRhsThreads = 256U;

constexpr int32_t kMinRows = 3;
constexpr int32_t kWarpPcrMaxM = 32;
constexpr int32_t kUbPcr64MaxM = 64;
constexpr int32_t kUbPcr128MaxM = 128;
constexpr int32_t kUbPcr256MaxM = 256;
constexpr int32_t kSubstruct128MaxM = 511;
constexpr int32_t kSubstruct256MaxM = 1024;
constexpr int32_t kSubstruct512MaxM = 4096;

enum PathMode : uint32_t {
    PATH_WARP_PCR = 0U,          // m <= 32, nrhs <= aivCoreNum (pure register warp-shuffle PCR)
    PATH_SMALL_M_MANY_RHS = 1U,  // m <= 32, nrhs > aivCoreNum (UB A-factor + parallel RHS Thomas)
    PATH_UB_PCR_64 = 2U,         // 33 <= m <= 64 (in-UB PCR, 64 threads)
    PATH_UB_PCR_128 = 3U,        // 65 <= m <= 128 (in-UB PCR, 128 threads)
    PATH_UB_PCR_256 = 4U,        // 129 <= m <= 256 (in-UB PCR, 256 threads)
    PATH_SUBSTRUCT_128 = 5U,     // 257 <= m <= 511 (in-UB substructuring P=128 + in-UB PCR)
    PATH_SUBSTRUCT_256 = 6U,     // 512 <= m <= 1024 (in-UB substructuring P=256 + in-UB PCR)
    PATH_SUBSTRUCT_512 = 7U,     // 1025 <= m <= 4096 (in-UB substructuring P=512 + in-UB PCR)
    PATH_LARGE_M = 8U,           // m > 4096 (single-kernel fused A-factor + SyncAll + parallel RHS Thomas)
};

inline bool CheckedMultiply(size_t a, size_t b, size_t &out)
{
    if (b != 0U && a > std::numeric_limits<size_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool AlignUp128(size_t raw, size_t &aligned)
{
    const size_t mask = kWorkspaceAlignment - 1U;
    if (raw > std::numeric_limits<size_t>::max() - mask) {
        return false;
    }
    aligned = (raw + mask) & ~mask;
    return true;
}

/**
 * Exact workspace formula (independent of nrhs and matrix family):
 *   workspace_bytes(m, nrhs, ldb) = AlignUp128(16 * m)
 * Stores two complex64 vectors of length m (w[m] and d_prime[m]) for m > 4096;
 * for m <= 4096 all intermediate state resides in on-chip UB/registers.
 * Across the full acceptance domain (m <= 2^20, nrhs <= 2^20), max workspace is
 * 16,777,216 bytes (16 MiB), well within Ascend 950 L2 Cache (128 MiB).
 */
inline bool ComputeWorkspaceBytes(int m, int nrhs, int ldb, size_t &bytes)
{
    bytes = 0U;
    if (m < kMinRows || nrhs < 1 || ldb < m) {
        return false;
    }

    const size_t rows = static_cast<size_t>(m);
    const size_t cols = static_cast<size_t>(nrhs);
    const size_t ld = static_cast<size_t>(ldb);
    const size_t maxSpan = static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max());

    size_t coeffBytes = 0U;
    size_t bElems = 0U;
    size_t bBytes = 0U;
    if (!CheckedMultiply(rows, kComplexBytes, coeffBytes) ||
        !CheckedMultiply(ld, cols, bElems) ||
        !CheckedMultiply(bElems, kComplexBytes, bBytes) ||
        coeffBytes > maxSpan || bBytes > maxSpan) {
        return false;
    }

    size_t rawWs = 0U;
    size_t alignedWs = 0U;
    if (!CheckedMultiply(rows, 2U * kComplexBytes, rawWs) ||
        !AlignUp128(rawWs, alignedWs) ||
        alignedWs > maxSpan) {
        return false;
    }

    bytes = alignedWs;
    return true;
}

}  // namespace cgtsv2_nopivot

struct Cgtsv2NopivotTilingData {
    int32_t m;
    int32_t nrhs;
    int32_t ldb;
    uint32_t numBlocks;
    uint32_t pathMode;
    uint32_t reserved;
};

#endif  // CGTSV2_NOPIVOT_TILING_DATA_H_
