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

#ifndef AXPYI_TILING_DATA_H_
#define AXPYI_TILING_DATA_H_

#include <stdint.h>

#ifndef __gm__
#define __gm__
#endif

//! (value, index) pairs handled by one UB tile.
//!
//! 1024 entries cost at most 84 KB of UB in the two-byte in-place path
//! (value 4 KB, index 8 KB, gather 32 KB, store 32 KB) and 44-52 KB in the
//! fp32 atomic path (value 4 KB, index 8 KB, stage 32 KB, plus a sparse input
//! buffer for the mixed 2-byte x path), all below the 192 KB unified buffer of
//! Atlas A2/A3.
constexpr uint32_t AXPYI_TILE_LENGTH = 1024;

//! Per-core quota used to choose the grid: a scatter costs one MTE3 issue per
//! element (~30 ns), so handing a core 250 entries adds ~7.5 us to the launch
//! floor. Keeping the quota small spreads tiny workloads across cores.
constexpr uint32_t AXPYI_MIN_NNZ_PER_CORE = 32;

//! Bytes per staging slot. The UB source address of DataCopyPad must be 32B
//! aligned, so one scattered element is staged in its own 32B slot.
constexpr uint32_t AXPYI_SLOT_BYTES = 32;

//! Value type codes shared with the kernel dispatcher.
constexpr int32_t AXPYI_VAL_FP32 = 0;
constexpr int32_t AXPYI_VAL_FP16 = 1;
constexpr int32_t AXPYI_VAL_BF16 = 2;

//! Device/host shared inline specifier: kernels need __aicore__, host builds use inline.
#ifdef AXPYI_DEVICE_TU
#define AXPYI_SHARED_INLINE __aicore__ inline
#else
#define AXPYI_SHARED_INLINE inline
#endif

//! \brief Split nnz entries across at most coreNum cores. Returns the block
//! count and writes the per-core quota. All arithmetic stays in 64-bit so
//! nnz = UINT32_MAX cannot wrap.
AXPYI_SHARED_INLINE uint32_t AxpyiSplit(uint32_t nnz, uint32_t coreNum, uint32_t &nnzPerCore)
{
    const uint64_t minPerCore = AXPYI_MIN_NNZ_PER_CORE;
    uint64_t blocks = (static_cast<uint64_t>(nnz) + minPerCore - 1u) / minPerCore;
    if (blocks > coreNum) {
        blocks = coreNum;
    }
    if (blocks == 0) {
        blocks = 1;
    }
    nnzPerCore = static_cast<uint32_t>((static_cast<uint64_t>(nnz) + blocks - 1u) / blocks);
    return static_cast<uint32_t>(blocks);
}

//! \brief This core's entry range [start, end) in 64-bit. Returns false when
//! the core is idle. Shared by the kernel and the host-side boundary tests so
//! nnz near UINT32_MAX is covered by both.
AXPYI_SHARED_INLINE bool AxpyiCoreRange(uint32_t nnz, uint32_t nnzPerCore, uint32_t blockIdx,
    uint64_t &start, uint64_t &end)
{
    start = static_cast<uint64_t>(blockIdx) * static_cast<uint64_t>(nnzPerCore);
    if (start >= static_cast<uint64_t>(nnz)) {
        return false;
    }
    end = start + static_cast<uint64_t>(nnzPerCore);
    if (end > static_cast<uint64_t>(nnz)) {
        end = static_cast<uint64_t>(nnz);
    }
    return true;
}

#undef AXPYI_SHARED_INLINE

//! Tiling data passed directly as a kernel parameter (no device buffer, no workspace).
struct AxpyiTilingData {
    uint32_t nnz;            // number of stored entries
    uint64_t yLen;           // dense vector length (elements), for GlobalTensor bound
    uint32_t nnzPerCore;     // entries per active core
    int32_t idxBaseOffset;   // 0 for ZERO-based indices, 1 for ONE-based
    float alpha;             // scalar multiplier, already in FP32
    int32_t xValType;        // AXPYI_VAL_FP32 / FP16 / BF16 (element type of x_val)
    int32_t yIsFp32;         // 1 when vecY is FP32 (including mixed 2-byte x -> fp32 y)
    int32_t idxIs64;         // 0 for int32 indices, 1 for int64 indices
};

#endif // AXPYI_TILING_DATA_H_
