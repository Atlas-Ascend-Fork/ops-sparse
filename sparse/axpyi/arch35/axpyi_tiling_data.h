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
 * \file axpyi_tiling_data.h
 * \brief aclsparseAxpyi TilingData 结构体定义（arch35，Host / Kernel 共用）。
 */

#ifndef AXPYI_TILING_DATA_H_
#define AXPYI_TILING_DATA_H_

#include <cstdint>

//! SIMT threads per block (matches the acceptance kernel: 256 threads).
constexpr uint32_t kAxpyiThreadsPerBlock = 256u;

//! Per-core quota used to choose the grid, matching the arch22 policy.
constexpr uint32_t kAxpyiMinNnzPerCore = 32u;

//! Value type codes shared with arch22.
constexpr int32_t AXPYI_VAL_FP32 = 0;
constexpr int32_t AXPYI_VAL_FP16 = 1;
constexpr int32_t AXPYI_VAL_BF16 = 2;

//! Device/host shared inline specifier: SIMT callees need __simt_callee__,
//! host builds use plain inline.
#ifdef AXPYI_DEVICE_TU
#define AXPYI_SHARED_INLINE __simt_callee__ inline
#else
#define AXPYI_SHARED_INLINE inline
#endif

//! \brief First entry handled by a grid-stride thread, in 64-bit.
//! Shared by the SIMT kernel and the host-side boundary tests so nnz near
//! UINT32_MAX can wrap neither the start index nor the loop counter.
AXPYI_SHARED_INLINE uint64_t AxpyiThreadStart(uint32_t blockIdx, uint32_t blockDim,
    uint32_t threadIdx)
{
    return static_cast<uint64_t>(blockIdx) * static_cast<uint64_t>(blockDim) + threadIdx;
}

//! \brief Grid-stride loop step, in 64-bit.
AXPYI_SHARED_INLINE uint64_t AxpyiGridStride(uint32_t gridDim, uint32_t blockDim)
{
    return static_cast<uint64_t>(gridDim) * static_cast<uint64_t>(blockDim);
}

#undef AXPYI_SHARED_INLINE

struct AxpyiTilingData {
    uint64_t nnz;            ///< number of stored entries
    uint64_t yLen;           ///< dense vector length (elements)
    float alpha;             ///< scalar multiplier, already FP32
    int32_t idxBase;         ///< index base offset: 0 = ZERO_BASE, 1 = ONE_BASE
    int32_t idxIs64;         ///< 0 = int32 indices, 1 = int64 indices
    int32_t xValType;        ///< AXPYI_VAL_FP32 / FP16 / BF16
    int32_t yValType;        ///< AXPYI_VAL_FP32 / FP16 / BF16 (may be FP32 for mixed mode)
    uint32_t numBlocks;      ///< gridDim (Host fills it, kernel_do uses it)
};

#endif  // AXPYI_TILING_DATA_H_
