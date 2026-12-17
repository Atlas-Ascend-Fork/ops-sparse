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
 * \file scatter_reduce_tiling_data.h
 * \brief aclSparseScatterReduce_{amax,amin} TilingData 与路径枚举（Host / Kernel 共用）。
 */

#pragma once

#include <cstdint>

constexpr int32_t kScatterReduceMaxRank = 16;
constexpr uint32_t kScatterReduceUbMaxSelfDim = 8192U;
constexpr uint32_t kScatterReduceUbHitWords = (kScatterReduceUbMaxSelfDim + 31U) / 32U;
constexpr uint32_t kScatterReduceUb2DTileC = 16U;
constexpr uint32_t kScatterReduceUb2DMaxSelfDim = 512U;
constexpr uint32_t kScatterReduceUb2DHitWords = (kScatterReduceUb2DMaxSelfDim + 31U) / 32U;
constexpr uint32_t kScatterReduceBwdHotSlots = 1024U;
constexpr uint32_t kScatterReduceMaxThreads = 512U;

enum ScatterReduceOp : int32_t {
    SCATTER_REDUCE_AMAX = 0,
    SCATTER_REDUCE_AMIN = 1,
};

enum ScatterReduceValType : int32_t {
    SR_VAL_FP32 = 0,
    SR_VAL_BF16 = 1,
    SR_VAL_FP16 = 2,
    SR_VAL_FP64 = 3,
    SR_VAL_INT8 = 4,
    SR_VAL_UINT8 = 5,
    SR_VAL_INT16 = 6,
    SR_VAL_INT32 = 7,
    SR_VAL_INT64 = 8,
    SR_VAL_BOOL = 9,
};

enum ScatterReduceIdxType : int32_t {
    SR_IDX_I64 = 0,
    SR_IDX_I32 = 1,
};

enum ScatterReducePath : int32_t {
    SR_PATH_COPY_ONLY_3D = 1,
    SR_PATH_COPY_ONLY_ND = 2,
    SR_PATH_UB_3D = 3,
    SR_PATH_GM_3D = 4,
    SR_PATH_GM_ND = 5,
    SR_PATH_UB_2D_COALESCED = 6,
};

struct ScatterReduceTilingData {
    int32_t reduceOp;
    int32_t valType;
    int32_t idxType;
    int32_t includeSelf;
    int32_t isInplace;
    int32_t pathMode;
    uint32_t numBlocks;
    uint32_t threadsPerBlock;

    // 3-D folded geometry: (outerSize, dimSize, innerSize)
    int64_t outerSize;
    int64_t innerSize;
    int64_t selfDim;
    int64_t idxDim;
    int64_t selfNumel;
    int64_t idxNumel;

    int64_t selfOuterStride;
    int64_t selfDimStride;
    int64_t selfInnerStride;

    int64_t outOuterStride;
    int64_t outDimStride;
    int64_t outInnerStride;

    int64_t srcOuterStride;
    int64_t srcDimStride;
    int64_t srcInnerStride;

    int64_t idxOuterStride;
    int64_t idxDimStride;
    int64_t idxInnerStride;

    // General N-D metadata (rank <= 16, fixed dimension metadata, not per-core arrays)
    int32_t ndim;
    int32_t dim;
    int64_t selfShape[kScatterReduceMaxRank];
    int64_t selfStride[kScatterReduceMaxRank];
    int64_t outStride[kScatterReduceMaxRank];
    int64_t idxShape[kScatterReduceMaxRank];
    int64_t idxStride[kScatterReduceMaxRank];
    int64_t srcStride[kScatterReduceMaxRank];
};

struct ScatterReduceBwdTilingData {
    int32_t reduceOp;
    int32_t valType;
    int32_t idxType;
    int32_t includeSelf;
    int32_t needGradSelf;
    int32_t needGradSrc;
    int32_t pathMode; // 1: UB 3D, 2: GM 3D, 3: GM ND
    uint32_t numBlocks;
    uint32_t threadsPerBlock;

    int64_t outerSize;
    int64_t innerSize;
    int64_t selfDim;
    int64_t idxDim;
    int64_t selfNumel;
    int64_t idxNumel;

    int64_t gradOutOuterStride;
    int64_t gradOutDimStride;
    int64_t gradOutInnerStride;

    int64_t selfOuterStride;
    int64_t selfDimStride;
    int64_t selfInnerStride;

    int64_t gradSelfOuterStride;
    int64_t gradSelfDimStride;
    int64_t gradSelfInnerStride;

    int64_t outOuterStride;
    int64_t outDimStride;
    int64_t outInnerStride;

    int64_t gradSrcOuterStride;
    int64_t gradSrcDimStride;
    int64_t gradSrcInnerStride;

    int64_t srcOuterStride;
    int64_t srcDimStride;
    int64_t srcInnerStride;

    int64_t idxOuterStride;
    int64_t idxDimStride;
    int64_t idxInnerStride;

    // General N-D metadata
    int32_t ndim;
    int32_t dim;
    int64_t selfShape[kScatterReduceMaxRank];
    int64_t gradOutStride[kScatterReduceMaxRank];
    int64_t selfStride[kScatterReduceMaxRank];
    int64_t outStride[kScatterReduceMaxRank];
    int64_t idxShape[kScatterReduceMaxRank];
    int64_t idxStride[kScatterReduceMaxRank];
    int64_t srcStride[kScatterReduceMaxRank];
    int64_t gradSelfStride[kScatterReduceMaxRank];
    int64_t gradSrcStride[kScatterReduceMaxRank];
};
