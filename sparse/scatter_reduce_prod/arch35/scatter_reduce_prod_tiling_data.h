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

namespace scatter_reduce_prod {

constexpr int32_t kMaxTensorDims = 8;
constexpr int32_t kMaxSliceDims = 7;

// SIMT block parameters on Ascend 950 (dav-3510).
constexpr uint32_t kMaxThreadsPerBlock = 512U;
constexpr uint32_t kWarpSize = 32U;
constexpr uint32_t kMaxSplitKChunks = 56U;

// UB budget per AIV core after reserving SIMT DCache (40 KiB) + safety headroom.
constexpr uint64_t kSimtDcacheReserveBytes = 57344ULL;  // 56 KiB reserve
constexpr uint64_t kMaxUbAllocBytes = 196608ULL;        // 192 KiB cap

// Workspace caps: strictly well below min(112 MiB, device L2).
constexpr uint64_t kSplitKWorkspaceCapBytes = 36ULL * 1024ULL * 1024ULL;
constexpr uint64_t kPrefixFp32WorkspaceCapBytes = 32ULL * 1024ULL * 1024ULL;
constexpr uint64_t kWorkspaceAlignBytes = 256ULL;

enum DtypeCode : int32_t {
    kDtypeFp32 = 0,
    kDtypeBf16 = 1,
    kDtypeFp16 = 2,
    kDtypeFp64 = 3,
    kDtypeUint8 = 4,
    kDtypeInt8 = 5,
    kDtypeInt16 = 6,
    kDtypeInt32 = 7,
    kDtypeInt64 = 8,
};

enum PathKind : int32_t {
    kPathEmptyOrZeroDim = 0,
    kPathUbDirect = 1,
    kPathSplitK = 2,
    kPathGmStreaming = 3,
    kPathBlockSliceContigK = 4,
};

struct ScatterReduceProdTilingData {
    int32_t dtypeCode;
    int32_t pathKind;
    int32_t ndim;
    int32_t sliceRank;

    int32_t includeSelf;
    int32_t isInplace;
    int32_t partialIndex;
    int32_t needGradSelf;

    int32_t needGradSrc;
    int32_t useFp32PrefixWs;
    int32_t useUbInSplitK;
    int32_t reserved0;

    int64_t selfDimSize;   // M = self.size(axis)
    int64_t idxDimSize;    // K = index.size(axis)
    int64_t selfSlices;    // prod_{d != axis} self.size(d)
    int64_t idxSlices;     // prod_{d != axis} index.size(d)
    int64_t selfNumel;
    int64_t idxNumel;

    int64_t selfDimStride;
    int64_t srcDimStride;
    int64_t idxDimStride;
    int64_t outDimStride;
    int64_t gradOutDimStride;
    int64_t gradSelfDimStride;
    int64_t gradSrcDimStride;

    int64_t selfSliceDims[kMaxSliceDims];
    int64_t idxSliceDims[kMaxSliceDims];
    int64_t selfSliceStrides[kMaxSliceDims];
    int64_t srcSliceStrides[kMaxSliceDims];
    int64_t idxSliceStrides[kMaxSliceDims];
    int64_t outSliceStrides[kMaxSliceDims];
    int64_t gradOutSliceStrides[kMaxSliceDims];
    int64_t gradSelfSliceStrides[kMaxSliceDims];
    int64_t gradSrcSliceStrides[kMaxSliceDims];

    uint32_t numBlocks;
    uint32_t threadsPerBlock;
    uint32_t ubAllocBytes;
    uint32_t ubBucketStride;  // per-thread aligned bucket count in UB

    uint32_t splitKChunks;
    uint32_t splitKSliceGroups;
    uint32_t mergeNumBlocks;
    uint32_t mergeThreadsPerBlock;

    // Byte offsets inside workspace buffer.
    uint64_t wsChunkProdOffset;
    uint64_t wsChunkSuffOffset;
    uint64_t wsChunkHitOffset;
    uint64_t wsPrefixOffset;
    uint64_t wsGmAccOffset;
    uint64_t wsGmHitOffset;
    uint64_t totalWorkspaceBytes;
};

}  // namespace scatter_reduce_prod
