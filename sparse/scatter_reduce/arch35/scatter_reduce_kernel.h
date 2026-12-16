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
#include <acl/acl.h>

constexpr uint32_t kScatterReduceRank = 16;
constexpr uint32_t kScatterReduceThreads = 128;
constexpr uint32_t kScatterGatherThreads = 256;
constexpr uint32_t kScatterFastSumThreads = 512;
constexpr uint32_t kScatterColumnTile = 2;
constexpr uint32_t kScatterPartialColumns = 8;
constexpr uint32_t kScatterMaxLocalRowWidth = 8192;
constexpr uint32_t kScatterMaxLocalColumnHeight = 128;

enum class ScatterReduceType : uint32_t {
    Float32, Float16, BFloat16, Float64, UInt8, Int8, Int16, Int32, Int64, Bool, Complex64, Complex128,
};

struct ScatterReduceAxis {
    uint64_t selfSize;
    uint64_t indexSize;
    uint64_t selfStride;
    uint64_t outStride;
    uint64_t indexStride;
    uint64_t srcStride;
};

struct ScatterReduceTiling {
    uint64_t selfElements;
    uint64_t indexElements;
    uint32_t rank;
    uint32_t dim;
    uint32_t blocks;
    uint32_t indexInnerReciprocal;
    uint32_t selfInnerReciprocal;
    ScatterReduceType type;
    bool includeSelf;
    bool mean;
    uint16_t partials;
    ScatterReduceAxis axes[kScatterReduceRank];
};

aclError LaunchScatterReduce(const void* self, const void* index, const void* src, void* output,
                         const ScatterReduceTiling& tiling, void* stream);
aclError LaunchScatterReduceAtomic(const void* self, const void* index, const void* src, void* output,
                               const ScatterReduceTiling& tiling, void* workspace, void* stream);
aclError LaunchScatterReduceLocal(const void* self, const void* index, const void* src, void* output,
                             const ScatterReduceTiling& tiling, void* stream);
aclError LaunchScatterGather(const void* self, const void* index, void* output,
                         const ScatterReduceTiling& tiling, void* stream);
aclError LaunchScatterZero(const void* self, const void* index, void* output,
                       const ScatterReduceTiling& tiling, void* workspace, void* stream);
aclError LaunchScatterReduceBackward(const void* gradOutput, const void* index, void* gradSelf, void* gradSrc,
                                 const ScatterReduceTiling& tiling, void* stream);
aclError LaunchScatterSumDirect(const void* self, const void* index, const void* src, void* output,
                             const ScatterReduceTiling& tiling, void* stream);
aclError LaunchScatterSumPartials(const void* self, const void* index, const void* src, void* output, void* workspace,
                               const ScatterReduceTiling& tiling, void* stream);
