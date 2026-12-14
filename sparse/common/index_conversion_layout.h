// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

#ifndef OPS_SPARSE_INDEX_CONVERSION_LAYOUT_H
#define OPS_SPARSE_INDEX_CONVERSION_LAYOUT_H

#include <cstdint>

namespace index_conversion {
constexpr uint32_t kThreads = 256;
constexpr uint32_t kFastCooThreads = 128;
constexpr uint32_t kLargeCooThreads = 640;
constexpr int32_t kCooWarpSearchRows = 8192;

struct CooTiling {
    int64_t rows;
    int64_t nnz;
    int64_t rowStride;
    int64_t offsetStride;
    uint32_t blocks;
    uint32_t workPerGroup;
    bool wideRows;
    bool wideOffsets;
    bool fastInt32;
};

struct CsrTiling {
    int64_t rows;
    int64_t nnz;
    int64_t offsetStride;
    int64_t columnStride;
    int64_t outputStride;
    uint32_t blocks;
    bool wideOffsets;
    bool wideColumns;
    bool wideOutput;
    bool distributeByPosition;
};
}

#endif
