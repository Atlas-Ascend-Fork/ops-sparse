// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

#ifndef OPS_SPARSE_INDEX_CONVERSION_HOST_H
#define OPS_SPARSE_INDEX_CONVERSION_HOST_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include "aclsparse_host_utils.h"
#include "index_conversion_layout.h"

extern "C" {
void coo2csr_strided_kernel_do(uint8_t *rows, uint8_t *offsets, uint8_t *status,
    index_conversion::CooTiling tiling, aclrtStream stream);
void csr2coo_strided_kernel_do(uint8_t *offsets, uint8_t *columns, uint8_t *outputRows,
    uint8_t *outputColumns, uint8_t *status, index_conversion::CsrTiling tiling, aclrtStream stream);
}

namespace index_conversion {
inline bool ValidVector(const void *data, aclsparseIndexLayout_t layout, int64_t size, bool writable = false)
{
    if ((layout.type != ACL_SPARSE_INDEX_32I && layout.type != ACL_SPARSE_INDEX_64I) ||
        layout.stride < 0 || (writable && size > 1 && layout.stride == 0)) {
        return false;
    }
    if (size == 0) {
        return true;
    }
    const auto width = layout.type == ACL_SPARSE_INDEX_64I ? sizeof(int64_t) : sizeof(int32_t);
    if (data == nullptr || reinterpret_cast<uintptr_t>(data) % width != 0) {
        return false;
    }
    constexpr auto maxBytes = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const auto last = static_cast<uint64_t>(size - 1);
    const auto stride = static_cast<uint64_t>(layout.stride);
    return stride == 0 || last <= (maxBytes / width - 1) / stride;
}

inline uint32_t BlocksFor(int64_t work)
{
    const uint64_t blocks = CeilDiv<uint64_t>(work, kThreads);
    return static_cast<uint32_t>(std::min<uint64_t>(blocks, GetAivCoreCount()));
}
}

#endif
