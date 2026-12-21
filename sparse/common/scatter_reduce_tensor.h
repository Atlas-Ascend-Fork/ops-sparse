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
#include <limits>
#include "cann_ops_sparse.h"

namespace scatter_reduce_common {
inline bool TensorStorage(const aclsparseScatterReduceTensor& tensor, uint64_t maxOffset, const char** error)
{
    const uint64_t elementBytes = aclDataTypeSize(tensor.dtype);
    const char* reason = nullptr;
    if (tensor.data == nullptr) {
        reason = "data is null for a nonempty tensor";
    } else if (elementBytes == 0) {
        reason = "unsupported element type";
    } else if (maxOffset >= tensor.storage_bytes / elementBytes) {
        reason = "storage_bytes does not cover the strided tensor";
    }
    if (reason != nullptr && error != nullptr) {
        *error = reason;
    }
    return reason == nullptr;
}

inline const char* NegativeTensorDimension(const aclsparseScatterReduceTensor& tensor, int64_t dim,
                                           int64_t* invalidDim, int64_t* invalidValue)
{
    const bool negativeShape = tensor.shape[dim] < 0;
    if (invalidDim != nullptr) {
        *invalidDim = dim;
    }
    if (invalidValue != nullptr) {
        *invalidValue = negativeShape ? tensor.shape[dim] : tensor.strides[dim];
    }
    return negativeShape ? "negative shape" : "negative stride";
}

inline bool TensorElements(const aclsparseScatterReduceTensor& tensor, uint64_t& count, int64_t maxRank,
                           const char** error = nullptr, int64_t* invalidDim = nullptr, int64_t* invalidValue = nullptr)
{
    const auto fail = [error](const char* reason) {
        if (error != nullptr) {
            *error = reason;
        }
        return false;
    };
    if (tensor.rank < 0 || tensor.rank > maxRank) {
        return fail("rank is outside the supported range");
    }
    if (tensor.device < 0) {
        return fail("device must be nonnegative");
    }
    if (tensor.rank > 0 && (tensor.shape == nullptr || tensor.strides == nullptr)) {
        return fail(tensor.shape == nullptr ? "shape is null" : "strides are null");
    }
    constexpr uint64_t limit = std::numeric_limits<int64_t>::max();
    count = 1;
    bool empty = false;
    for (int64_t d = 0; d < tensor.rank; ++d) {
        if (tensor.shape[d] < 0 || tensor.strides[d] < 0) {
            return fail(NegativeTensorDimension(tensor, d, invalidDim, invalidValue));
        }
        empty = empty || tensor.shape[d] == 0;
    }
    uint64_t maxOffset = 0;
    for (int64_t d = 0; d < tensor.rank; ++d) {
        const int64_t size = tensor.shape[d];
        if (size == 0) {
            continue;
        }
        // Nonzero extents must still fit the tiling slice counters.
        const int64_t stride = empty ? 0 : tensor.strides[d];
        const auto extent = static_cast<uint64_t>(size);
        if (count > limit / extent ||
            (extent > 1 && static_cast<uint64_t>(stride) > (limit - maxOffset) / (extent - 1))) {
            return fail("element count or strided offset exceeds int64 range");
        }
        count *= extent;
        maxOffset += static_cast<uint64_t>(stride) * (extent - 1);
    }
    if (empty) {
        count = 0;
        return true;
    }
    return TensorStorage(tensor, maxOffset, error);
}

// Host-only tiling metadata. Scalar promotion and staged outputs can edit their
// local dimensions without modifying the caller's shape or strides.
struct TensorMeta {
    static constexpr int32_t MAX_RANK = 16;
    int32_t ndim = 0;
    int64_t shape[MAX_RANK]{};
    int64_t strides[MAX_RANK]{};
    int64_t numel = 0;
    aclDataType dataType = ACL_FLOAT;
    int32_t deviceId = 0;
    void* data = nullptr;

    bool Init(const aclsparseScatterReduceTensor* view, int32_t maxRank, const char** error = nullptr,
              int64_t* invalidDim = nullptr, int64_t* invalidValue = nullptr)
    {
        uint64_t count = 0;
        if (view == nullptr || maxRank > MAX_RANK) {
            if (error != nullptr) {
                *error = view == nullptr ? "tensor view is null" : "rank limit exceeds metadata capacity";
            }
            return false;
        }
        if (!TensorElements(*view, count, maxRank, error, invalidDim, invalidValue)) {
            return false;
        }
        ndim = static_cast<int32_t>(view->rank);
        numel = static_cast<int64_t>(count);
        dataType = view->dtype;
        deviceId = view->device;
        data = view->data;
        for (int32_t i = 0; i < ndim; ++i) {
            shape[i] = view->shape[i];
            strides[i] = count == 0 ? 0 : view->strides[i];
        }
        return true;
    }
};
} // namespace scatter_reduce_common
