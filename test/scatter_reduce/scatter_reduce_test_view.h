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
#include "cann_ops_sparse.h"

namespace scatter_reduce_test {
constexpr int32_t MAX_TENSOR_RANK = 16;
// Own metadata in the test fixture while the public API borrows its view.
struct TestTensorView {
    aclsparseScatterReduceTensor view{};
    int64_t shape[MAX_TENSOR_RANK]{};
    int64_t strides[MAX_TENSOR_RANK]{};
    TestTensorView() = default;
    TestTensorView(const TestTensorView&) = delete;
    TestTensorView& operator=(const TestTensorView&) = delete;
    operator const aclsparseScatterReduceTensor*() const { return &view; }
};

inline aclsparseStatus_t InitTensorView(TestTensorView* target, int32_t rank, const int64_t* shape,
    const int64_t* strides, aclDataType dtype, int32_t device, void* data)
{
    if (rank < 0 || rank > MAX_TENSOR_RANK || (rank > 0 && (shape == nullptr || strides == nullptr))) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    size_t last = 0;
    bool empty = false;
    for (int32_t i = 0; i < rank; ++i) {
        target->shape[i] = shape[i];
        target->strides[i] = strides[i];
        empty = empty || shape[i] == 0;
        if (shape[i] > 0 && strides[i] >= 0) {
            size_t extent = static_cast<size_t>(shape[i] - 1);
            size_t stride = static_cast<size_t>(strides[i]);
            if (stride != 0 && extent > (SIZE_MAX - last) / stride) {
                last = SIZE_MAX;
            } else {
                last += extent * stride;
            }
        }
    }
    size_t bytes = aclDataTypeSize(dtype);
    size_t capacity = empty ? 0 : (last == SIZE_MAX || bytes == 0 || last >= SIZE_MAX / bytes
                                       ? SIZE_MAX : (last + 1) * bytes);
    target->view = {data, target->shape, target->strides, rank, dtype, device, capacity};
    return ACL_SPARSE_STATUS_SUCCESS;
}
} // namespace scatter_reduce_test
