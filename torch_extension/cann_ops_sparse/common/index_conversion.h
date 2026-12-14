// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

#ifndef CANN_OPS_SPARSE_INDEX_CONVERSION_H
#define CANN_OPS_SPARSE_INDEX_CONVERSION_H

#include <ATen/MemoryOverlap.h>
#include <ATen/native/Resize.h>
#include "aclsparse_common.h"

namespace cann_ops_sparse {
inline void CheckIndexInput(const at::Tensor &input)
{
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
        input.layout() == at::kStrided, "expected a strided NPU index tensor");
    TORCH_CHECK(input.scalar_type() == at::kInt || input.scalar_type() == at::kLong,
        "expected int32 or int64 index tensor, got ", input.scalar_type());
}

inline void CheckIndexOut(const at::Tensor &input, const at::Tensor &out, bool outInt32)
{
    const auto dtype = outInt32 ? at::kInt : at::kLong;
    TORCH_CHECK(input.device() == out.device() && out.layout() == at::kStrided,
        "out must be a strided tensor on the input NPU device");
    TORCH_CHECK(out.scalar_type() == dtype, "out dtype must be ", dtype, ", got ", out.scalar_type());
    TORCH_CHECK(!out.is_neg(), "out must be a writable index tensor without a negative view bit");
    TORCH_CHECK(!input.is_alias_of(out), "out must not alias an input");
}

inline void ResizeIndexOut(at::Tensor &out, at::IntArrayRef shape)
{
    at::native::resize_output(out, shape);
    at::assert_no_internal_overlap(out);
    // Internal overlap can be undecidable for arbitrary strided views.
    // The two-row output may interleave its axes, which is safe as long as
    // the axis displacement never aligns with the logical position stride.
    if (out.numel() > 0 && out.dim() == 2) {
        const int64_t stride = out.stride(1);
        if (out.size(1) > 1 && out.size(0) > 1) {
            TORCH_CHECK(stride > 0, "out has overlapping positions");
            for (int64_t axis = 1; axis < out.size(0); ++axis) {
                const int64_t displacement = axis * out.stride(0);
                TORCH_CHECK(displacement % stride != 0 || displacement / stride >= out.size(1),
                    "out has overlapping coordinate axes");
            }
        }
    }
}

inline aclsparseIndexLayout_t IndexLayout(const at::Tensor &tensor)
{
    return {tensor.dim() == 0 ? 1 : tensor.stride(-1),
        tensor.scalar_type() == at::kInt ? ACL_SPARSE_INDEX_32I : ACL_SPARSE_INDEX_64I};
}

inline void FlushIndexInputs(const at::Tensor &input)
{
    // Flush the framework submission queue for this stream before using the
    // raw ACL launch API. The device stream itself keeps executing asynchronously.
    (void)c10_npu::getCurrentNPUStream(input.device().index()).stream(true);
}

inline void CheckIndexStatus(const at::Tensor &status)
{
    if (status.defined()) {
        TORCH_CHECK(status.item<int32_t>() == 0, "sparse index out of range, unordered, or not representable");
    }
}
}

#endif
