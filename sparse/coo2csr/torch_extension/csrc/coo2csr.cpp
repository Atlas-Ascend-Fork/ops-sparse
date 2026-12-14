// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

#include <torch/extension.h>
#include "index_conversion.h"

namespace {
using namespace cann_ops_sparse;

void Convert(const at::Tensor &input, int64_t rows, bool outInt32, at::Tensor out)
{
    CheckIndexInput(input);
    CheckIndexOut(input, out, outInt32);
    const int64_t nnz = input.numel();
    TORCH_CHECK(input.dim() <= 1, "COO row indices must be a scalar or a vector");
    TORCH_CHECK(rows >= 0 && rows != INT64_MAX && (rows != 0 || nnz == 0), "COO row count out of range");
    TORCH_CHECK(!outInt32 || nnz <= INT32_MAX, "CSR offsets cannot represent nnz in int32");
    ResizeIndexOut(out, {rows + 1});
    const auto source = input.resolve_neg();
    const bool checkValues = input.scalar_type() == at::kLong && outInt32 && nnz != 0;
    const auto status = checkValues ? at::zeros({}, input.options().dtype(at::kInt)) : at::Tensor();
    RunAclSparse(input, [&](AclSparseContext &context) {
        context.RecordTensors(source, out, status);
        FlushIndexInputs(input);
        ACLSPARSE_CHECK(aclsparseXcoo2csrStrided(context.handle(), source.const_data_ptr(),
            IndexLayout(source), nnz, rows, out.data_ptr(), IndexLayout(out),
            status.defined() ? status.data_ptr<int32_t>() : nullptr));
    });
    CheckIndexStatus(status);
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("convert", &Convert);
    module.def("release_cached_handles", &cann_ops_sparse::AclSparseHandleCache::Clear);
}
