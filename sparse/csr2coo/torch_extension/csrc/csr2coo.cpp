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

void FillBatchCoordinates(const at::Tensor &out, at::IntArrayRef batchShape, int64_t batches,
    int64_t nnz, bool outInt32)
{
    const int64_t batchRank = static_cast<int64_t>(batchShape.size());
    for (int64_t batch = 0; batch < batches; ++batch) {
        const auto batchOut = out.narrow(1, batch * nnz, nnz);
        int64_t remainder = batch;
        for (int64_t axis = batchRank; axis-- > 0;) {
            const int64_t coordinate = remainder % batchShape[axis];
            TORCH_CHECK(!outInt32 || coordinate <= INT32_MAX, "COO batch coordinate out of range for int32");
            batchOut.select(0, axis).fill_(coordinate);
            remainder /= batchShape[axis];
        }
    }
}

void Convert(const at::Tensor &crow, const at::Tensor &col, bool outInt32, bool transpose, at::Tensor out)
{
    CheckIndexInput(crow);
    CheckIndexInput(col);
    CheckIndexOut(crow, out, outInt32);
    CheckIndexOut(col, out, outInt32);
    TORCH_CHECK(crow.device() == col.device(), "CSR indices must be on the same device");
    const int64_t rank = col.dim();
    TORCH_CHECK(rank > 0 && rank == crow.dim() && crow.size(-1) > 0,
        "expected CSR index arrays with the same rank and at least one row offset");
    const int64_t batchRank = rank - 1;
    const auto batchShape = col.sizes().slice(0, batchRank);
    TORCH_CHECK(batchShape == crow.sizes().slice(0, batchRank), "CSR input batch shapes must match");
    const int64_t rows = crow.size(-1) - 1;
    const int64_t nnz = col.size(-1);
    TORCH_CHECK(rows != 0 || nnz == 0, "CSR row count out of range");
    TORCH_CHECK(!outInt32 || nnz == 0 || rows - 1 <= INT32_MAX, "COO row index cannot be represented in int32");
    ResizeIndexOut(out, {batchRank + 2, col.numel()});
    if (col.numel() == 0) {
        return;
    }

    auto offsets = crow.resolve_neg();
    auto columns = col.resolve_neg();
    if (batchRank > 1) {
        offsets = offsets.flatten(0, batchRank - 1);
        columns = columns.flatten(0, batchRank - 1);
    }
    const int64_t batches = col.numel() / nnz;
    const bool checkValues = col.scalar_type() == at::kLong && outInt32;
    const auto status = checkValues ? at::zeros({}, col.options().dtype(at::kInt)) : at::Tensor();
    RunAclSparse(crow, [&](AclSparseContext &context) {
        context.RecordTensors(offsets, columns, out, status);
        FlushIndexInputs(crow);
        for (int64_t batch = 0; batch < batches; ++batch) {
            const auto batchOffsets = batchRank == 0 ? offsets : offsets.select(0, batch);
            const auto batchColumns = batchRank == 0 ? columns : columns.select(0, batch);
            const auto batchOut = out.narrow(1, batch * nnz, nnz);
            const auto rowOut = batchOut.select(0, batchRank + (transpose ? 1 : 0));
            const auto colOut = batchOut.select(0, batchRank + (transpose ? 0 : 1));
            ACLSPARSE_CHECK(aclsparseXcsr2cooStrided(context.handle(), batchOffsets.const_data_ptr(),
                IndexLayout(batchOffsets), batchColumns.const_data_ptr(), IndexLayout(batchColumns),
                nnz, rows, rowOut.data_ptr(), colOut.data_ptr(), IndexLayout(rowOut),
                status.defined() ? status.data_ptr<int32_t>() : nullptr));
        }
    });
    CheckIndexStatus(status);
    if (batchRank != 0) {
        FillBatchCoordinates(out, batchShape, batches, nnz, outInt32);
    }
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("convert", &Convert);
    module.def("release_cached_handles", &cann_ops_sparse::AclSparseHandleCache::Clear);
}
