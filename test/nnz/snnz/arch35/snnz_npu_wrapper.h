/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "cann_ops_sparse.h"
#include "descriptor_manager.h"

namespace sparse_test {

inline aclsparseStatus_t CreateSnnzMatDescr(aclsparseMatDescr_t &descr)
{
    const auto status = aclsparseCreateMatDescr(&descr);
    if (status == ACL_SPARSE_STATUS_SUCCESS) {
        aclsparseSetMatType(descr, ACL_SPARSE_MATRIX_TYPE_GENERAL);
        aclsparseSetMatIndexBase(descr, ACL_SPARSE_INDEX_BASE_ZERO);
    }
    return status;
}

inline aclsparseStatus_t SynchronizeSnnz(aclrtStream stream, aclsparseStatus_t opStatus)
{
    const auto syncStatus = aclrtSynchronizeStream(stream);
    if (opStatus != ACL_SPARSE_STATUS_SUCCESS) {
        return opStatus;
    }
    return syncStatus == ACL_SUCCESS ? ACL_SPARSE_STATUS_SUCCESS : ACL_SPARSE_STATUS_EXECUTION_FAILED;
}

} // namespace sparse_test

/**
 * @brief NPU wrapper for aclsparseSnnz (Legacy API).
 *
 * Encapsulates the full device-side workflow:
 *   1. Host->Device copy of input dense matrix A
 *   2. Device memory allocation for nnzPerUnit and nnzTotal outputs
 *   3. MatDescr creation (GENERAL + ZERO-based)
 *   4. aclsparseSnnz invocation
 *   5. Stream synchronization
 *   6. MatDescr destruction
 *   7. Device->Host copy of results on success
 *
 * @param handle   aclsparse handle (must already have stream set)
 * @param dir      ACL_SPARSE_DIRECTION_ROW or ACL_SPARSE_DIRECTION_COLUMN
 * @param m        number of rows
 * @param n        number of columns
 * @param A        host pointer to dense column-major matrix (size lda*n)
 * @param lda      leading dimension of A
 * @param nnzPerUnit  host output buffer for per-row/column nnz counts (size m or n)
 * @param totalUnits  number of output units (m if ROW, n if COLUMN)
 * @param nnzTotal    host output pointer for total nnz count
 * @param stream     stream attached to handle
 * @param useHostPointerMode  whether the total count is written directly to host memory
 * @return aclsparseStatus_t
 */
inline aclsparseStatus_t aclsparseSnnz_npu(
    aclsparseHandle_t handle,
    aclsparseDirection_t dir,
    int m,
    int n,
    const float *A,
    int lda,
    int32_t *nnzPerUnit,
    int totalUnits,
    int32_t *nnzTotal,
    aclrtStream stream,
    bool useHostPointerMode = false)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_NOT_INITIALIZED;
    }

    const auto ptrMode = useHostPointerMode ? ACL_SPARSE_POINTER_MODE_HOST : ACL_SPARSE_POINTER_MODE_DEVICE;
    aclsparseSetPointerMode(handle, ptrMode);

    auto dA = sparse_test::DeviceBuffer::copyFrom(A, static_cast<size_t>(lda) * n * sizeof(float));
    const auto perUnitBytes = static_cast<size_t>(totalUnits) * sizeof(int32_t);
    auto dNnzPerUnit = sparse_test::DeviceBuffer::alloc(perUnitBytes);
    auto dNnzTotal = useHostPointerMode ? sparse_test::DeviceBuffer{} : sparse_test::DeviceBuffer::alloc(sizeof(int32_t));
    auto *totalOutput = useHostPointerMode ? nnzTotal : static_cast<int32_t *>(dNnzTotal.get());

    aclsparseMatDescr_t matDescr = nullptr;
    const auto descrRet = sparse_test::CreateSnnzMatDescr(matDescr);
    if (descrRet != ACL_SPARSE_STATUS_SUCCESS) {
        return descrRet;
    }

    const auto opStatus = aclsparseSnnz(handle, dir, m, n, matDescr,
        static_cast<const float *>(dA.raw()), lda, static_cast<int *>(dNnzPerUnit.get()), totalOutput);
    const auto status = sparse_test::SynchronizeSnnz(stream, opStatus);
    aclsparseDestroyMatDescr(matDescr);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }

    if (!useHostPointerMode && nnzTotal != nullptr) {
        dNnzTotal.copyToHost(nnzTotal, sizeof(int32_t));
    }
    if (nnzPerUnit != nullptr) {
        dNnzPerUnit.copyToHost(nnzPerUnit, perUnitBytes);
    }
    return status;
}
