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

/*!
 * \file cgtsv_interleaved_batch_api.cpp
 * \brief aclsparseCgtsvInterleavedBatch / _bufferSizeExt 公共 C 入口：参数校验 + workspace 布局 + 后端下发。
 *
 * 两个入口共用同一个 Validate（校验顺序即契约）：
 *   handle → algo → m → batchCount → 尺寸可表示 → workspace 布局 →（求解接口）数据指针与 workspace。
 */

#include <cstddef>
#include <cstdint>
#include <limits>

#include "log/log.h"
#include "cann_ops_sparse.h"
#include "cgtsv_interleaved_batch_backend.h"
#include "cgtsv_interleaved_batch_workspace.h"

namespace {
using cgtsv_interleaved_batch::CheckedMultiply;
using cgtsv_interleaved_batch::kAlgoMax;
using cgtsv_interleaved_batch::kAlgoMin;
using cgtsv_interleaved_batch::kWorkspaceAlignment;

constexpr const char *kApiTag = "aclsparseCgtsvInterleavedBatch";
constexpr size_t kMaxOffset = static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max());

// m * batchCount complex64 values starting at each data pointer must be addressable.
bool AreDataSpansRepresentable(int m, int batchCount, const aclsparseComplex64 *dl, const aclsparseComplex64 *d,
                               const aclsparseComplex64 *du, const aclsparseComplex64 *x)
{
    size_t elements = 0;
    size_t bytes = 0;
    if (!CheckedMultiply(static_cast<size_t>(m), static_cast<size_t>(batchCount), elements) ||
        !CheckedMultiply(elements, sizeof(aclsparseComplex64), bytes) || bytes - 1 > kMaxOffset) {
        return false;
    }
    const uintptr_t limit = std::numeric_limits<uintptr_t>::max() - (bytes - 1);
    const uintptr_t addresses[] = {reinterpret_cast<uintptr_t>(dl), reinterpret_cast<uintptr_t>(d),
        reinterpret_cast<uintptr_t>(du), reinterpret_cast<uintptr_t>(x)};
    for (uintptr_t address : addresses) {
        if (address > limit) {
            return false;
        }
    }
    return true;
}

bool EachDataPointerIsValid(const aclsparseComplex64 *dl, const aclsparseComplex64 *d, const aclsparseComplex64 *du,
                            const aclsparseComplex64 *x)
{
    return dl != nullptr && d != nullptr && du != nullptr && x != nullptr;
}

aclsparseStatus_t Validate(aclsparseHandle_t handle, int algo, int m, int batchCount, size_t &bytes)
{
    if (handle == nullptr) {
        OP_LOGE(kApiTag, "handle is nullptr");
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    bytes = 0;
    if (algo < kAlgoMin || algo > kAlgoMax) {
        OP_LOGE(kApiTag, "invalid algo=%d, expected [%d, %d]", algo, kAlgoMin, kAlgoMax);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (m < 1) {
        OP_LOGE(kApiTag, "invalid m=%d, expected m >= 1", m);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (batchCount < 1) {
        OP_LOGE(kApiTag, "invalid batchCount=%d, expected batchCount >= 1", batchCount);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!AreDataSpansRepresentable(m, batchCount, nullptr, nullptr, nullptr, nullptr)) {
        OP_LOGE(kApiTag, "m * batchCount is not representable: m=%d batchCount=%d", m, batchCount);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    // A null stream is valid; the accessor neither creates nor synchronizes it.
    aclrtStream stream = nullptr;
    const aclsparseStatus_t streamStatus = aclsparseGetStream(handle, &stream);
    if (streamStatus != ACL_SPARSE_STATUS_SUCCESS) {
        OP_LOGE(kApiTag, "handle stream validation failed: status=%d", static_cast<int>(streamStatus));
        return streamStatus;
    }
    if (!CgtsvInterleavedBatchWorkspaceBytes(algo, m, batchCount, bytes)) {
        OP_LOGE(kApiTag, "workspace size is not representable: algo=%d m=%d batchCount=%d", algo, m, batchCount);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}
}  // namespace

extern "C" aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64 *dl, const aclsparseComplex64 *d, const aclsparseComplex64 *du,
    const aclsparseComplex64 *x, int batchCount, size_t *bufferSizeInBytes)
{
    size_t bytes = 0;
    // The query ignores the data pointers (they may be null); only the handle and the sizes matter.
    const aclsparseStatus_t status = Validate(handle, algo, m, batchCount, bytes);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        OP_LOGE(kApiTag, "bufferSizeExt validation failed: status=%d", static_cast<int>(status));
        return status;
    }
    if (bufferSizeInBytes == nullptr) {
        OP_LOGE(kApiTag, "bufferSizeInBytes is nullptr");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    *bufferSizeInBytes = bytes;
    return ACL_SPARSE_STATUS_SUCCESS;
}

extern "C" aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64 *dl, aclsparseComplex64 *d, aclsparseComplex64 *du, aclsparseComplex64 *x,
    int batchCount, void *workspace)
{
    size_t bytes = 0;
    aclsparseStatus_t status = Validate(handle, algo, m, batchCount, bytes);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        OP_LOGE(kApiTag, "solve validation failed: status=%d", static_cast<int>(status));
        return status;
    }
    if (!EachDataPointerIsValid(dl, d, du, x)) {
        OP_LOGE(kApiTag, "null data pointer: dl=%p, d=%p, du=%p, x=%p", static_cast<const void *>(dl),
            static_cast<const void *>(d), static_cast<const void *>(du), static_cast<void *>(x));
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (!AreDataSpansRepresentable(m, batchCount, dl, d, du, x)) {
        OP_LOGE(kApiTag, "data pointers or address spans are invalid");
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % kWorkspaceAlignment != 0) {
        OP_LOGE(kApiTag, "workspace must be non-null and %zu-byte aligned", kWorkspaceAlignment);
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    status = CgtsvInterleavedBatchDispatch(handle, algo, m, dl, d, du, x, batchCount, workspace);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        OP_LOGE(kApiTag, "backend dispatch failed: status=%d", static_cast<int>(status));
    }
    return status;
}
